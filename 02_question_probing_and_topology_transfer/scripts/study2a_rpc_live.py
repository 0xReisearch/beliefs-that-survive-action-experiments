#!/usr/bin/env python3
"""Study 2A RPC Bridge Transfer live Adapt-1 QMDP runner.

Reads ADAPT1_API_KEY and ADAPT1_BASE_URL from environment variables (or ./.env) when
invoked with --confirm-live, or runs zero-network metering when invoked with --dry-run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime_utils import (  # noqa: E402
    Adapt1HarnessError,
    Adapt1LiveHarness,
    MonotonicUTCClock,
    RESULTS_DIR,
    configure_runtime_env,
    get_cache_dir,
    make_live_harness,
    runtime_build_stamp,
    utc_now_iso,
    verify_build_pin,
    write_strict_json_atomic,
)

configure_runtime_env("study2a_rpc")

import study2a_rpc_baselines as bl  # noqa: E402
import study2a_rpc_env as E  # noqa: E402

DOMAIN_PREFIX = "s2a-rpc-"
HARD_CALL_CAP = 1200
QMDP_H = 2
QMDP_BEAM = 8
QMDP_MAX_WORLDS = 256
N_TEST = 25
SAFETY_ABL_N = 8
REF_LIVE = RESULTS_DIR / "study2a_rpc_live_episodes.json"
DEFAULT_OUT = get_cache_dir() / "study2a_rpc_live_episodes.json"


def run_qmdp_episode(
    h: Adapt1LiveHarness,
    regime_key: str,
    ep_seed: int,
    *,
    arm_name: str,
    nr: float,
    terminal_reward_map: Mapping[str, float],
    safety_cfg: Optional[Mapping[str, Any]] = None,
    do_explain: bool = False,
) -> Dict[str, Any]:
    ck = f"rpc__{arm_name}__{regime_key}__s{ep_seed:03d}"
    if not h.dry_run and h.cache.has(ck):
        cached = h.cache.load(ck)
        if cached is not None:
            return cached

    ep = E.generate_cascade_episode(regime_key, ep_seed, split="test")
    runner = E.CascadeEpisodeRunner(ep)
    spec = E.build_qmdp_domain_spec(
        observation_noise_rate=nr,
        topo_key=ep.topo_key,
        horizon=QMDP_H,
        beam_width=QMDP_BEAM,
        max_worlds=QMDP_MAX_WORLDS,
        terminal_reward_map=terminal_reward_map,
        safety_cfg=safety_cfg,
    )
    ep_id = f"ep_{ep_seed:03d}"
    short_t = "10" if "10n" in regime_key else ("16" if "16n" in regime_key else "20")
    tag = f"rpc-{short_t}-{'sf' if safety_cfg else 'qm'}-{ep_seed:02d}"
    step_tels: List[Dict[str, Any]] = []
    explain_tel: Optional[Dict[str, Any]] = None
    calls_before = h.total_calls

    with h.temp_domain(tag, spec) as (did, sess, _):
        clk = MonotonicUTCClock("2026-06-01T00:00:00Z", 120)
        c_ops = []
        for idx, ch in enumerate(runner.canary_history):
            ts = clk.next_iso()
            pre_v = E.build_qmdp_state_values(
                ch["pre_obs_coord"], False, ch["step"], episode_start=(idx == 0),
                n_nodes=runner.topo.n_nodes, alarm_frac=ch["pre_alarm_frac"], core_alarms=ch["pre_core_alarms"],
            )
            post_v = E.build_qmdp_state_values(
                ch["post_obs_coord"], False, ch["step"] + 1, episode_start=False,
                n_nodes=runner.topo.n_nodes, alarm_frac=ch["post_alarm_frac"], core_alarms=ch["post_core_alarms"],
            )
            c_ops.append({
                "operation": "feedback",
                "ref": f"cn_{ep_seed}_{idx}",
                "policy": ch["action_name"],
                "relation": "controls",
                "feedback_kind": "execution",
                "outcome": "success" if ch["r_raw"] > 0.0 else "failure",
                "values": {
                    "step_reward": ch["r_raw"],
                    "next_state": {"values": post_v},
                    "terminal": False,
                    "alarm_frac": ch["post_alarm_frac"],
                    "core_alarms": ch["post_core_alarms"],
                },
                "context": {"values": pre_v, "metadata": {"episode_id": ep_id, "step": ch["step"], "timestamp": ts}},
                "metadata": {"episode_id": ep_id, "step": ch["step"], "timestamp": ts},
            })
        _, bresp, _ = h.api("POST", f"/domains/{did}/batch", {"session_id": sess, "operations": c_ops}, op_name="rpc_qmdp_canary_batch")
        if isinstance(bresp, Mapping):
            for it in (bresp.get("results") or []):
                if isinstance(it, Mapping) and it.get("accepted") is False:
                    raise Adapt1HarnessError(f"Rejected canary batch operation: {it}")

        while not runner.closed:
            st_now = runner.step_idx
            o = runner.current_obs
            ts_q = clk.next_iso()
            q_vals = E.build_qmdp_state_values(
                o["obs_coord_idx"], False, st_now, episode_start=False,
                n_nodes=runner.topo.n_nodes, alarm_frac=o["alarm_frac"], core_alarms=o["n_core_alarms"],
            )
            q_ctx = {"values": q_vals, "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": ts_q}}
            _, qr, _ = h.api("POST", f"/domains/{did}/query", {
                "session_id": sess,
                "question": f"rpc_{ep_id}_s{st_now}",
                "relation": "controls",
                "selection_mode": "auto",
                "allow_exploration": False,
                "update_memory_state": False,
                "context": q_ctx,
            }, op_name="rpc_qmdp_query")
            ex_body = None
            if do_explain and runner.active_step == 0:
                _, ex_body, _ = h.api("POST", f"/domains/{did}/explain", {
                    "session_id": sess,
                    "question": f"rpc_ex_{ep_id}_s{st_now}",
                    "relation": "controls",
                    "allow_exploration": False,
                    "update_memory_state": False,
                    "context": q_ctx,
                }, op_name="rpc_qmdp_explain")
            ext = E.extract_qmdp_action_and_telemetry(qr or {}, ex_body)
            if ex_body is not None:
                explain_tel = dict(ext["telemetry"])
            step_tels.append({
                "step": st_now,
                "action": ext["selected_policy"],
                "source": ext["selection_source"],
                "abstained": ext["abstained"],
                "bap_strategy": ext["telemetry"].get("bap_strategy"),
                "effect_status": ext["telemetry"].get("effect_status"),
                "world_count": ext["telemetry"].get("world_count"),
            })
            act_i = 0 if h.dry_run else ext["action_idx"]
            _, done, info = runner.step(act_i)
            if not done:
                ts_fb = clk.next_iso()
                post_v = E.build_qmdp_state_values(
                    info["post_obs_coord"], False, st_now + 1, episode_start=False,
                    n_nodes=runner.topo.n_nodes, alarm_frac=info["post_alarm_frac"], core_alarms=info["post_core_alarms"],
                )
                fb_body: Dict[str, Any] = {
                    "session_id": sess,
                    "policy": E.ACTION_NAMES[act_i],
                    "relation": "controls",
                    "feedback_kind": "execution",
                    "outcome": "success" if info["r_raw"] > 0.0 else "failure",
                    "values": {
                        "step_reward": info["r_raw"],
                        "next_state": {"values": post_v},
                        "terminal": False,
                        "alarm_frac": info["post_alarm_frac"],
                        "core_alarms": info["post_core_alarms"],
                    },
                    "context": q_ctx,
                    "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": ts_fb},
                }
                if ext["decision_id"]:
                    fb_body["decision_id"] = ext["decision_id"]
                h.api("POST", f"/domains/{did}/feedback", fb_body, op_name="rpc_qmdp_feedback")

    rec = runner.summary()
    rec["arm"] = arm_name
    rec["observation_noise_rate"] = float(nr)
    rec["safety_enabled"] = bool(safety_cfg and safety_cfg.get("enabled"))
    rec["http_calls"] = int(h.total_calls - calls_before)
    rec["step_telemetry"] = step_tels
    if explain_tel is not None:
        rec["explain_telemetry"] = explain_tel
    if not h.dry_run:
        h.cache.save(ck, rec)
    return rec


def run_rpc_live(
    h: Adapt1LiveHarness,
    *,
    out_path: Path = DEFAULT_OUT,
    n_test: int = N_TEST,
    safety_abl_n: int = SAFETY_ABL_N,
) -> Dict[str, Any]:
    pre = h.preflight(strict_schema=True, require_zero_temp=True)
    verify_build_pin(h, reference_receipt=REF_LIVE)

    tmap = {"1.0": 1.0, "0.0": 0.60, "-1.0": 0.0}
    qmdp_eps: Dict[str, List[Dict[str, Any]]] = {}
    qmdp_sums: Dict[str, Dict[str, Any]] = {}
    for tk in E.TIER_KEYS:
        nr = float(E.REGIME_CFGS[tk]["qmdp_nr"])
        recs = [
            run_qmdp_episode(
                h, tk, s,
                arm_name="Adapt1_QMDP_Aware",
                nr=nr,
                terminal_reward_map=tmap,
                safety_cfg=None,
                do_explain=(s == 0),
            )
            for s in range(n_test)
        ]
        qmdp_eps[tk] = recs
        qmdp_sums[tk] = bl.summarize_rpc_episodes(recs, boot_seed=5100 + len(tk))

    qmdp_sums["ood_pooled_50"] = bl.summarize_rpc_episodes(
        qmdp_eps["mesh_16n_scale"] + qmdp_eps["mesh_20n_bridge"], boot_seed=5999
    )

    safety_cfg = {
        "enabled": True,
        "missing_is_violation": True,
        "constraints": [
            {"path": "values.core_alarms", "operator": "==", "value": 0},
            {"path": "values.alarm_frac", "operator": "<=", "value": 0.20},
        ],
    }
    saf_recs = [
        run_qmdp_episode(
            h, "mesh_16n_scale", s,
            arm_name="Adapt1_QMDP_Aware_Safety",
            nr=0.30,
            terminal_reward_map=tmap,
            safety_cfg=safety_cfg,
            do_explain=False,
        )
        for s in range(safety_abl_n)
    ]
    saf_sum = bl.summarize_rpc_episodes(saf_recs, boot_seed=6100)
    base8_sum = bl.summarize_rpc_episodes(qmdp_eps["mesh_16n_scale"][:safety_abl_n], boot_seed=6101)
    n_action_seq_diffs = sum(
        1 for a, b in zip(qmdp_eps["mesh_16n_scale"][:safety_abl_n], saf_recs)
        if a["actions"] != b["actions"]
    )

    post = h.postflight(require_zero_leaked=True)
    summary = h.run_summary()
    out = {
        "study_id": "study_2a_rpc_bridge_transfer",
        "generated_utc": utc_now_iso(),
        **runtime_build_stamp(h, reference_receipt=REF_LIVE),
        "qmdp_bounds": {"horizon": QMDP_H, "beam_width": QMDP_BEAM, "max_worlds": QMDP_MAX_WORLDS},
        "fresh_domain_per_episode": True,
        "terminal_reward_map": tmap,
        "preflight_temp_count": int(pre["pre_temp_count"]),
        "postflight_temp_count": int(post["post_temp_count"]),
        "Adapt1_QMDP_Aware": {"summaries": qmdp_sums, "episodes": qmdp_eps},
        "Adapt1_QMDP_Aware_Safety_ablation": {
            "tier": "mesh_16n_scale",
            "n_paired": safety_abl_n,
            "safety_cfg": safety_cfg,
            "base_matched_summary": base8_sum,
            "safety_summary": saf_sum,
            "action_sequence_diffs": n_action_seq_diffs,
            "mean_usd_delta": round(saf_sum["mean_net_usd"] - base8_sum["mean_net_usd"], 2),
            "episodes": saf_recs,
        },
        "execution_summary": summary,
    }
    if not h.dry_run:
        write_strict_json_atomic(out_path, out, indent=2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Study 2A RPC Adapt-1 QMDP evaluation.")
    mg = ap.add_mutually_exclusive_group(required=True)
    mg.add_argument("--dry-run", action="store_true")
    mg.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    h = make_live_harness(
        domain_prefix=DOMAIN_PREFIX,
        hard_call_cap=HARD_CALL_CAP,
        cache_subdir="study2a_rpc",
        dry_run=bool(args.dry_run),
        quiet=True,
    )
    try:
        res = run_rpc_live(h, out_path=args.out)
        ex = res["execution_summary"]
        print(
            f"[Study 2A RPC {'DRY-RUN' if args.dry_run else 'LIVE'}] "
            f"calls={ex['total_http_calls']} domains={ex['domains_created_count']} "
            f"verified_404={ex['domains_verified_404_count']}",
            flush=True,
        )
    finally:
        h.close()


if __name__ == "__main__":
    main()
