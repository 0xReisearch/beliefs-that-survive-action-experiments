#!/usr/bin/env python3
"""Study 2B Dual-Control Active Probing & Hypothesis Falsification live Adapt-1 runner.

Evaluates 4 live Adapt-1 arms on the paired n=36 OOD grid (Online Boutique RE1-OB,
TrainTicket RE1-TT, BGP-RPC Hybrid x p_spoof in {0.15, 0.30, 0.45} x 4 seeds), plus
isolated hypothesis falsification (falsified_by) verification.

Reads ADAPT1_API_KEY and ADAPT1_BASE_URL from environment variables when invoked with
--confirm-live, or runs zero-network metering when invoked with --dry-run.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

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
    find_nested_dict,
    get_cache_dir,
    make_live_harness,
    round6,
    runtime_build_stamp,
    utc_now_iso,
    verify_build_pin,
    write_strict_json_atomic,
)

configure_runtime_env("study2b_probing")

import numpy as np  # noqa: E402

import study2b_probing_env as E  # noqa: E402

DOMAIN_PREFIX = "s2b-prb-"
HARD_CALL_CAP = 1800
REF_LIVE = RESULTS_DIR / "study2b_probing_live_episodes.json"
OUT_LIVE = get_cache_dir() / "study2b_probing_live_episodes.json"

BT_ARMS: Tuple[Tuple[str, Dict[str, Any]], ...] = (
    (
        "A1_ExactBelief",
        dict(
            belief_planning_mode="exact",
            observation_noise_rate=0.25,
            belief_information_weight=0.0,
            effect_uncertainty_weight=0.0,
            topology_complexity_prior=None,
            unresolved_entity_reward=None,
            belief_exact_world_limit=256,
            horizon=2,
            beam_width=8,
            max_worlds=256,
        ),
    ),
    (
        "A1_ExactBelief_InfoWeight",
        dict(
            belief_planning_mode="exact",
            observation_noise_rate=0.35,
            belief_information_weight=0.5,
            effect_uncertainty_weight=0.5,
            topology_complexity_prior=[1.0, 0.15, 0.05],
            unresolved_entity_reward=0.25,
            belief_exact_world_limit=256,
            horizon=2,
            beam_width=8,
            max_worlds=256,
        ),
    ),
    (
        "A1_QMDP_Aware",
        dict(
            belief_planning_mode="qmdp",
            observation_noise_rate=0.25,
            belief_information_weight=0.35,
            effect_uncertainty_weight=0.0,
            topology_complexity_prior=None,
            unresolved_entity_reward=None,
            belief_exact_world_limit=1,
            horizon=2,
            beam_width=8,
            max_worlds=256,
        ),
    ),
)

ALL_LIVE_ARMS: Tuple[str, ...] = (
    "A1_ExactBelief",
    "A1_ExactBelief_InfoWeight",
    "A1_QMDP_Aware",
    "A1_DiagnosticPlan_FalsifiedBy",
)
ACTION_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(E.ACTION_NAMES)}


def extract_selected_action(qr: Mapping[str, Any]) -> Tuple[int, str, bool]:
    sel = qr.get("selection") if isinstance(qr.get("selection"), Mapping) else {}
    raw = (
        qr.get("selected_policy")
        or qr.get("policy")
        or (sel.get("selected_policy") if isinstance(sel, Mapping) else None)
        or (sel.get("policy") if isinstance(sel, Mapping) else None)
    )
    pol = str(raw or "").strip().lower()
    if pol in ACTION_TO_IDX:
        return ACTION_TO_IDX[pol], pol, False
    for rh in (qr.get("ranked_hypotheses") or []):
        if isinstance(rh, Mapping):
            cand = str(rh.get("policy") or "").strip().lower()
            if cand in ACTION_TO_IDX:
                return ACTION_TO_IDX[cand], cand, False
    return E.ACT_STANDBY, E.ACTION_NAMES[E.ACT_STANDBY], True


def run_bt_episode(
    h: Adapt1LiveHarness,
    arm_name: str,
    arm_cfg: Mapping[str, Any],
    ep: E.SensingEpisode,
    *,
    do_explain: bool = False,
) -> Dict[str, Any]:
    ps_int = int(round(ep.p_spoof * 100))
    ck = f"s2b__{arm_name}__{ep.topo_key}__p{ps_int:02d}__s{ep.ep_seed:02d}"
    if not h.dry_run and h.cache.has(ck):
        cached = h.cache.load(ck)
        if cached is not None:
            return cached

    runner = E.ActiveSensingRunner(ep)
    spec = E.build_adapt1_bt_spec(arm_name=arm_name, topo_key=ep.topo_key, **arm_cfg)
    ep_id = f"{ep.topo_key}_p{ps_int:02d}_s{ep.ep_seed:02d}"
    arm_tag = {"A1_ExactBelief": "exb", "A1_ExactBelief_InfoWeight": "exi", "A1_QMDP_Aware": "qmd"}[arm_name]
    topo_tag = ep.topo_key.replace("ood_", "").replace("rcaeval_", "")[:6]
    tag = f"{arm_tag}-{topo_tag}-p{ps_int}-s{ep.ep_seed}"

    calls_before = h.total_calls
    query_rtts: List[float] = []
    step_logs: List[Dict[str, Any]] = []
    explain_snap: Optional[Dict[str, Any]] = None

    with h.temp_domain(tag, spec) as (did, sess, _):
        clk = MonotonicUTCClock("2026-09-01T00:00:00Z", 120)
        c_ops = []
        for idx, ch in enumerate(runner.canary_history):
            ts = clk.next_iso()
            pre_v = E.build_bt_state_values(ch["pre_obs_coord"], ch["step"], episode_start=(idx == 0))
            post_v = E.build_bt_state_values(ch["post_obs_coord"], ch["step"] + 1, episode_start=False)
            c_ops.append({
                "operation": "feedback",
                "ref": f"cn_{idx}",
                "policy": ch["action_name"],
                "relation": "controls",
                "feedback_kind": "execution",
                "outcome": "failure",
                "values": {
                    "step_reward": E.r6(-E.TRANSITION_COST_NORM),
                    "next_state": {"values": post_v},
                    "terminal": False,
                },
                "context": {"values": pre_v, "metadata": {"episode_id": ep_id, "step": ch["step"], "timestamp": ts}},
                "metadata": {"episode_id": ep_id, "step": ch["step"], "timestamp": ts},
            })
        _, bresp, _ = h.api("POST", f"/domains/{did}/batch", {"session_id": sess, "operations": c_ops}, op_name="s2b_canary_batch")
        if isinstance(bresp, Mapping):
            for it in (bresp.get("results") or []):
                if isinstance(it, Mapping) and it.get("accepted") is False:
                    raise Adapt1HarnessError(f"Rejected canary batch op: {it}")

        while not runner.closed:
            st_now = runner.step_idx
            act_step = runner.active_step
            o = runner.current_obs
            ts_q = clk.next_iso()
            q_vals = E.build_bt_state_values(o["obs_coord_idx"], st_now, episode_start=False)
            q_ctx = {"values": q_vals, "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": ts_q}}
            _, qr, rtt_q = h.api("POST", f"/domains/{did}/query", {
                "session_id": sess,
                "question": f"s2b_{ep_id}_t{st_now}",
                "relation": "controls",
                "selection_mode": "auto",
                "allow_exploration": True,
                "update_memory_state": False,
                "context": q_ctx,
            }, op_name="s2b_bt_query")
            query_rtts.append(float(rtt_q))

            if do_explain and act_step == 0:
                _, ex_body, _ = h.api("POST", f"/domains/{did}/explain", {
                    "session_id": sess,
                    "question": f"s2b_ex_{ep_id}_t{st_now}",
                    "relation": "controls",
                    "allow_exploration": True,
                    "update_memory_state": False,
                    "context": q_ctx,
                }, op_name="s2b_bt_explain")
                bap = find_nested_dict(ex_body, ("bound_action_plan", "bound_action_planning")) or {}
                explain_snap = {
                    "strategy": bap.get("strategy"),
                    "status": bap.get("status"),
                    "horizon": bap.get("horizon"),
                    "world_count": bap.get("world_count"),
                    "full_world_count": bap.get("full_world_count"),
                    "candidate_utilities": bap.get("candidate_utilities"),
                }

            act_i, _pol_name, abst = extract_selected_action(qr or {})
            exec_i = 0 if h.dry_run else act_i
            step_logs.append({
                "active_step": act_step,
                "obs_coord": int(o["obs_coord_idx"]),
                "true_coord": int(o["true_coord_idx"]),
                "spoofed_all_clear": bool(o["spoofed_all_clear"]),
                "executed_action": E.ACTION_NAMES[exec_i],
                "abstained": bool(abst),
                "query_rtt_ms": round6(rtt_q),
            })

            _, done, info = runner.step(exec_i)
            if not done:
                ts_fb = clk.next_iso()
                post_v = E.build_bt_state_values(info["post_obs_coord"], st_now + 1, episode_start=False)
                fb_body: Dict[str, Any] = {
                    "session_id": sess,
                    "policy": E.ACTION_NAMES[exec_i],
                    "relation": "controls",
                    "feedback_kind": "execution",
                    "outcome": "failure",
                    "values": {
                        "step_reward": E.r6(-E.TRANSITION_COST_NORM),
                        "next_state": {"values": post_v},
                        "terminal": False,
                    },
                    "context": q_ctx,
                    "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": ts_fb},
                }
                if isinstance(qr, Mapping) and qr.get("decision_id"):
                    fb_body["decision_id"] = qr["decision_id"]
                h.api("POST", f"/domains/{did}/feedback", fb_body, op_name="s2b_bt_feedback")

    rec = runner.summary()
    rec["arm"] = arm_name
    rec["http_calls"] = int(h.total_calls - calls_before)
    rec["query_rtts_ms"] = [round6(x) for x in query_rtts]
    rec["step_logs"] = step_logs
    if explain_snap is not None:
        rec["explain_snapshot"] = explain_snap
    if not h.dry_run:
        h.cache.save(ck, rec)
    return rec


def run_diagnostic_plan_episode(
    h: Adapt1LiveHarness,
    ep: E.SensingEpisode,
    *,
    do_explain: bool = False,
) -> Dict[str, Any]:
    arm_name = "A1_DiagnosticPlan_FalsifiedBy"
    ps_int = int(round(ep.p_spoof * 100))
    ck = f"s2b__{arm_name}__{ep.topo_key}__p{ps_int:02d}__s{ep.ep_seed:02d}"
    if not h.dry_run and h.cache.has(ck):
        cached = h.cache.load(ck)
        if cached is not None:
            return cached

    runner = E.ActiveSensingRunner(ep)
    spec = E.build_adapt1_hierarchical_plan_spec(ep.topo_key)
    ep_id = f"{ep.topo_key}_p{ps_int:02d}_s{ep.ep_seed:02d}"
    topo_tag = ep.topo_key.replace("ood_", "").replace("rcaeval_", "")[:6]
    tag = f"hpl-{topo_tag}-p{ps_int}-s{ep.ep_seed}"

    # Declared observation feature: pb_<k>_ruled_out tracks canary and active probe actions already observed.
    ruled_out: set = {int(ch["action_idx"]) for ch in runner.canary_history}

    calls_before = h.total_calls
    query_rtts: List[float] = []
    step_logs: List[Dict[str, Any]] = []
    explain_snap: Optional[Dict[str, Any]] = None

    def _is_publicly_verified() -> bool:
        """Compute declared observation feature `dual_plane_verified` from public plane observations.

        Set when the current noisy plane observation is (+1, +1) and either two consecutive
        all-clear observations have occurred or the immediately preceding active step observed
        a single-fault plane state.
        """
        cur = runner.current_obs
        if cur["obs_coord_idx"] != 3:
            return False
        if runner.all_clear_streak >= 2:
            return True
        if runner.active_step >= 1 and len(runner.obs_history) >= 2:
            if runner.obs_history[-2]["obs_coord_idx"] in (1, 2):
                return True
        return False

    with h.temp_domain(tag, spec) as (did, sess, _):
        clk = MonotonicUTCClock("2026-09-02T00:00:00Z", 120)
        while not runner.closed:
            st_now = runner.step_idx
            act_step = runner.active_step
            o = runner.current_obs
            verified_now = _is_publicly_verified()
            ts_q = clk.next_iso()

            # Include active declared observation features in context.values; omit inactive keys.
            vals: Dict[str, Any] = {"incident_active": 1.0}
            q_tokens: List[str] = ["incident_active"]
            if verified_now:
                vals["dual_plane_verified"] = 1.0
                q_tokens.append("dual_plane_verified")
            for rk in sorted(ruled_out):
                vals[f"pb_{rk}_ruled_out"] = 1.0
                q_tokens.append(f"pb_{rk}_ruled_out")

            q_ctx = {"values": vals, "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": ts_q}}
            q_text = " ".join(q_tokens)
            _, qr, rtt_q = h.api("POST", f"/domains/{did}/query", {
                "session_id": sess,
                "question": q_text,
                "relation": "mitigates",
                "selection_mode": "auto",
                "allow_exploration": True,
                "update_memory_state": False,
                "context": q_ctx,
            }, op_name="s2b_hp_query")
            query_rtts.append(float(rtt_q))

            if do_explain and act_step == 0:
                _, ex_body, _ = h.api("POST", f"/domains/{did}/explain", {
                    "session_id": sess,
                    "question": q_text,
                    "relation": "mitigates",
                    "allow_exploration": True,
                    "update_memory_state": False,
                    "context": q_ctx,
                }, op_name="s2b_hp_explain")
                rhs = []
                for r in ((ex_body or {}).get("ranked_hypotheses") or []):
                    if isinstance(r, Mapping):
                        rhs.append({
                            "name": r.get("name"),
                            "policy": r.get("policy"),
                            "score": r.get("score"),
                            "falsifying_matches": r.get("falsifying_matches"),
                            "active_stage": (r.get("plan_execution") or {}).get("active_stage") if isinstance(r.get("plan_execution"), Mapping) else None,
                            "plan_status": (r.get("plan_execution") or {}).get("status") if isinstance(r.get("plan_execution"), Mapping) else None,
                        })
                explain_snap = {
                    "selected_policy": (qr or {}).get("selected_policy") or ((qr or {}).get("selection") or {}).get("selected_policy"),
                    "ruled_out_keys": sorted(list(ruled_out)),
                    "verified_now": verified_now,
                    "ranked_hypotheses_plan": rhs,
                }

            act_i, _pol_name, abst = extract_selected_action(qr or {})
            exec_i = 0 if h.dry_run else act_i
            step_logs.append({
                "active_step": act_step,
                "obs_coord": int(o["obs_coord_idx"]),
                "true_coord": int(o["true_coord_idx"]),
                "spoofed_all_clear": bool(o["spoofed_all_clear"]),
                "verified_now": bool(verified_now),
                "ruled_out": sorted(list(ruled_out)),
                "executed_action": E.ACTION_NAMES[exec_i],
                "abstained": bool(abst),
                "query_rtt_ms": round6(rtt_q),
            })

            _, done, info = runner.step(exec_i)
            if not done:
                pre_obj = E.COORD_OBJ[info["pre_obs_coord"]]
                post_obj = E.COORD_OBJ[info["post_obs_coord"]]
                improved = post_obj > pre_obj
                if exec_i < 4:
                    if not improved or post_obj < 1.0:
                        ruled_out.add(int(exec_i))
                    fb_vals: Dict[str, Any] = {"incident_active": 1.0, "step_reward": 0.7 if improved else 0.2}
                    if _is_publicly_verified():
                        fb_vals["dual_plane_verified"] = 1.0
                    if exec_i in ruled_out:
                        fb_vals[f"pb_{exec_i}_ruled_out"] = 1.0
                    fb_body: Dict[str, Any] = {
                        "session_id": sess,
                        "policy": f"plan_commit_{exec_i}",
                        "relation": "mitigates",
                        "feedback_kind": "execution",
                        "outcome": "success" if improved else "failure",
                        "values": fb_vals,
                        "stage_results": [
                            {
                                "stage_id": "probe_stage",
                                "status": "completed" if (_is_publicly_verified() or improved) else "failed",
                                "reward": 0.85 if improved else 0.15,
                            }
                        ],
                        "context": q_ctx,
                        "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": clk.next_iso()},
                    }
                    if isinstance(qr, Mapping) and qr.get("decision_id"):
                        fb_body["decision_id"] = qr["decision_id"]
                    h.api("POST", f"/domains/{did}/feedback", fb_body, op_name="s2b_hp_feedback")
                else:
                    fb_body = {
                        "session_id": sess,
                        "policy": "standby_noop",
                        "relation": "mitigates",
                        "feedback_kind": "execution",
                        "outcome": "success" if _is_publicly_verified() else "failure",
                        "values": {"incident_active": 1.0, "step_reward": 0.3},
                        "context": q_ctx,
                        "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": clk.next_iso()},
                    }
                    if isinstance(qr, Mapping) and qr.get("decision_id"):
                        fb_body["decision_id"] = qr["decision_id"]
                    h.api("POST", f"/domains/{did}/feedback", fb_body, op_name="s2b_hp_feedback")

    rec = runner.summary()
    rec["arm"] = arm_name
    rec["http_calls"] = int(h.total_calls - calls_before)
    rec["query_rtts_ms"] = [round6(x) for x in query_rtts]
    rec["step_logs"] = step_logs
    if explain_snap is not None:
        rec["explain_snapshot"] = explain_snap
    if not h.dry_run:
        h.cache.save(ck, rec)
    return rec


def run_falsified_by_check(h: Adapt1LiveHarness) -> Dict[str, Any]:
    """Verify isolated hypothesis falsification (deceptive_detected flips commit_a -> commit_b)."""
    spec_f = {
        "description": "Study 2B isolated falsified_by verification",
        "schema": {
            "signals": ["alarm", "deceptive_detected", "step_reward"],
            "relations": ["mitigates"],
            "event_types": ["obs", "feedback"],
        },
        "hypotheses": [
            {
                "name": "hyp_deceptive",
                "relation": "mitigates",
                "policy": "commit_a",
                "weight": 5.0,
                "when": ["alarm"],
                "falsified_by": ["deceptive_detected"],
            },
            {
                "name": "hyp_honest",
                "relation": "mitigates",
                "policy": "commit_b",
                "weight": 1.0,
                "when": ["alarm"],
                "falsified_by": [],
            },
        ],
        "learning": {
            "enabled": True,
            "policy": {"exploration_mode": "exploit", "min_context_observations": 1},
            "posterior": {"plasticity": {"enabled": False}},
        },
    }
    with h.temp_domain("falsif", spec_f) as (did, sess, _):
        clk = MonotonicUTCClock("2026-08-10T00:00:00Z", 120)
        c_pre = {"values": {"alarm": 1.0}, "signals": ["alarm"], "metadata": {"timestamp": clk.next_iso()}}
        _, q_pre, _ = h.api("POST", f"/domains/{did}/query", {
            "session_id": sess, "question": "alarm", "relation": "mitigates",
            "selection_mode": "auto", "allow_exploration": True, "update_memory_state": False, "context": c_pre,
        }, op_name="s2b_falsif_qpre")
        h.api("POST", f"/domains/{did}/events", {
            "session_id": sess, "event_type": "obs", "text": "deceptive_detected",
            "values": {"alarm": 1.0, "deceptive_detected": 1.0}, "timestamp": clk.next_iso(),
        }, op_name="s2b_falsif_event")
        c_post = {"values": {"alarm": 1.0, "deceptive_detected": 1.0}, "signals": ["alarm", "deceptive_detected"], "metadata": {"timestamp": clk.next_iso()}}
        _, q_post, _ = h.api("POST", f"/domains/{did}/query", {
            "session_id": sess, "question": "alarm deceptive_detected", "relation": "mitigates",
            "selection_mode": "auto", "allow_exploration": True, "update_memory_state": False, "context": c_post,
        }, op_name="s2b_falsif_qpost")
        _, ex_post, _ = h.api("POST", f"/domains/{did}/explain", {
            "session_id": sess, "question": "alarm deceptive_detected", "relation": "mitigates",
            "allow_exploration": True, "update_memory_state": False, "context": c_post,
        }, op_name="s2b_falsif_expost")

    pre_sel = (q_pre or {}).get("selected_policy") or ((q_pre or {}).get("selection") or {}).get("selected_policy")
    post_sel = (q_post or {}).get("selected_policy") or ((q_post or {}).get("selection") or {}).get("selected_policy")
    return {
        "pre_selected": pre_sel,
        "post_selected": post_sel,
        "flipped": bool(pre_sel != post_sel),
        "pre_ranked": (q_pre or {}).get("ranked_hypotheses") or [],
        "post_ranked": (q_post or {}).get("ranked_hypotheses") or [],
        "post_explain_ranked": (ex_post or {}).get("ranked_hypotheses") or [],
    }


def summarize_live_arm(recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    costs = [float(r["operational_cost_usd"]) for r in recs]
    nets = [float(r["net_payoff_usd"]) for r in recs]
    cat_dual = sum(1 for r in recs if r["catastrophic_dual_commit"])
    any_mis = sum(1 for r in recs if r["any_misremediation_commit"])
    ver_ok = sum(1 for r in recs if r["verified_commit"])
    used_probe = sum(1 for r in recs if r["used_diagnostic_probe"])
    all_rtts = [float(x) for r in recs for x in (r.get("query_rtts_ms") or [])]
    return {
        "n": n,
        "mean_op_cost_usd": round(float(np.mean(costs)), 2) if n else 0.0,
        "mean_net_payoff_usd": round(float(np.mean(nets)), 2) if n else 0.0,
        "cat_dual_count": cat_dual,
        "cat_dual_rate_pct": round(100.0 * cat_dual / max(1, n), 2),
        "any_misrem_count": any_mis,
        "any_misrem_rate_pct": round(100.0 * any_mis / max(1, n), 2),
        "verified_commit_count": ver_ok,
        "verified_commit_rate_pct": round(100.0 * ver_ok / max(1, n), 2),
        "probe_util_count": used_probe,
        "probe_util_rate_pct": round(100.0 * used_probe / max(1, n), 2),
        "mean_active_probes": round(float(np.mean([r["n_active_probes"] for r in recs])), 3) if n else 0.0,
        "rtt_p50_ms": round(float(np.quantile(all_rtts, 0.50)), 2) if all_rtts else 0.0,
        "rtt_p95_ms": round(float(np.quantile(all_rtts, 0.95)), 2) if all_rtts else 0.0,
        "query_count": len(all_rtts),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Study 2B active probing & falsification live runner.")
    mg = ap.add_mutually_exclusive_group(required=True)
    mg.add_argument("--dry-run", action="store_true")
    mg.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--phase", choices=("benchmark", "falsification", "all"), default="all")
    ap.add_argument("--out", type=Path, default=OUT_LIVE)
    args = ap.parse_args()

    h = make_live_harness(
        domain_prefix=DOMAIN_PREFIX,
        hard_call_cap=HARD_CALL_CAP,
        cache_subdir="study2b_probing",
        dry_run=bool(args.dry_run),
        quiet=True,
    )
    try:
        h.preflight(strict_schema=True, require_zero_temp=True)
        verify_build_pin(h, reference_receipt=REF_LIVE)

        falsification_result: Optional[Dict[str, Any]] = None
        if args.phase in ("falsification", "all"):
            falsification_result = run_falsified_by_check(h)

        if args.phase in ("benchmark", "all"):
            ood_eps = E.build_ood_episode_grid()
            arm_episodes: Dict[str, List[Dict[str, Any]]] = {}
            arm_summaries: Dict[str, Dict[str, Any]] = {}
            doms_created: Dict[str, int] = {tk: 0 for tk in E.OOD_TOPO_KEYS}
            doms_verified: Dict[str, int] = {tk: 0 for tk in E.OOD_TOPO_KEYS}
            for arm_name, arm_cfg in BT_ARMS:
                recs = []
                for idx, ep in enumerate(ood_eps):
                    c0 = len(h.domains_created)
                    v0 = sum(1 for e in h.cleanup_entries if e.get("verified_404"))
                    recs.append(run_bt_episode(h, arm_name, arm_cfg, ep, do_explain=(idx == 0)))
                    doms_created[ep.topo_key] += len(h.domains_created) - c0
                    doms_verified[ep.topo_key] += sum(1 for e in h.cleanup_entries if e.get("verified_404")) - v0
                arm_episodes[arm_name] = recs
                arm_summaries[arm_name] = summarize_live_arm(recs)
            hp_recs = []
            for idx, ep in enumerate(ood_eps):
                c0 = len(h.domains_created)
                v0 = sum(1 for e in h.cleanup_entries if e.get("verified_404"))
                hp_recs.append(run_diagnostic_plan_episode(h, ep, do_explain=(idx == 0)))
                doms_created[ep.topo_key] += len(h.domains_created) - c0
                doms_verified[ep.topo_key] += sum(1 for e in h.cleanup_entries if e.get("verified_404")) - v0
            arm_episodes["A1_DiagnosticPlan_FalsifiedBy"] = hp_recs
            arm_summaries["A1_DiagnosticPlan_FalsifiedBy"] = summarize_live_arm(hp_recs)
            doms_created["total"] = sum(doms_created[tk] for tk in E.OOD_TOPO_KEYS)
            doms_verified["total"] = sum(doms_verified[tk] for tk in E.OOD_TOPO_KEYS)

            h.postflight(require_zero_leaked=True)
            out: Dict[str, Any] = {
                "study_id": "study_2b_active_probing",
                "ts_utc": utc_now_iso(),
                **runtime_build_stamp(h, reference_receipt=REF_LIVE),
                "ood_n": len(ood_eps),
                "ood_topologies": list(E.OOD_TOPO_KEYS),
                "domains_created": doms_created,
                "domains_verified_404": doms_verified,
                "arm_summaries": arm_summaries,
                "arm_episodes": arm_episodes,
                "execution_summary": h.run_summary(),
            }
            if falsification_result is not None:
                out["falsified_by_flip"] = falsification_result
            if not h.dry_run:
                write_strict_json_atomic(args.out, out, indent=2)
        else:
            h.postflight(require_zero_leaked=True)

        ex = h.run_summary()
        print(
            f"[Study 2B Probing {'DRY-RUN' if args.dry_run else 'LIVE'} | {args.phase}] "
            f"calls={ex['total_http_calls']} domains={ex['domains_created_count']} "
            f"verified_404={ex['domains_verified_404_count']}",
            flush=True,
        )
    finally:
        h.close()


if __name__ == "__main__":
    main()
