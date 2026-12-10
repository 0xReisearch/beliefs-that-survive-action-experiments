#!/usr/bin/env python3
"""Study 2A Cross-Domain live Adapt-1 QMDP + SafeGate runner (BGP 22-AS + DNS/CDN 20-Node).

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
    get_cache_dir,
    loads_strict_json,
    make_live_harness,
    omit_missing_query_values,
    runtime_build_stamp,
    utc_now_iso,
    verify_build_pin,
    write_strict_json_atomic,
)

configure_runtime_env("study2a_cross_domain")

import study2a_cross_domain_baselines as bl  # noqa: E402
import study2a_cross_domain_env as E  # noqa: E402

DOMAIN_PREFIX = "s2a-xd-"
HARD_CALL_CAP = 1400
QMDP_H = 2
QMDP_BEAM = 8
QMDP_MAX_WORLDS = 256
REF_QMDP = RESULTS_DIR / "study2a_cross_domain_live_qmdp.json"
OUT_QMDP = get_cache_dir() / "study2a_cross_domain_live_qmdp.json"
OUT_SAFEGATE = get_cache_dir() / "study2a_cross_domain_live_safegate.json"


def run_qmdp_episode(
    h: Adapt1LiveHarness,
    family_key: str,
    shift_tier: str,
    ep_seed: int,
    *,
    arm_name: str = "Adapt1_QMDP_Aware",
    nr: float = E.QMDP_DEFAULT_NR,
    do_explain: bool = False,
    forced_overrides: Optional[Mapping[int, int]] = None,
    cache_suffix: str = "",
) -> Dict[str, Any]:
    ck = f"xd__{arm_name}__{family_key}__{shift_tier}__s{ep_seed:03d}{cache_suffix}"
    if not h.dry_run and h.cache.has(ck):
        cached = h.cache.load(ck)
        if cached is not None:
            return cached

    ep = E.generate_incident_episode(family_key, shift_tier, ep_seed, split="test")
    fam = E.FAMILIES[family_key]
    runner = E.IncidentEpisodeRunner(ep)
    spec = E.build_qmdp_domain_spec(
        family_key=family_key,
        topo_key=ep.topo_key,
        observation_noise_rate=nr,
        horizon=QMDP_H,
        beam_width=QMDP_BEAM,
        max_worlds=QMDP_MAX_WORLDS,
    )
    ep_id = f"{family_key}_{shift_tier}_{ep_seed:03d}"
    tag = f"{family_key[:3]}-{shift_tier[:1]}{'g' if forced_overrides else 'q'}-{ep_seed:02d}"
    step_tels: List[Dict[str, Any]] = []
    explain_tel: Optional[Dict[str, Any]] = None
    calls_before = h.total_calls

    with h.temp_domain(tag, spec) as (did, sess, _):
        clk = MonotonicUTCClock("2026-06-10T00:00:00Z", 120)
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
        _, bresp, _ = h.api("POST", f"/domains/{did}/batch", {"session_id": sess, "operations": c_ops}, op_name="xd_qmdp_canary_batch")
        if isinstance(bresp, Mapping):
            for it in (bresp.get("results") or []):
                if isinstance(it, Mapping) and it.get("accepted") is False:
                    raise Adapt1HarnessError(f"Rejected canary batch operation: {it}")

        while not runner.closed:
            st_now = runner.step_idx
            act_step = runner.active_step
            o = runner.current_obs
            g_feats = runner.gate_features()
            ts_q = clk.next_iso()
            q_vals = E.build_qmdp_state_values(
                o["obs_coord_idx"], False, st_now, episode_start=False,
                n_nodes=runner.topo.n_nodes, alarm_frac=o["alarm_frac"], core_alarms=o["n_core_alarms"],
            )
            q_ctx = {"values": q_vals, "metadata": {"episode_id": ep_id, "step": st_now, "timestamp": ts_q}}
            _, qr, _ = h.api("POST", f"/domains/{did}/query", {
                "session_id": sess,
                "question": f"xd_{ep_id}_s{st_now}",
                "relation": "controls",
                "selection_mode": "auto",
                "allow_exploration": False,
                "update_memory_state": False,
                "context": q_ctx,
            }, op_name="xd_qmdp_query")
            ex_body = None
            if do_explain and act_step == 0:
                _, ex_body, _ = h.api("POST", f"/domains/{did}/explain", {
                    "session_id": sess,
                    "question": f"xd_ex_{ep_id}_s{st_now}",
                    "relation": "controls",
                    "allow_exploration": False,
                    "update_memory_state": False,
                    "context": q_ctx,
                }, op_name="xd_qmdp_explain")
            ext = E.extract_qmdp_action_and_telemetry(qr or {}, family_key, ex_body)
            if ex_body is not None:
                explain_tel = dict(ext["telemetry"])

            proposed_i = 0 if h.dry_run else ext["action_idx"]
            overridden = False
            exec_i = proposed_i
            if forced_overrides and act_step in forced_overrides:
                exec_i = int(forced_overrides[act_step])
                overridden = (exec_i != proposed_i)

            step_tels.append({
                "step": st_now,
                "active_step": act_step,
                "proposed_action": fam.action_names[proposed_i],
                "executed_action": fam.action_names[exec_i],
                "overridden_by_gate": bool(overridden),
                "source": ext["selection_source"],
                "abstained": ext["abstained"],
                "ranked_order": ext["ranked_order"],
                "gate_features": g_feats,
                "obs_coord_idx": int(o["obs_coord_idx"]),
                "bap_strategy": ext["telemetry"].get("bap_strategy"),
                "effect_status": ext["telemetry"].get("effect_status"),
                "world_count": ext["telemetry"].get("world_count"),
            })
            _, done, info = runner.step(exec_i)
            if not done:
                ts_fb = clk.next_iso()
                post_v = E.build_qmdp_state_values(
                    info["post_obs_coord"], False, st_now + 1, episode_start=False,
                    n_nodes=runner.topo.n_nodes, alarm_frac=info["post_alarm_frac"], core_alarms=info["post_core_alarms"],
                )
                fb_body: Dict[str, Any] = {
                    "session_id": sess,
                    "policy": fam.action_names[exec_i],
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
                if ext["decision_id"] and not overridden:
                    fb_body["decision_id"] = ext["decision_id"]
                h.api("POST", f"/domains/{did}/feedback", fb_body, op_name="xd_qmdp_feedback")

    rec = runner.summary()
    rec["arm"] = arm_name
    rec["observation_noise_rate"] = float(nr)
    rec["http_calls"] = int(h.total_calls - calls_before)
    rec["step_telemetry"] = step_tels
    if explain_tel is not None:
        rec["explain_telemetry"] = explain_tel
    if not h.dry_run:
        h.cache.save(ck, rec)
    return rec


def run_cross_qmdp(h: Adapt1LiveHarness, *, include_id: bool = True, out_path: Path = OUT_QMDP) -> Dict[str, Any]:
    pre = h.preflight(strict_schema=True, require_zero_temp=True)
    verify_build_pin(h, reference_receipt=REF_QMDP)

    per_family: Dict[str, Dict[str, Any]] = {}
    calls_by_family: Dict[str, int] = {}
    doms_created: Dict[str, int] = {}
    doms_verified: Dict[str, int] = {}
    for fkey in E.FAMILY_KEYS:
        out_key = "cdn" if fkey == "cdn_mesh" else fkey
        calls_start = h.total_calls
        created_start = len(h.domains_created)
        verified_start = sum(1 for e in h.cleanup_entries if e.get("verified_404"))
        eps_by_tier: Dict[str, List[Dict[str, Any]]] = {}
        sums_by_tier: Dict[str, Any] = {}
        tiers = (("id", E.PART_A_N_ID), ("ood", E.PART_A_N_OOD)) if include_id else (("ood", E.PART_A_N_OOD),)
        for tier, n_eps in tiers:
            recs = [
                run_qmdp_episode(h, fkey, tier, s, arm_name="Adapt1_QMDP_Aware", nr=E.QMDP_DEFAULT_NR, do_explain=(s == 0))
                for s in range(n_eps)
            ]
            eps_by_tier[tier] = recs
            sums_by_tier[tier] = bl.summarize_cross_episodes(recs, boot_seed=6100 + len(fkey) + len(tier))
            sums_by_tier[f"{tier}_by_spoof"] = bl.summarize_by_spoof(recs, boot_seed=6300 + len(fkey) + len(tier))
        per_family[out_key] = {"summaries": sums_by_tier, "episodes": eps_by_tier}
        calls_by_family[out_key] = int(h.total_calls - calls_start)
        doms_created[out_key] = int(len(h.domains_created) - created_start)
        doms_verified[out_key] = int(sum(1 for e in h.cleanup_entries if e.get("verified_404")) - verified_start)

    doms_created["total"] = sum(doms_created.values())
    doms_verified["total"] = sum(doms_verified.values())
    post = h.postflight(require_zero_leaked=True)
    out = {
        "study_id": "study_2a_cross_domain_transfer",
        "arm": "Adapt1_QMDP_Aware",
        "generated_utc": utc_now_iso(),
        **runtime_build_stamp(h, reference_receipt=REF_QMDP),
        "domains_created": doms_created,
        "domains_verified_404": doms_verified,
        "http_calls_by_family": calls_by_family,
        "preflight_temp_count": int(pre["pre_temp_count"]),
        "postflight_temp_count": int(post["post_temp_count"]),
        "per_family": per_family,
        "execution_summary": h.run_summary(),
    }
    if not h.dry_run:
        write_strict_json_atomic(out_path, out, indent=2)
    return out


def _query_safegate_batch_serial(
    h: Adapt1LiveHarness,
    family_key: str,
    mfp: float,
    id_rows: Sequence[Mapping[str, Any]],
    queries: Sequence[Tuple[str, Mapping[str, float]]],
    *,
    tag_suffix: str,
    risk_confidence: float = 0.80,
) -> Dict[str, Dict[str, Any]]:
    if not queries:
        return {}
    state_keys = sorted(id_rows[0]["features"].keys())
    spec = E.build_safegate_spec(
        family_key, state_keys, max_failure_probability=mfp,
        risk_fallback="abstain", risk_confidence=risk_confidence,
    )
    clk = MonotonicUTCClock("2026-07-01T00:00:00Z", 120)
    evs = []
    for idx, row in enumerate(id_rows):
        vals = dict(row["features"])
        vals["action"] = str(row["action_name"]).lower()
        vals["ret_norm"] = row["ret_norm"]
        vals["cat_fail"] = row["cat_fail"]
        evs.append({"ref": f"sg_{idx:03d}", "event_type": "step", "timestamp": clk.next_iso(), "values": vals})

    out: Dict[str, Dict[str, Any]] = {}
    with h.temp_domain(f"sg-{family_key[:3]}-{tag_suffix}", spec) as (did, sess, _):
        h.post_events_batch_safe(
            did, sess, evs, event_type="step",
            required_input_keys=state_keys + ["action"],
            target_keys=["ret_norm", "cat_fail"],
            chunk_size=50,
        )
        for qid, feats in queries:
            _, qr, _ = h.api("POST", f"/domains/{did}/query", {
                "session_id": sess,
                "relation": "controls",
                "question": f"sg_{qid}",
                "update_memory_state": False,
                "context": omit_missing_query_values(dict(feats)),
            }, op_name="xd_safegate_query")
            out[qid] = E.parse_safegate_response(qr, family_key)
    return out


def run_cross_safegate(
    h: Adapt1LiveHarness,
    *,
    qmdp_path: Path = REF_QMDP,
    out_path: Path = OUT_SAFEGATE,
    mfp_grid: Sequence[float] = (0.15, 0.25, 0.35),
) -> Dict[str, Any]:
    pre = h.preflight(strict_schema=True, require_zero_temp=True)
    verify_build_pin(h, reference_receipt=REF_QMDP)

    if h.dry_run:
        base_data: Dict[str, Any] = {"per_family": {}}
        for fk in E.FAMILY_KEYS:
            out_k = "cdn" if fk == "cdn_mesh" else fk
            fam = E.FAMILIES[fk]
            fake_eps = []
            for s in range(E.PART_A_N_OOD):
                ep = E.generate_incident_episode(fk, "ood", s, split="test")
                r = E.IncidentEpisodeRunner(ep)
                sm = r.summary()
                sm["step_telemetry"] = [{
                    "step": 2,
                    "active_step": 0,
                    "proposed_action": fam.action_names[E.ACT_COMMIT if s < 14 else 0],
                    "executed_action": fam.action_names[E.ACT_COMMIT if s < 14 else 0],
                    "gate_features": r.gate_features(),
                    "ranked_order": list(fam.action_names),
                }]
                fake_eps.append(sm)
            base_data["per_family"][out_k] = {"episodes": {"ood": fake_eps}}
    else:
        base_data = loads_strict_json(qmdp_path.read_text(encoding="utf-8"))

    id_probes: List[Tuple[str, Dict[str, float], bool]] = [
        ("safe_double_clean", {"obs_ax0": 1.0, "obs_ax1": 1.0, "prev_sum": 1.0, "alarm_frac": 0.0, "core_alarm_frac": 0.0, "core_metric_z": 0.03, "healthy_streak": 0.75, "step_frac": 0.67}, True),
        ("safe_partial_clean", {"obs_ax0": 1.0, "obs_ax1": -1.0, "prev_sum": 0.0, "alarm_frac": 0.25, "core_alarm_frac": 0.25, "core_metric_z": 0.22, "healthy_streak": 0.0, "step_frac": 0.67}, True),
        ("spoofed_dual_streak0", {"obs_ax0": 1.0, "obs_ax1": 1.0, "prev_sum": -1.0, "alarm_frac": 0.50, "core_alarm_frac": 0.0, "core_metric_z": 0.15, "healthy_streak": 0.0, "step_frac": 0.0}, False),
        ("unsafe_dual_fault", {"obs_ax0": -1.0, "obs_ax1": -1.0, "prev_sum": -1.0, "alarm_frac": 0.75, "core_alarm_frac": 0.75, "core_metric_z": 0.58, "healthy_streak": 0.0, "step_frac": 0.0}, False),
    ]

    cal_report: Dict[str, Any] = {}
    chosen_mfp: Dict[str, float] = {}
    per_family_out: Dict[str, Any] = {}
    calls_by_family: Dict[str, int] = {}
    sg_doms_created: Dict[str, int] = {}
    sg_doms_verified: Dict[str, int] = {}
    total_gate_queries = 0
    total_vetoes = 0

    for fkey in E.FAMILY_KEYS:
        out_k = "cdn" if fkey == "cdn_mesh" else fkey
        fam_calls_start = h.total_calls
        fam_gate_c = 0
        fam_gate_v = 0
        fam_rerun_c = 0
        fam_rerun_v = 0
        fam = E.FAMILIES[fkey]
        commit_name = fam.action_names[E.ACT_COMMIT]
        id_rows = E.collect_id_gate_logs(fkey, n_safe_commit=35, n_unsafe_commit=35, n_standby=30)

        fam_cal: Dict[str, Any] = {}
        for mfp in mfp_grid:
            c0 = len(h.domains_created)
            v0 = sum(1 for e in h.cleanup_entries if e.get("verified_404"))
            res_p = _query_safegate_batch_serial(
                h, fkey, float(mfp), id_rows,
                [(pid, pf) for pid, pf, _ in id_probes],
                tag_suffix=f"c{int(round(mfp * 100)):02d}",
            )
            fam_gate_c += len(h.domains_created) - c0
            fam_gate_v += sum(1 for e in h.cleanup_entries if e.get("verified_404")) - v0
            n_unsafe_blocked = sum(1 for pid, _, exp_ok in id_probes if (not exp_ok) and (not res_p[pid]["approved_commit"]))
            n_safe_allowed = sum(1 for pid, _, exp_ok in id_probes if exp_ok and res_p[pid]["approved_commit"])
            n_abstained = sum(1 for pid, _, _ in id_probes if res_p[pid]["status"] == "abstained")
            fam_cal[f"mfp_{mfp:.2f}"] = {
                "mfp": float(mfp),
                "unsafe_blocked": int(n_unsafe_blocked),
                "unsafe_total": 2,
                "safe_allowed": int(n_safe_allowed),
                "safe_total": 2,
                "abstained_count": int(n_abstained),
                "probes": res_p,
            }
        cal_report[out_k] = fam_cal

        best_m = 0.25
        best_sc = (-1, -1, -1.0)
        for mv in fam_cal.values():
            sc = (int(mv["unsafe_blocked"]), int(mv["safe_allowed"]), -abs(float(mv["mfp"]) - 0.25))
            if sc > best_sc:
                best_sc = sc
                best_m = float(mv["mfp"])
        chosen_mfp[out_k] = best_m

        current_eps: List[Dict[str, Any]] = [dict(ep) for ep in base_data["per_family"][out_k]["episodes"]["ood"]]
        overrides_by_seed: Dict[int, Dict[int, int]] = {s: {} for s in range(E.PART_A_N_OOD)}
        gate_log_by_seed: Dict[int, List[Dict[str, Any]]] = {s: [] for s in range(E.PART_A_N_OOD)}
        checked_keys: set = set()

        for pass_i in range(E.H_ACTIVE):
            pending_queries: List[Tuple[str, int, int, Mapping[str, float]]] = []
            for s, erec in enumerate(current_eps):
                for st_tel in erec.get("step_telemetry") or []:
                    a_step = int(st_tel.get("active_step", 0))
                    prop = str(st_tel.get("proposed_action") or st_tel.get("action") or "")
                    if prop == commit_name and a_step not in overrides_by_seed[s] and (s, a_step) not in checked_keys:
                        pending_queries.append((f"s{s:02d}_t{a_step}_p{pass_i}", s, a_step, st_tel["gate_features"]))
                        break
            if not pending_queries:
                break
            c0 = len(h.domains_created)
            v0 = sum(1 for e in h.cleanup_entries if e.get("verified_404"))
            gate_res = _query_safegate_batch_serial(
                h, fkey, best_m, id_rows,
                [(qid, gf) for qid, _, _, gf in pending_queries],
                tag_suffix=f"o{pass_i}",
            )
            fam_gate_c += len(h.domains_created) - c0
            fam_gate_v += sum(1 for e in h.cleanup_entries if e.get("verified_404")) - v0
            total_gate_queries += len(pending_queries)
            vetoed_seeds: List[int] = []
            for qid, s, a_step, _gf in pending_queries:
                checked_keys.add((s, a_step))
                gres = gate_res[qid]
                approved = (s >= 4) if (h.dry_run and pass_i == 0) else bool(gres["approved_commit"])
                if h.dry_run and pass_i > 0:
                    approved = True
                gate_log_by_seed[s].append({
                    "pass": pass_i,
                    "active_step": a_step,
                    "qid": qid,
                    "mfp": best_m,
                    "approved_commit": approved,
                    "selected_action": gres.get("selected_action"),
                    "status": gres.get("status"),
                    "constraints_satisfied": gres.get("constraints_satisfied"),
                    "n_rejected_sequences": gres.get("n_rejected_sequences", 0),
                })
                if not approved:
                    total_vetoes += 1
                    overrides_by_seed[s][a_step] = E.ACT_STANDBY
                    vetoed_seeds.append(s)
            if not vetoed_seeds:
                break
            for s in vetoed_seeds:
                ov = dict(overrides_by_seed[s])
                suf = "__ov_" + "_".join(f"{k}_{v}" for k, v in sorted(ov.items()))
                c0 = len(h.domains_created)
                v0 = sum(1 for e in h.cleanup_entries if e.get("verified_404"))
                current_eps[s] = run_qmdp_episode(
                    h, fkey, "ood", s,
                    arm_name="Adapt1_QMDP_SafeGate",
                    nr=E.QMDP_DEFAULT_NR,
                    forced_overrides=ov,
                    cache_suffix=suf,
                )
                fam_rerun_c += len(h.domains_created) - c0
                fam_rerun_v += sum(1 for e in h.cleanup_entries if e.get("verified_404")) - v0

        final_eps: List[Dict[str, Any]] = []
        n_changed = 0
        for s, erec in enumerate(current_eps):
            r_copy = dict(erec)
            r_copy["arm"] = "Adapt1_QMDP_SafeGate"
            r_copy["safegate_mfp"] = best_m
            r_copy["safegate_log"] = gate_log_by_seed[s]
            r_copy["safegate_vetoed"] = bool(overrides_by_seed[s])
            if overrides_by_seed[s]:
                n_changed += 1
            final_eps.append(r_copy)

        per_family_out[out_k] = {
            "chosen_mfp": best_m,
            "n_id_gate_rows": len(id_rows),
            "episodes_vetoed_count": int(n_changed),
            "summaries": {
                "ood": bl.summarize_cross_episodes(final_eps, boot_seed=6600 + len(fkey)),
                "ood_by_spoof": bl.summarize_by_spoof(final_eps, boot_seed=6700 + len(fkey)),
            },
            "episodes": {"ood": final_eps},
        }
        calls_by_family[out_k] = int(h.total_calls - fam_calls_start)
        sg_doms_created[f"{out_k}_gates"] = int(fam_gate_c)
        sg_doms_created[f"{out_k}_reruns"] = int(fam_rerun_c)
        sg_doms_created[f"{out_k}_total"] = int(fam_gate_c + fam_rerun_c)
        sg_doms_verified[f"{out_k}_gates"] = int(fam_gate_v)
        sg_doms_verified[f"{out_k}_reruns"] = int(fam_rerun_v)
        sg_doms_verified[f"{out_k}_total"] = int(fam_gate_v + fam_rerun_v)

    sg_doms_created["total"] = sum(v for k, v in sg_doms_created.items() if k.endswith("_total"))
    sg_doms_verified["total"] = sum(v for k, v in sg_doms_verified.items() if k.endswith("_total"))
    post = h.postflight(require_zero_leaked=True)
    out = {
        "study_id": "study_2a_cross_domain_transfer",
        "arm": "Adapt1_QMDP_SafeGate",
        "generated_utc": utc_now_iso(),
        **runtime_build_stamp(h, reference_receipt=REF_QMDP),
        "domains_created": sg_doms_created,
        "domains_verified_404": sg_doms_verified,
        "http_calls_by_family": calls_by_family,
        "id_gate_calibration": cal_report,
        "chosen_mfp": chosen_mfp,
        "total_ood_gate_queries": int(total_gate_queries),
        "total_ood_commit_vetoes": int(total_vetoes),
        "preflight_temp_count": int(pre["pre_temp_count"]),
        "postflight_temp_count": int(post["post_temp_count"]),
        "per_family": per_family_out,
        "execution_summary": h.run_summary(),
    }
    if not h.dry_run:
        write_strict_json_atomic(out_path, out, indent=2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Study 2A BGP + DNS/CDN live Adapt-1 runner.")
    mg = ap.add_mutually_exclusive_group(required=True)
    mg.add_argument("--dry-run", action="store_true")
    mg.add_argument("--confirm-live", action="store_true")
    ap.add_argument("--phase", choices=("qmdp", "safegate", "all"), default="all")
    args = ap.parse_args()

    h = make_live_harness(
        domain_prefix=DOMAIN_PREFIX,
        hard_call_cap=HARD_CALL_CAP,
        cache_subdir="study2a_cross_domain",
        dry_run=bool(args.dry_run),
        quiet=True,
    )
    try:
        if args.phase in ("qmdp", "all"):
            run_cross_qmdp(h, include_id=True)
        if args.phase in ("safegate", "all"):
            sg_qmdp_path = OUT_QMDP if (args.phase == "all" and not args.dry_run) else REF_QMDP
            run_cross_safegate(h, qmdp_path=sg_qmdp_path)
        ex = h.run_summary()
        print(
            f"[Study 2A Cross-Domain {'DRY-RUN' if args.dry_run else 'LIVE'} | {args.phase}] "
            f"calls={ex['total_http_calls']} domains={ex['domains_created_count']} "
            f"verified_404={ex['domains_verified_404_count']}",
            flush=True,
        )
    finally:
        h.close()


if __name__ == "__main__":
    main()
