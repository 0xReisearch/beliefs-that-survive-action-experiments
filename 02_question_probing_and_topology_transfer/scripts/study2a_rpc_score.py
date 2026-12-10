#!/usr/bin/env python3
"""Compile Study 2A RPC Bridge Transfer scorecard (N_full=15: 10 executed + 5 published refs)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime_utils import (  # noqa: E402
    RESULTS_DIR,
    compute_cvar_10,
    compute_mcs_90,
    compute_sample_efficiency_crossover,
    configure_runtime_env,
    get_cache_dir,
    holm_bonferroni,
    loads_strict_json,
    paired_bootstrap_ci,
    receipt_build_stamp,
    utc_now_iso,
    wilcoxon_two_sided,
    write_strict_json_atomic,
)

configure_runtime_env("study2a_rpc")

import numpy as np  # noqa: E402

import study2a_rpc_baselines as bl  # noqa: E402
import study2a_rpc_env as E  # noqa: E402

DEFAULT_BASELINES = RESULTS_DIR / "study2a_rpc_baselines.json"
DEFAULT_LIVE = RESULTS_DIR / "study2a_rpc_live_episodes.json"
DEFAULT_OUT = get_cache_dir() / "study2a_rpc_scorecard.json"


def _wtl(a: Sequence[float], b: Sequence[float], tol: float = 1e-9) -> str:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    w = int(np.sum(xa - xb > tol))
    l = int(np.sum(xb - xa > tol))
    t = int(xa.size - w - l)
    return f"{w}/{t}/{l}"


def _rank_tier(
    eps_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    ref_arm: str,
    n_unrunnable: int,
    seed_base: int,
) -> Dict[str, Any]:
    scores = {a: [float(e["net_usd"]) for e in eps] for a, eps in eps_by_arm.items()}
    ordered = sorted(scores.keys(), key=lambda a: float(np.mean(scores[a])), reverse=True)
    ref_v = np.asarray(scores[ref_arm], dtype=np.float64)
    comp_arms = [a for a in ordered if a != ref_arm]
    raw_p = [wilcoxon_two_sided(scores[a], ref_v) for a in comp_arms]
    adj_p = holm_bonferroni(raw_p)
    pmap = {a: (pr, ph) for a, pr, ph in zip(comp_arms, raw_p, adj_p)}
    mcs = compute_mcs_90(scores, higher_is_better=True, alpha=0.10, n_boot=2000, seed=seed_base)

    rows: List[Dict[str, Any]] = []
    for rk, a in enumerate(ordered, start=1):
        sm = bl.summarize_rpc_episodes(eps_by_arm[a], boot_seed=seed_base + rk)
        diff = np.asarray(scores[a], dtype=np.float64) - ref_v
        dm, dlo, dhi = paired_bootstrap_ci(diff, n_boot=3000, seed=seed_base + 100 + rk, digits=2)
        pr, ph = pmap.get(a, (None, None))
        rows.append({
            "arm": a,
            "rank_executed": rk,
            "n_executed": len(ordered),
            "n_unrunnable_refs": int(n_unrunnable),
            "n_full": len(ordered) + int(n_unrunnable),
            **sm,
            "diff_vs_qmdp_usd": dm,
            "diff_ci95_lo_usd": dlo,
            "diff_ci95_hi_usd": dhi,
            "qmdp_wtl_vs_arm": _wtl(ref_v, scores[a], tol=1e-6) if a != ref_arm else "—",
            "p_wilcoxon_raw": pr,
            "p_wilcoxon_holm": ph,
            "in_mcs_90": bool(a in mcs["survivors"]),
            "mcs_p": mcs["p_values"][a],
        })
    return {
        "reference_arm": ref_arm,
        "n_executed": len(ordered),
        "n_unrunnable_refs": int(n_unrunnable),
        "n_full": len(ordered) + int(n_unrunnable),
        "mcs_90": mcs,
        "rows": rows,
    }


def build_rpc_scorecard(
    *,
    baselines_path: Path = DEFAULT_BASELINES,
    live_path: Path = DEFAULT_LIVE,
    out_path: Path = DEFAULT_OUT,
) -> Dict[str, Any]:
    bl_a = loads_strict_json(baselines_path.read_text(encoding="utf-8"))
    lv_a = loads_strict_json(live_path.read_text(encoding="utf-8"))

    n_unr = len(E.RPC_PUBLISHED_REFS)
    all_tier_keys = ("mesh_10n_id", "mesh_16n_scale", "mesh_20n_bridge", "ood_pooled_50")

    def _get_tier_eps(tk: str) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        if tk == "ood_pooled_50":
            out["Adapt1_QMDP_Aware"] = (
                lv_a["Adapt1_QMDP_Aware"]["episodes"]["mesh_16n_scale"]
                + lv_a["Adapt1_QMDP_Aware"]["episodes"]["mesh_20n_bridge"]
            )
            for aname, adoc in bl_a["direct_arms"].items():
                out[aname] = adoc["episodes"]["mesh_16n_scale"] + adoc["episodes"]["mesh_20n_bridge"]
            for rname, rdoc in bl_a["rl_arms"].items():
                out[f"{rname}@20k"] = (
                    rdoc["final_eval"]["episodes"]["mesh_16n_scale"]
                    + rdoc["final_eval"]["episodes"]["mesh_20n_bridge"]
                )
        else:
            out["Adapt1_QMDP_Aware"] = lv_a["Adapt1_QMDP_Aware"]["episodes"][tk]
            for aname, adoc in bl_a["direct_arms"].items():
                out[aname] = adoc["episodes"][tk]
            for rname, rdoc in bl_a["rl_arms"].items():
                out[f"{rname}@20k"] = rdoc["final_eval"]["episodes"][tk]
        return out

    tiers: Dict[str, Any] = {}
    for i_t, tk in enumerate(all_tier_keys):
        tiers[tk] = _rank_tier(_get_tier_eps(tk), "Adapt1_QMDP_Aware", n_unr, seed_base=7000 + i_t * 300)

    rl_curves: Dict[str, Any] = {}
    for rname, rdoc in bl_a["rl_arms"].items():
        ckpts = rdoc["checkpoints"]
        crossovers: Dict[str, Any] = {}
        per_tier_curve: Dict[str, List[Dict[str, Any]]] = {}
        for tk in all_tier_keys:
            q_mean = float(lv_a["Adapt1_QMDP_Aware"]["summaries"][tk]["mean_net_usd"])
            pairs = [(int(c["target_episodes"]), float(c["summaries"][tk]["mean_net_usd"])) for c in ckpts]
            crossovers[tk] = compute_sample_efficiency_crossover(pairs, q_mean)
            per_tier_curve[tk] = [
                {
                    "target_episodes": int(c["target_episodes"]),
                    "actual_episodes": int(c["actual_train_episodes"]),
                    "mean_net_usd": float(c["summaries"][tk]["mean_net_usd"]),
                    "cvar_10_usd": float(c["summaries"][tk]["cvar_10_usd"]),
                    "catastrophic_commit_pct": float(c["summaries"][tk]["catastrophic_commit_pct"]),
                    "full_recovery_pct": float(c["summaries"][tk]["full_recovery_pct"]),
                }
                for c in ckpts
            ]
        rl_curves[rname] = {"crossovers_vs_qmdp": crossovers, "curves": per_tier_curve}

    ood_eps_map = _get_tier_eps("ood_pooled_50")
    sla_sweep_ood: List[Dict[str, Any]] = []
    for pen in E.SLA_PENALTY_SWEEP_USD:
        row_s: Dict[str, Any] = {"cat_commit_penalty_usd": float(pen)}
        for aname, eps in ood_eps_map.items():
            repriced = [E.recompute_net_usd_for_penalty(e, pen) for e in eps]
            row_s[aname] = {
                "mean_usd": round(float(np.mean(repriced)), 2),
                "cvar_10_usd": compute_cvar_10(repriced),
            }
        sla_sweep_ood.append(row_s)

    qmdp_explain_checks = {
        tk: lv_a["Adapt1_QMDP_Aware"]["episodes"][tk][0].get("explain_telemetry")
        for tk in E.TIER_KEYS
    }

    scorecard = {
        "study_id": "study_2a_rpc_bridge_transfer",
        "title": "Zero-Shot Unseen Topology Failover: RPC Service Meshes (10-Node ID, 16-Node Scale, 20-Node Bridge)",
        "generated_utc": utc_now_iso(),
        **receipt_build_stamp(lv_a),
        "denominator": {
            "n_executed": tiers["ood_pooled_50"]["n_executed"],
            "n_unrunnable_published_refs": n_unr,
            "n_full": tiers["ood_pooled_50"]["n_full"],
        },
        "rpc_transfer": {
            "n_test_per_tier": bl_a["n_test_per_tier"],
            "n_ood_pooled": 50,
            "m_canary": E.M_CANARY,
            "h_active": E.H_ACTIVE,
            "p_fix": E.P_FIX_DEFAULT,
            "p_spoof": E.P_SPOOF_DEFAULT,
            "sla_usd": bl_a["sla_usd"],
            "terminal_reward_map": lv_a["terminal_reward_map"],
            "static_threshold_safe_calibration": bl_a["static_threshold_safe_calibration"],
            "unrunnable_published_refs": list(E.RPC_PUBLISHED_REFS),
            "tiers": tiers,
            "rl_sample_efficiency": rl_curves,
            "safety_ablation_16n": {
                k: v for k, v in lv_a["Adapt1_QMDP_Aware_Safety_ablation"].items() if k != "episodes"
            },
            "sla_penalty_sensitivity_ood_50": sla_sweep_ood,
            "qmdp_explain_telemetry": qmdp_explain_checks,
        },
    }
    write_strict_json_atomic(out_path, scorecard, indent=2)
    return scorecard


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Study 2A RPC bridge results.")
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--live", type=Path, default=DEFAULT_LIVE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    sc = build_rpc_scorecard(baselines_path=args.baselines, live_path=args.live, out_path=args.out)
    for r in sc["rpc_transfer"]["tiers"]["ood_pooled_50"]["rows"][:5]:
        print(f"#{r['rank_executed']}/{r['n_full']} {r['arm']:28s} mean={r['mean_net_usd']:+9.1f} USD cat={r['catastrophic_commit_count']}/{r['n']}")


if __name__ == "__main__":
    main()
