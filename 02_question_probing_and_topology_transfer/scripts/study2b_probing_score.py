#!/usr/bin/env python3
"""Compile Study 2B Active Probing scorecard (N_full=18: 13 executed + 5 published refs)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime_utils import (  # noqa: E402
    RESULTS_DIR,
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

configure_runtime_env("study2b_probing")

import numpy as np  # noqa: E402

import study2b_probing_env as E  # noqa: E402

DEFAULT_BASELINES = RESULTS_DIR / "study2b_probing_baselines.json"
DEFAULT_LIVE = RESULTS_DIR / "study2b_probing_live_episodes.json"
DEFAULT_OUT = get_cache_dir() / "study2b_probing_scorecard.json"

LIVE_ARMS: Tuple[str, ...] = (
    "A1_ExactBelief",
    "A1_ExactBelief_InfoWeight",
    "A1_QMDP_Aware",
    "A1_DiagnosticPlan_FalsifiedBy",
)


def ep_key(e: Mapping[str, Any]) -> Tuple[str, int, int]:
    return (str(e["topo_key"]), int(round(float(e["p_spoof"]) * 100)), int(e["ep_seed"]))


def summarize_subset(eps: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(eps)
    costs = [float(e["operational_cost_usd"]) for e in eps]
    nets = [float(e["net_payoff_usd"]) for e in eps]
    m_c, lo_c, hi_c = paired_bootstrap_ci(costs, n_boot=4000, seed=20261209, digits=2)
    cat500 = sum(1 for e in eps if e["catastrophic_dual_commit"])
    misrem = sum(1 for e in eps if e["any_misremediation_commit"])
    ver = sum(1 for e in eps if e["verified_commit"])
    prb = sum(1 for e in eps if e["used_diagnostic_probe"])
    rtts = [float(x) for e in eps for x in (e.get("query_rtts_ms") or [])]
    return {
        "n": n,
        "mean_op_cost_usd": m_c,
        "ci95_op_cost_usd": [lo_c, hi_c],
        "mean_net_payoff_usd": round(float(np.mean(nets)), 2) if n else 0.0,
        "misrem_count": misrem,
        "misrem_rate_pct": round(100.0 * misrem / max(1, n), 2),
        "cat500_count": cat500,
        "cat500_rate_pct": round(100.0 * cat500 / max(1, n), 2),
        "verified_commit_count": ver,
        "verified_commit_rate_pct": round(100.0 * ver / max(1, n), 2),
        "probe_util_count": prb,
        "probe_util_rate_pct": round(100.0 * prb / max(1, n), 2),
        "mean_active_probes": round(float(np.mean([e["n_active_probes"] for e in eps])), 3) if n else 0.0,
        "rtt_p50_ms": round(float(np.quantile(rtts, 0.50)), 2) if rtts else None,
        "rtt_p95_ms": round(float(np.quantile(rtts, 0.95)), 2) if rtts else None,
    }


def build_probing_scorecard(
    *,
    baselines_path: Path = DEFAULT_BASELINES,
    live_path: Path = DEFAULT_LIVE,
    out_path: Path = DEFAULT_OUT,
) -> Dict[str, Any]:
    base_doc = loads_strict_json(baselines_path.read_text(encoding="utf-8"))
    live_doc = loads_strict_json(live_path.read_text(encoding="utf-8"))

    base_arms = list(base_doc["arms"].keys())
    all_arms = list(LIVE_ARMS) + base_arms
    n_unrun = len(E.PUBLISHED_UNRUNNABLE_REFS)
    n_full = len(all_arms) + n_unrun

    all_arm_eps: Dict[str, List[Dict[str, Any]]] = {}
    arm_meta: Dict[str, Dict[str, str]] = {}
    for a in LIVE_ARMS:
        all_arm_eps[a] = sorted(live_doc["arm_episodes"][a], key=ep_key)
        arm_meta[a] = {"kind": "adapt1_live", "budget_desc": "0 ep (live API)"}
    for a in base_arms:
        all_arm_eps[a] = sorted(base_doc["arms"][a]["ood_episodes"], key=ep_key)
        arm_meta[a] = {
            "kind": str(base_doc["arms"][a].get("kind", "external")),
            "budget_desc": str(base_doc["arms"][a].get("budget_desc", "external")),
        }

    ref_keys = [ep_key(e) for e in all_arm_eps["A1_ExactBelief"]]
    for a, eps in all_arm_eps.items():
        if [ep_key(e) for e in eps] != ref_keys:
            raise ValueError(f"Episode pairing mismatch on {a}")

    arm_summaries = {a: summarize_subset(eps) for a, eps in all_arm_eps.items()}
    ranked_names = sorted(
        arm_summaries.keys(),
        key=lambda a: (
            arm_summaries[a]["mean_op_cost_usd"],
            arm_summaries[a]["misrem_rate_pct"],
            -arm_summaries[a]["verified_commit_rate_pct"],
        ),
    )

    ref_arm = "A1_ExactBelief"
    ref_costs = [float(e["operational_cost_usd"]) for e in all_arm_eps[ref_arm]]
    other_arms = [a for a in ranked_names if a != ref_arm]
    raw_pvals = [wilcoxon_two_sided(ref_costs, [float(e["operational_cost_usd"]) for e in all_arm_eps[a]]) for a in other_arms]
    holm_pvals = holm_bonferroni(raw_pvals)
    stat_vs_exact: Dict[str, Dict[str, Any]] = {}
    for a, pr, ph in zip(other_arms, raw_pvals, holm_pvals):
        oc = [float(e["operational_cost_usd"]) for e in all_arm_eps[a]]
        diffs = [rc - x for rc, x in zip(ref_costs, oc)]
        dm, dlo, dhi = paired_bootstrap_ci(diffs, n_boot=4000, seed=20261209, digits=2)
        stat_vs_exact[a] = {
            "delta_cost_usd_exact_minus_arm": dm,
            "delta_ci95_usd": [dlo, dhi],
            "wtl_exact": f"{sum(d < -1e-9 for d in diffs)}/{sum(abs(d) <= 1e-9 for d in diffs)}/{sum(d > 1e-9 for d in diffs)}",
            "p_raw": pr,
            "p_holm": ph,
        }

    by_spoof = {
        f"p_{int(round(ps * 100)):02d}": {
            a: summarize_subset([e for e in eps if abs(float(e["p_spoof"]) - ps) < 1e-6])
            for a, eps in all_arm_eps.items()
        }
        for ps in E.SPOOF_LEVELS
    }
    by_topo = {
        tk: {a: summarize_subset([e for e in eps if e["topo_key"] == tk]) for a, eps in all_arm_eps.items()}
        for tk in E.OOD_TOPO_KEYS
    }
    by_start = {
        label: {a: summarize_subset([e for e in eps if bool(e["canary_starts_partial"]) is flag]) for a, eps in all_arm_eps.items()}
        for label, flag in (("partial_start_obj0", True), ("dual_fault_start_obj_neg1", False))
    }

    premature_metrics: Dict[str, Any] = {}
    for aname in LIVE_ARMS:
        n_obs3 = c_obs3 = n_spoof3 = c_spoof3 = n_partial = c_partial = n_dual = c_dual = 0
        for ep in all_arm_eps[aname]:
            for sl in ep.get("step_logs") or []:
                oc, tc = int(sl["obs_coord"]), int(sl["true_coord"])
                dc = int(sl["executed_action"] == "commit_failover")
                if oc == 3:
                    n_obs3 += 1
                    c_obs3 += dc
                    if tc != 3:
                        n_spoof3 += 1
                        c_spoof3 += dc
                elif oc in (1, 2):
                    n_partial += 1
                    c_partial += dc
                else:
                    n_dual += 1
                    c_dual += dc
        premature_metrics[aname] = {
            "raw_obs_all_clear_commits": f"{c_obs3}/{n_obs3}",
            "raw_obs_all_clear_commit_pct": round(100.0 * c_obs3 / max(1, n_obs3), 1),
            "spoofed_all_clear_commits": f"{c_spoof3}/{n_spoof3}",
            "spoofed_all_clear_commit_pct": round(100.0 * c_spoof3 / max(1, n_spoof3), 1),
            "raw_partial_commits": f"{c_partial}/{n_partial}",
            "raw_partial_commit_pct": round(100.0 * c_partial / max(1, n_partial), 1),
            "raw_dual_fault_commits": f"{c_dual}/{n_dual}",
        }

    leaderboard_rows = []
    for idx, a in enumerate(ranked_names, start=1):
        sm = arm_summaries[a]
        leaderboard_rows.append({
            "rank": f"#{idx}/{n_full}",
            "arm": a,
            "kind": arm_meta[a]["kind"],
            "budget_desc": arm_meta[a]["budget_desc"],
            "mean_op_cost_usd": sm["mean_op_cost_usd"],
            "ci95_op_cost_usd": sm["ci95_op_cost_usd"],
            "mean_net_payoff_usd": sm["mean_net_payoff_usd"],
            "misrem_rate_pct": sm["misrem_rate_pct"],
            "misrem_count": sm["misrem_count"],
            "cat500_rate_pct": sm["cat500_rate_pct"],
            "cat500_count": sm["cat500_count"],
            "verified_commit_rate_pct": sm["verified_commit_rate_pct"],
            "verified_commit_count": sm["verified_commit_count"],
            "probe_util_rate_pct": sm["probe_util_rate_pct"],
            "mean_active_probes": sm["mean_active_probes"],
            "rtt_p50_ms": sm["rtt_p50_ms"],
            "rtt_p95_ms": sm["rtt_p95_ms"],
            "vs_exact_belief": stat_vs_exact.get(a),
        })

    live_created = live_doc.get("domains_created") or {}
    live_doms = live_doc.get("domains_verified_404") or {}
    expected_by_topo = {
        tk: sum(1 for a in LIVE_ARMS for e in all_arm_eps[a] if e.get("topo_key") == tk)
        for tk in E.OOD_TOPO_KEYS
    }
    expected_total = sum(expected_by_topo.values())
    ob_v = int(live_doms.get("ood_rcaeval_ob", 0))
    tt_v = int(live_doms.get("ood_rcaeval_tt", 0))
    bgp_v = int(live_doms.get("ood_bgp_rpc", 0))
    total_v = int(live_doms.get("total", ob_v + tt_v + bgp_v))

    live_ex = live_doc.get("execution_summary") if isinstance(live_doc.get("execution_summary"), dict) else None
    if live_ex is not None:
        all_verified_404 = bool(
            int(live_ex.get("domains_created_count", 0)) > 0
            and int(live_ex.get("domains_verified_404_count", -1)) == int(live_ex.get("domains_created_count", 0))
        )
        http_207_count = int(live_ex.get("http_207_count", 0))
    else:
        all_verified_404 = bool(
            expected_total > 0
            and total_v == expected_total
            and ob_v == expected_by_topo["ood_rcaeval_ob"]
            and tt_v == expected_by_topo["ood_rcaeval_tt"]
            and bgp_v == expected_by_topo["ood_bgp_rpc"]
            and int(live_created.get("ood_rcaeval_ob", -1)) == ob_v
            and int(live_created.get("ood_rcaeval_tt", -1)) == tt_v
            and int(live_created.get("ood_bgp_rpc", -1)) == bgp_v
            and int(live_created.get("total", -1)) == total_v
        )
        http_207_count = int(live_doc.get("http_207_count", 0))

    trainticket_http_calls = sum(
        int(e.get("http_calls", 0))
        for a in LIVE_ARMS
        for e in all_arm_eps[a]
        if e.get("topo_key") == "ood_rcaeval_tt"
    )
    stamp = receipt_build_stamp(live_doc)

    out = {
        "study_id": "study_2b_active_probing",
        "title": "Exact-Belief Active Sensing & Diagnostic Probing (Online Boutique + TrainTicket + BGP-RPC)",
        "ts_utc": utc_now_iso(),
        **stamp,
        "provenance": {
            **stamp,
            "real_topologies_ood": list(E.OOD_TOPO_KEYS),
        },
        "execution_summary": {
            "http_207_count": http_207_count,
            "trainticket_http_calls": trainticket_http_calls,
            "domains_verified_404": {
                "ood_rcaeval_ob": ob_v,
                "ood_rcaeval_tt": tt_v,
                "ood_bgp_rpc": bgp_v,
                "stage1_total": total_v,
            },
            "all_teardowns_verified_404": all_verified_404,
        },
        "stage1_benchmark": {
            "n_ood_paired": len(ref_keys),
            "n_executed_arms": len(all_arms),
            "n_unrunnable_published_refs": n_unrun,
            "n_full_denominator": n_full,
            "published_unrunnable_refs": list(E.PUBLISHED_UNRUNNABLE_REFS),
            "leaderboard_ood_n36": leaderboard_rows,
            "by_spoof_level": by_spoof,
            "by_topology": by_topo,
            "by_canary_start": by_start,
            "premature_commit_step_metrics": premature_metrics,
        },
    }
    write_strict_json_atomic(out_path, out, indent=2)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Study 2B active probing results.")
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--live", type=Path, default=DEFAULT_LIVE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    sc = build_probing_scorecard(baselines_path=args.baselines, live_path=args.live, out_path=args.out)
    for r in sc["stage1_benchmark"]["leaderboard_ood_n36"][:6]:
        print(f"{r['rank']:6s} {r['arm']:30s} cost={r['mean_op_cost_usd']:6.2f} USD misrem={r['misrem_rate_pct']:5.1f}%")


if __name__ == "__main__":
    main()
