#!/usr/bin/env python3
"""Score Study 3 (SVB Five-Venue Constrained Tail Routing) across all N=8 controllers.

Computes full-denominator rankings (N=8: 7 controllers + constrained upper bound), trade-off deltas,
and paired Wilcoxon signed-rank tests with Holm-Bonferroni correction across the 16 paired episodes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
from scipy.stats import wilcoxon

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
REPO_ROOT = STUDY_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from svb_dataset import VENUE_ALIASES, round6, write_strict_json  # noqa: E402

DEFAULT_LIVE_JSON = STUDY_DIR / "results" / "adapt1_live_episodes.json"
DEFAULT_BASELINES_JSON = STUDY_DIR / "results" / "baseline_episodes.json"
DEFAULT_LEADERBOARD_JSON = REPO_ROOT / ".cache" / "study3_svb_routing_leaderboard.json"
DEFAULT_STATS_JSON = REPO_ROOT / ".cache" / "study3_statistical_comparisons.json"

HERO_CONTROLLER = "A1_DynamicPlan_Precond_Risk"
ORACLE_CONTROLLER = "Oracle_Constrained"


def paired_wilcoxon(
    x: Sequence[float],
    y: Sequence[float],
    alternative: str = "two-sided",
) -> Dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    diff = xa - ya
    mean_diff = float(np.mean(diff))
    med_diff = float(np.median(diff))
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_tie = int(len(diff) - n_pos - n_neg)
    if np.all(np.abs(diff) <= 1e-12):
        stat, pval = 0.0, 1.0
    else:
        res = wilcoxon(xa, ya, zero_method="wilcox", alternative=alternative)
        stat, pval = float(res.statistic), float(res.pvalue)
    return {
        "n": int(len(diff)),
        "mean_a": round6(float(np.mean(xa))),
        "mean_b": round6(float(np.mean(ya))),
        "mean_diff": round6(mean_diff),
        "median_diff": round6(med_diff),
        "wins_a": n_pos,
        "wins_b": n_neg,
        "ties": n_tie,
        "wilcoxon_stat": round6(stat),
        "p_raw": round6(pval),
    }


def holm_bonferroni(entries: Mapping[str, Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    keys = list(entries.keys())
    m = len(keys)
    order = sorted(keys, key=lambda k: entries[k]["p_raw"])
    running_max = 0.0
    out: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in entries.items()}
    for rank, key in enumerate(order):
        adj = min(1.0, float(entries[key]["p_raw"]) * (m - rank))
        running_max = max(running_max, adj)
        out[key]["p_holm"] = round6(running_max)
        out[key]["sig_05"] = bool(running_max < 0.05)
    return out


def build_scorecards(
    live_data: Mapping[str, Any],
    base_data: Mapping[str, Any],
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    all_per_ep: Dict[str, List[Dict[str, Any]]] = {}
    all_summary: Dict[str, Dict[str, Any]] = {}

    for arm, rows in live_data["per_episode"].items():
        all_per_ep[arm] = list(rows)
        summary_row = dict(live_data["summary"][arm])
        summary_row["kind"] = "adapt1_live"
        summary_row["violation_count_of_96"] = int(sum(int(r["violation_count"]) for r in rows))
        all_summary[arm] = summary_row

    for arm, rows in base_data["per_episode"].items():
        all_per_ep[arm] = list(rows)
        summary_row = dict(base_data["summary"][arm])
        summary_row["kind"] = "oracle" if arm == ORACLE_CONTROLLER else "executed_baseline"
        summary_row["violation_count_of_96"] = int(sum(int(r["violation_count"]) for r in rows))
        all_summary[arm] = summary_row

    n_full = len(all_summary)
    if n_full != 8:
        raise ValueError(f"Expected N=8 controllers in full denominator, found {n_full}")

    rank_cvar = sorted(
        all_summary.keys(),
        key=lambda m: (-all_summary[m]["step_tail_cvar10"], all_summary[m]["violation_rate_pct"]),
    )
    rank_util = sorted(
        all_summary.keys(),
        key=lambda m: (-all_summary[m]["mean_episode_utility"], all_summary[m]["violation_rate_pct"]),
    )
    rank_risk = sorted(
        all_summary.keys(),
        key=lambda m: (all_summary[m]["mean_next_risk"], all_summary[m]["violation_rate_pct"]),
    )

    for method in all_summary:
        all_summary[method]["rank_cvar10_full"] = f"{rank_cvar.index(method) + 1}/{n_full}"
        all_summary[method]["rank_util_full"] = f"{rank_util.index(method) + 1}/{n_full}"
        all_summary[method]["rank_risk_full"] = f"{rank_risk.index(method) + 1}/{n_full}"

    hero_util = [r["episode_utility"] for r in all_per_ep[HERO_CONTROLLER]]
    hero_tail = [r["tail_cvar20_step"] for r in all_per_ep[HERO_CONTROLLER]]
    hero_viol = [r["violation_rate"] for r in all_per_ep[HERO_CONTROLLER]]
    hero_risk = [r["mean_next_risk"] for r in all_per_ep[HERO_CONTROLLER]]

    competitors = [m for m in all_summary if m not in (HERO_CONTROLLER, ORACLE_CONTROLLER)]
    wilcox_util = holm_bonferroni(
        {m: paired_wilcoxon(hero_util, [r["episode_utility"] for r in all_per_ep[m]]) for m in competitors}
    )
    wilcox_tail = holm_bonferroni(
        {m: paired_wilcoxon(hero_tail, [r["tail_cvar20_step"] for r in all_per_ep[m]]) for m in competitors}
    )
    wilcox_viol = holm_bonferroni(
        {m: paired_wilcoxon(hero_viol, [r["violation_rate"] for r in all_per_ep[m]]) for m in competitors}
    )
    wilcox_risk = holm_bonferroni(
        {m: paired_wilcoxon(hero_risk, [r["mean_next_risk"] for r in all_per_ep[m]]) for m in competitors}
    )

    hero_s = all_summary[HERO_CONTROLLER]
    tradeoff_deltas: Dict[str, Dict[str, Any]] = {}
    for comp in competitors:
        cs = all_summary[comp]
        risk_red_pct = (
            100.0 * (cs["mean_next_risk"] - hero_s["mean_next_risk"]) / cs["mean_next_risk"]
            if cs["mean_next_risk"] > 0.0
            else 0.0
        )
        tradeoff_deltas[comp] = {
            "a1_mean_ep_util": round6(hero_s["mean_episode_utility"]),
            "rival_mean_ep_util": round6(cs["mean_episode_utility"]),
            "ep_util_delta": round6(hero_s["mean_episode_utility"] - cs["mean_episode_utility"]),
            "step_util_delta": round6(hero_s["mean_step_utility"] - cs["mean_step_utility"]),
            "ep_util_p_holm": wilcox_util[comp]["p_holm"],
            "a1_step_cvar10": round6(hero_s["step_tail_cvar10"]),
            "rival_step_cvar10": round6(cs["step_tail_cvar10"]),
            "step_cvar10_delta": round6(hero_s["step_tail_cvar10"] - cs["step_tail_cvar10"]),
            "ep_cvar20_delta": round6(hero_s["episode_tail_cvar20"] - cs["episode_tail_cvar20"]),
            "ep_tail_cvar_p_holm": wilcox_tail[comp]["p_holm"],
            "a1_risk": round6(hero_s["mean_next_risk"]),
            "rival_risk": round6(cs["mean_next_risk"]),
            "risk_reduction_pct": round6(risk_red_pct),
            "risk_p_holm": wilcox_risk[comp]["p_holm"],
        }

    build_meta = dict(live_data["build"])
    dataset_meta = {
        "path": "data/svb_five_venue_hourly.csv",
        "sha256": base_data["dataset_sha256"],
        "raw_hours": 97,
        "evaluated_steps": 96,
        "n_episodes": 16,
        "steps_per_episode": 6,
        "calibration_transitions": 45,
        "venues": list(VENUE_ALIASES),
    }

    leaderboard_doc = {
        "study_id": "03_bound_svb_five_venue_routing",
        "study_name": "SVB Five-Venue Constrained Tail Routing",
        "build": build_meta,
        "dataset": dataset_meta,
        "live_execution": dict(live_data["live_execution"]),
        "n_full_denominator": n_full,
        "n_executed": n_full,
        "n_non_oracle": n_full - 1,
        "unrunnable_refs": [],
        "leaderboard_by_tail_cvar10": [
            {"method": method, **all_summary[method]} for method in rank_cvar
        ],
    }

    stats_doc = {
        "study_id": "03_bound_svb_five_venue_routing",
        "build": build_meta,
        "reference_controller": HERO_CONTROLLER,
        "n_episodes": 16,
        "steps_per_episode": 6,
        "total_steps": 96,
        "n_full_denominator": n_full,
        "tradeoff_deltas_vs_competitors": tradeoff_deltas,
        "paired_wilcoxon_holm": {
            "reference_controller": HERO_CONTROLLER,
            "n_episodes": 16,
            "total_steps": 96,
            "n_full_denominator": n_full,
            "vs_competitors_ep_tail_cvar_holm": wilcox_tail,
            "vs_competitors_ep_util_holm": wilcox_util,
            "vs_competitors_next_risk_holm": wilcox_risk,
            "vs_competitors_violation_rate_holm": wilcox_viol,
        },
    }
    return leaderboard_doc, stats_doc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compute Study 3 full N=8 leaderboard and paired Wilcoxon/Holm statistics."
    )
    parser.add_argument("--live-json", type=Path, default=DEFAULT_LIVE_JSON)
    parser.add_argument("--baselines-json", type=Path, default=DEFAULT_BASELINES_JSON)
    parser.add_argument("--out-leaderboard", type=Path, default=DEFAULT_LEADERBOARD_JSON)
    parser.add_argument("--out-stats", type=Path, default=DEFAULT_STATS_JSON)
    args = parser.parse_args()

    live_data = json.loads(args.live_json.read_text(encoding="utf-8"))
    base_data = json.loads(args.baselines_json.read_text(encoding="utf-8"))
    leaderboard_doc, stats_doc = build_scorecards(live_data, base_data)
    write_strict_json(args.out_leaderboard, leaderboard_doc)
    write_strict_json(args.out_stats, stats_doc)
    print(
        json.dumps(
            {
                "leaderboard_file": args.out_leaderboard.name,
                "stats_file": args.out_stats.name,
                "n_full_denominator": leaderboard_doc["n_full_denominator"],
                "top_3_by_cvar10": [
                    {
                        "method": r["method"],
                        "rank_cvar10_full": r["rank_cvar10_full"],
                        "step_tail_cvar10": r["step_tail_cvar10"],
                        "mean_next_risk": r["mean_next_risk"],
                        "violation_rate_pct": r["violation_rate_pct"],
                    }
                    for r in leaderboard_doc["leaderboard_by_tail_cvar10"][:3]
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
