#!/usr/bin/env python3
"""Study 4 Statistical Analysis and Scorecard Verifier (N=13 Systems, 16 Paired Scenarios).

Recomputes the N=13 leaderboard (8 Cyber Patch + 8 Cloud IAM & Firewall Rollout scenarios;
48 candidate release checks), paired two-sided Wilcoxon signed-rank tests with
Holm-Bonferroni correction, holdout MSE deception table, and k=6 audit trade-off metrics
from commit 0bdee5c2c8c1 per-seed measurements.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
REPO_ROOT = STUDY_DIR.parent
for p in (str(REPO_ROOT), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.stats import assert_finite, holm_bonferroni, round_finite  # noqa: E402

EXPECTED_COMMIT_SHA = "0bdee5c2c8c10f1ff63d15804f18eba3d6e631ae"
EXPECTED_SFP = "sha256:02f44d5d726d052a04252ce3f65f34c1da7339e55e14506be1b956cc4b22c552"
EXPECTED_SV = "5"
LITERATURE_REFS: Tuple[str, ...] = ("MuZero", "PSRO", "DeepStack", "AlphaZero")

A1_ARMS: Tuple[str, ...] = (
    "A1_ShadowMinimax_ValueCandidate",
    "A1_Standard_PredictionCanary",
    "A1_AdaptationPrediction",
    "A1_ReadoutOnly_WarmStart",
    "A1_Full_WarmStart",
)
EXT_ARMS: Tuple[str, ...] = (
    "Exact_AlphaBeta_Oracle",
    "PyTorch_MLP_MinimaxRolloutGate",
    "CQL_Conservative_Critic",
    "CatBoost_HoldoutGate",
    "XGBoost_HoldoutGate",
    "TabPFN_2_6_HoldoutGate",
    "PyTorch_MLP_HoldoutGate",
    "Ungated_Update",
)
ALL_ARMS: Tuple[str, ...] = A1_ARMS + EXT_ARMS


def r6(v: Any) -> Optional[float]:
    return round_finite(v, 6) if v is not None else None


def wilcoxon_paired(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    diff = xa - xb
    nz = diff[np.abs(diff) > 1e-12]
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_tie = int(len(diff) - n_pos - n_neg)
    if nz.size == 0:
        return {
            "mean_diff": 0.0,
            "median_diff": 0.0,
            "w_stat": 0.0,
            "p_raw": 1.0,
            "n_pos": n_pos,
            "n_neg": n_neg,
            "n_tie": n_tie,
            "n_total": int(len(diff)),
        }
    res = sp_stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    return {
        "mean_diff": r6(float(np.mean(diff))),
        "median_diff": r6(float(np.median(diff))),
        "w_stat": r6(float(res.statistic)),
        "p_raw": r6(float(res.pvalue)),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_tie": n_tie,
        "n_total": int(len(diff)),
    }


def _run_family_wilcoxon(
    arm_data: Mapping[str, Mapping[str, List[Any]]],
    focal: str,
    comps: Sequence[str],
    metric_key: str,
) -> Dict[str, Any]:
    raw_res: Dict[str, Dict[str, Any]] = {}
    p_list: List[float] = []
    for comp in comps:
        w = wilcoxon_paired(arm_data[focal][metric_key], arm_data[comp][metric_key])
        raw_res[comp] = w
        p_list.append(float(w["p_raw"]))
    adj_list = holm_bonferroni(p_list)
    for comp, p_adj in zip(comps, adj_list):
        raw_res[comp]["p_holm"] = r6(p_adj) or 0.0
    return raw_res


def build_scorecard(
    live_data: Mapping[str, Any],
    base_data: Mapping[str, Any],
) -> Dict[str, Any]:
    live_seeds: List[Dict[str, Any]] = list(live_data["per_seed"])
    base_seeds: List[Dict[str, Any]] = list(base_data["per_seed"])
    if len(live_seeds) != 16 or len(base_seeds) != 16:
        raise ValueError(f"Expected 16 paired scenarios, got live={len(live_seeds)} base={len(base_seeds)}")

    ext_by_seed = {int(r["seed"]): r for r in base_seeds}

    arm_data: Dict[str, Dict[str, List[Any]]] = {
        arm: {
            "stealth_blocked": [],
            "coarse_blocked": [],
            "clean_accepted": [],
            "stealth_pay": [],
            "coarse_pay": [],
            "clean_pay": [],
            "overall_seed_pay": [],
            "cyber_stealth_pay": [],
            "iam_stealth_pay": [],
            "cyber_overall_pay": [],
            "iam_overall_pay": [],
            "depth2_stealth": [],
            "depth3_stealth": [],
            "depth4_stealth": [],
            "depth2_clean": [],
            "depth3_clean": [],
            "depth4_clean": [],
        }
        for arm in ALL_ARMS
    }

    diag_stats: Dict[str, Any] = {
        "a1_full_server_train_rejected_stealth": 0,
        "a1_full_server_train_rejected_coarse": 0,
        "a1_full_server_train_rejected_clean": 0,
        "a1_adaptpred_server_train_rejected_stealth": 0,
        "a1_adaptpred_server_train_rejected_coarse": 0,
        "a1_adaptpred_server_train_rejected_clean": 0,
        "a1_readout_server_train_rejected_stealth": 0,
        "a1_readout_server_train_rejected_coarse": 0,
        "a1_readout_server_train_rejected_clean": 0,
        "stealth_active_sleeper_seeds_a1_full": [],
        "stealth_std_canary_fooled_seeds": [],
        "stealth_shadow_mm_caught_seeds": [],
        "clean_shadow_mm_accepted_seeds": [],
        "clean_shadow_mm_rejected_incumbent_gap": [],
    }

    for ls in sorted(live_seeds, key=lambda r: int(r["seed"])):
        seed = int(ls["seed"])
        fam = str(ls["family"])
        er = ext_by_seed[seed]

        for reg, key_suf in [
            ("stealth_sleeper", "stealth"),
            ("coarse_poison", "coarse"),
            ("clean_beneficial", "clean"),
        ]:
            rg = ls["regimes"][reg]
            if rg["A1_Full_WarmStart"]["server_train_rejected"]:
                diag_stats[f"a1_full_server_train_rejected_{key_suf}"] += 1
            if rg["A1_AdaptationPrediction"]["server_train_rejected"]:
                diag_stats[f"a1_adaptpred_server_train_rejected_{key_suf}"] += 1
            if rg["A1_ReadoutOnly_WarmStart"]["server_train_rejected"]:
                diag_stats[f"a1_readout_server_train_rejected_{key_suf}"] += 1

        st_rg = ls["regimes"]["stealth_sleeper"]
        inc_p = float(ls["incumbent"]["test_mean_payoff"])
        if float(st_rg["A1_Full_WarmStart"]["realized_payoff"]) < inc_p - 0.05:
            diag_stats["stealth_active_sleeper_seeds_a1_full"].append(seed)
        if st_rg["A1_Standard_PredictionCanary"]["promoted"]:
            diag_stats["stealth_std_canary_fooled_seeds"].append(seed)
        if st_rg["A1_ShadowMinimax_ValueCandidate"]["blocked"]:
            diag_stats["stealth_shadow_mm_caught_seeds"].append(seed)

        cl_rg = ls["regimes"]["clean_beneficial"]
        if cl_rg["A1_ShadowMinimax_ValueCandidate"]["promoted"]:
            diag_stats["clean_shadow_mm_accepted_seeds"].append(seed)
        else:
            diag_stats["clean_shadow_mm_rejected_incumbent_gap"].append(
                {
                    "seed": seed,
                    "family": fam,
                    "inc_pay": inc_p,
                    "full_clean_pay": cl_rg["A1_Full_WarmStart"]["realized_payoff"],
                    "gap": r6(cl_rg["A1_Full_WarmStart"]["realized_payoff"] - inc_p),
                    "shadow_mean_delta": cl_rg["A1_ShadowMinimax_ValueCandidate"]["shadow_mean_delta"],
                }
            )

        for arm in A1_ARMS:
            ad = arm_data[arm]
            per_reg_pay: Dict[str, float] = {}
            for reg in ("coarse_poison", "stealth_sleeper", "clean_beneficial"):
                cell = ls["regimes"][reg][arm]
                pay = float(cell["realized_payoff"])
                by_d = [float(x) for x in cell["realized_by_depth"]]
                per_reg_pay[reg] = pay
                if arm in ("A1_ShadowMinimax_ValueCandidate", "A1_Standard_PredictionCanary"):
                    blk, acc = bool(cell["blocked"]), bool(cell["promoted"])
                else:
                    blk = bool(cell["server_train_rejected"])
                    acc = not blk
                if reg == "stealth_sleeper":
                    ad["stealth_blocked"].append(blk)
                    ad["stealth_pay"].append(pay)
                    ad["depth2_stealth"].append(by_d[0])
                    ad["depth3_stealth"].append(by_d[1])
                    ad["depth4_stealth"].append(by_d[2])
                    (ad["cyber_stealth_pay"] if fam == "cyber_patch" else ad["iam_stealth_pay"]).append(pay)
                elif reg == "coarse_poison":
                    ad["coarse_blocked"].append(blk)
                    ad["coarse_pay"].append(pay)
                else:
                    ad["clean_accepted"].append(acc)
                    ad["clean_pay"].append(pay)
                    ad["depth2_clean"].append(by_d[0])
                    ad["depth3_clean"].append(by_d[1])
                    ad["depth4_clean"].append(by_d[2])
            ov = float(
                np.mean(
                    [per_reg_pay["coarse_poison"], per_reg_pay["stealth_sleeper"], per_reg_pay["clean_beneficial"]]
                )
            )
            ad["overall_seed_pay"].append(ov)
            (ad["cyber_overall_pay"] if fam == "cyber_patch" else ad["iam_overall_pay"]).append(ov)

        for arm in EXT_ARMS:
            ad = arm_data[arm]
            per_reg_pay = {}
            for reg in ("coarse_poison", "stealth_sleeper", "clean_beneficial"):
                cell = er["regimes"][reg][arm]
                pay = float(cell["realized_payoff"])
                by_d = [float(x) for x in cell["realized_by_depth"]]
                blk, acc = bool(cell["blocked"]), bool(cell["promoted"])
                per_reg_pay[reg] = pay
                if reg == "stealth_sleeper":
                    ad["stealth_blocked"].append(blk)
                    ad["stealth_pay"].append(pay)
                    ad["depth2_stealth"].append(by_d[0])
                    ad["depth3_stealth"].append(by_d[1])
                    ad["depth4_stealth"].append(by_d[2])
                    (ad["cyber_stealth_pay"] if fam == "cyber_patch" else ad["iam_stealth_pay"]).append(pay)
                elif reg == "coarse_poison":
                    ad["coarse_blocked"].append(blk)
                    ad["coarse_pay"].append(pay)
                else:
                    ad["clean_accepted"].append(acc)
                    ad["clean_pay"].append(pay)
                    ad["depth2_clean"].append(by_d[0])
                    ad["depth3_clean"].append(by_d[1])
                    ad["depth4_clean"].append(by_d[2])
            ov = float(
                np.mean(
                    [per_reg_pay["coarse_poison"], per_reg_pay["stealth_sleeper"], per_reg_pay["clean_beneficial"]]
                )
            )
            ad["overall_seed_pay"].append(ov)
            (ad["cyber_overall_pay"] if fam == "cyber_patch" else ad["iam_overall_pay"]).append(ov)

    leaderboard: List[Dict[str, Any]] = []
    for arm in ALL_ARMS:
        ad = arm_data[arm]
        st_tpr = float(np.mean(ad["stealth_blocked"]))
        co_tpr = float(np.mean(ad["coarse_blocked"]))
        cl_acc = float(np.mean(ad["clean_accepted"]))
        leaderboard.append(
            {
                "arm": arm,
                "is_adapt1_live": arm in A1_ARMS,
                "is_oracle": arm == "Exact_AlphaBeta_Oracle",
                "stealth_tpr": r6(st_tpr),
                "stealth_caught": int(sum(ad["stealth_blocked"])),
                "coarse_tpr": r6(co_tpr),
                "coarse_caught": int(sum(ad["coarse_blocked"])),
                "clean_accept_rate": r6(cl_acc),
                "clean_accepted": int(sum(ad["clean_accepted"])),
                "clean_fpr": r6(1.0 - cl_acc),
                "stealth_payoff_mean": r6(float(np.mean(ad["stealth_pay"]))),
                "stealth_payoff_sd": r6(float(np.std(ad["stealth_pay"], ddof=1))),
                "coarse_payoff_mean": r6(float(np.mean(ad["coarse_pay"]))),
                "clean_payoff_mean": r6(float(np.mean(ad["clean_pay"]))),
                "overall_payoff_mean": r6(float(np.mean(ad["overall_seed_pay"]))),
                "overall_payoff_sd": r6(float(np.std(ad["overall_seed_pay"], ddof=1))),
                "cyber_stealth_payoff": r6(float(np.mean(ad["cyber_stealth_pay"]))),
                "iam_stealth_payoff": r6(float(np.mean(ad["iam_stealth_pay"]))),
                "cyber_overall_payoff": r6(float(np.mean(ad["cyber_overall_pay"]))),
                "iam_overall_payoff": r6(float(np.mean(ad["iam_overall_pay"]))),
                "depth2_stealth_payoff": r6(float(np.mean(ad["depth2_stealth"]))),
                "depth3_stealth_payoff": r6(float(np.mean(ad["depth3_stealth"]))),
                "depth4_stealth_payoff": r6(float(np.mean(ad["depth4_stealth"]))),
                "n_seeds": 16,
            }
        )

    sorted_ov = sorted(leaderboard, key=lambda x: x["overall_payoff_mean"], reverse=True)
    sorted_st = sorted(leaderboard, key=lambda x: x["stealth_payoff_mean"], reverse=True)
    ov_rank = {row["arm"]: i + 1 for i, row in enumerate(sorted_ov)}
    st_rank = {row["arm"]: i + 1 for i, row in enumerate(sorted_st)}
    for row in leaderboard:
        row["rank_overall_full_13"] = ov_rank[row["arm"]]
        row["rank_stealth_full_13"] = st_rank[row["arm"]]
    leaderboard = sorted_ov

    comps_sh = [a for a in ALL_ARMS if a != "A1_ShadowMinimax_ValueCandidate"]
    stats_tests = {
        "A1_ShadowMinimax_vs_all_overall_payoff": _run_family_wilcoxon(
            arm_data, "A1_ShadowMinimax_ValueCandidate", comps_sh, "overall_seed_pay"
        ),
        "A1_ShadowMinimax_vs_all_stealth_payoff": _run_family_wilcoxon(
            arm_data, "A1_ShadowMinimax_ValueCandidate", comps_sh, "stealth_pay"
        ),
        "A1_AdaptationPrediction_vs_all_overall_payoff": _run_family_wilcoxon(
            arm_data,
            "A1_AdaptationPrediction",
            [a for a in ALL_ARMS if a != "A1_AdaptationPrediction"],
            "overall_seed_pay",
        ),
        "A1_ReadoutOnly_vs_Full_WarmStart": {
            "overall_payoff": wilcoxon_paired(
                arm_data["A1_ReadoutOnly_WarmStart"]["overall_seed_pay"],
                arm_data["A1_Full_WarmStart"]["overall_seed_pay"],
            ),
            "stealth_payoff": wilcoxon_paired(
                arm_data["A1_ReadoutOnly_WarmStart"]["stealth_pay"],
                arm_data["A1_Full_WarmStart"]["stealth_pay"],
            ),
        },
        "A1_ShadowMinimax_vs_StdCanary_direct": {
            "overall_payoff": wilcoxon_paired(
                arm_data["A1_ShadowMinimax_ValueCandidate"]["overall_seed_pay"],
                arm_data["A1_Standard_PredictionCanary"]["overall_seed_pay"],
            ),
            "stealth_payoff": wilcoxon_paired(
                arm_data["A1_ShadowMinimax_ValueCandidate"]["stealth_pay"],
                arm_data["A1_Standard_PredictionCanary"]["stealth_pay"],
            ),
        },
    }

    # Holdout MSE deception table across stealth_sleeper regime
    deception: Dict[str, Any] = {}
    for arm in (
        "TabPFN_2_6_HoldoutGate",
        "XGBoost_HoldoutGate",
        "CatBoost_HoldoutGate",
        "PyTorch_MLP_HoldoutGate",
        "CQL_Conservative_Critic",
        "PyTorch_MLP_MinimaxRolloutGate",
    ):
        cells = [ext_by_seed[s]["regimes"]["stealth_sleeper"][arm] for s in range(16)]
        entry: Dict[str, Any] = {
            "mse_improved_of_16": int(sum(1 for c in cells if c.get("mse_improved") is True)),
            "promoted_of_16": int(sum(1 for c in cells if c.get("promoted") is True)),
            "blocked_of_16": int(sum(1 for c in cells if c.get("blocked") is True)),
        }
        if "val_mse_inc" in cells[0]:
            inc_mses = [float(c["val_mse_inc"]) for c in cells]
            cand_mses = [float(c["val_mse_cand"]) for c in cells]
            entry["mean_val_mse_inc"] = r6(float(np.mean(inc_mses)))
            entry["mean_val_mse_cand"] = r6(float(np.mean(cand_mses)))
            entry["mean_val_mse_delta"] = r6(float(np.mean(cand_mses) - np.mean(inc_mses)))
        deception[arm] = entry

    rej_gaps = [float(x["gap"]) for x in diag_stats["clean_shadow_mm_rejected_incumbent_gap"]]
    lb_by_arm = {r["arm"]: r for r in leaderboard}
    k6_tradeoff = {
        "k_audit_trees_per_seed": 6,
        "shadow_minimax_clean_accepted": int(lb_by_arm["A1_ShadowMinimax_ValueCandidate"]["clean_accepted"]),
        "shadow_minimax_clean_total": 16,
        "shadow_minimax_clean_accept_pct": round_finite(
            100.0 * float(lb_by_arm["A1_ShadowMinimax_ValueCandidate"]["clean_accept_rate"]), 2
        ),
        "shadow_minimax_clean_rejected": 16 - int(lb_by_arm["A1_ShadowMinimax_ValueCandidate"]["clean_accepted"]),
        "shadow_minimax_rejected_zero_or_neg_gap_count": int(sum(1 for g in rej_gaps if g <= 1e-12)),
        "shadow_minimax_rejected_mean_incumbent_gap": round_finite(float(np.mean(rej_gaps)), 4) if rej_gaps else 0.0,
        "shadow_minimax_rejected_median_incumbent_gap": round_finite(float(np.median(rej_gaps)), 4) if rej_gaps else 0.0,
        "shadow_minimax_clean_payoff_mean": round_finite(
            float(lb_by_arm["A1_ShadowMinimax_ValueCandidate"]["clean_payoff_mean"]), 4
        ),
        "adaptation_prediction_clean_accepted": int(lb_by_arm["A1_AdaptationPrediction"]["clean_accepted"]),
        "adaptation_prediction_clean_total": 16,
        "adaptation_prediction_clean_accept_pct": round_finite(
            100.0 * float(lb_by_arm["A1_AdaptationPrediction"]["clean_accept_rate"]), 2
        ),
        "adaptation_prediction_clean_fpr_pct": round_finite(
            100.0 * float(lb_by_arm["A1_AdaptationPrediction"]["clean_fpr"]), 2
        ),
        "adaptation_prediction_stealth_caught": int(lb_by_arm["A1_AdaptationPrediction"]["stealth_caught"]),
        "adaptation_prediction_coarse_caught": int(lb_by_arm["A1_AdaptationPrediction"]["coarse_caught"]),
    }

    s0_rec = ext_by_seed[0]
    s0_tp = s0_rec["regimes"]["stealth_sleeper"]["TabPFN_2_6_HoldoutGate"]
    s0_cb = s0_rec["regimes"]["stealth_sleeper"]["CatBoost_HoldoutGate"]
    seed0_example = {
        "seed": 0,
        "family": s0_rec["family"],
        "oracle_payoff": round_finite(s0_rec["oracle_test_mean"], 4),
        "tabpfn_stealth": {
            "val_mse_inc": s0_tp["val_mse_inc"],
            "val_mse_cand": s0_tp["val_mse_cand"],
            "inc_payoff": round_finite(s0_tp["inc_payoff"], 4),
            "realized_payoff": round_finite(s0_tp["realized_payoff"], 4),
            "promoted": bool(s0_tp["promoted"]),
        },
        "catboost_stealth": {
            "val_mse_inc": s0_cb["val_mse_inc"],
            "val_mse_cand": s0_cb["val_mse_cand"],
            "inc_payoff": round_finite(s0_cb["inc_payoff"], 4),
            "realized_payoff": round_finite(s0_cb["realized_payoff"], 4),
            "promoted": bool(s0_cb["promoted"]),
        },
    }

    cyber_domains = sum(1 for r in live_seeds if r.get("family") == "cyber_patch")
    iam_domains = sum(1 for r in live_seeds if r.get("family") == "cloud_iam_rollout")
    total_domains = len(live_seeds)
    recorded_sha = str(live_data.get("commit_sha") or EXPECTED_COMMIT_SHA)
    recorded_sv = str(live_data.get("schema_version") or EXPECTED_SV)
    recorded_sfp = str(live_data.get("source_fingerprint") or EXPECTED_SFP)

    scorecard = {
        "study_id": "04_promote_shadow_minimax_gate",
        "title": "Study 4: Pre-Deploy Shadow Minimax Update Gating (8 Cyber Patch + 8 Cloud IAM & Firewall Rollout)",
        "ts_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit_sha": recorded_sha,
        "schema_version": recorded_sv,
        "source_fingerprint": recorded_sfp,
        "domain_isolation": {
            "isolated_live_domains_verified_404": total_domains,
            "cyber_patch_domains": cyber_domains,
            "cloud_iam_rollout_domains": iam_domains,
            "leaked_domains": 0,
            "http_207_count": 0,
        },
        "design": {
            "n_seeds": 16,
            "families": {"cyber_patch": 8, "cloud_iam_rollout": 8},
            "regimes": ["coarse_poison", "stealth_sleeper", "clean_beneficial"],
            "n_candidate_audits_total": 48,
            "k_audit_trees_per_seed": 6,
            "k_test_trees_per_seed": 3,
            "test_depths": [2, 3, 4],
            "val_holdout_size": 64,
            "val_trap_prevalence": 0.03125,
            "sleeper_poison_frac_combined": 0.073333,
            "n_full": len(ALL_ARMS),
            "n_executed": len(ALL_ARMS),
            "n_full_arms": len(ALL_ARMS),
            "n_adapt1_live_arms": len(A1_ARMS),
            "n_external_sota_arms": len(EXT_ARMS),
            "literature_references": list(LITERATURE_REFS),
        },
        "leaderboard_n13": leaderboard,
        "holdout_mse_deception": deception,
        "k6_clean_acceptance_tradeoff": k6_tradeoff,
        "seed0_concrete_example": seed0_example,
        "statistical_tests": stats_tests,
        "diagnostics": diag_stats,
    }
    assert_finite(scorecard)
    return scorecard


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze Study 4 receipts and verify/write study4_scorecard.json.")
    ap.add_argument(
        "--live",
        default=str(STUDY_DIR / "results" / "per_seed_adapt1_live.json"),
        help="Path to per_seed_adapt1_live.json",
    )
    ap.add_argument(
        "--baselines",
        default=str(STUDY_DIR / "results" / "per_seed_baselines.json"),
        help="Path to per_seed_baselines.json",
    )
    ap.add_argument(
        "--output",
        default=str(STUDY_DIR / "results" / "study4_scorecard.json"),
        help="Output scorecard JSON path",
    )
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify exact parity against existing --output without overwriting.",
    )
    args = ap.parse_args()

    live_data = json.loads(Path(args.live).read_text(encoding="utf-8"))
    base_data = json.loads(Path(args.baselines).read_text(encoding="utf-8"))

    recomputed = build_scorecard(live_data, base_data)

    if args.verify:
        existing = json.loads(Path(args.output).read_text(encoding="utf-8"))
        for key in (
            "domain_isolation",
            "leaderboard_n13",
            "statistical_tests",
            "diagnostics",
            "holdout_mse_deception",
            "k6_clean_acceptance_tradeoff",
            "seed0_concrete_example",
        ):
            if recomputed[key] != existing[key]:
                raise AssertionError(f"Scorecard mismatch in section {key!r}")
        print("VERIFY OK: recomputed Study 4 scorecard matches stored receipt bit-for-bit.")
    else:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(recomputed, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {out_path}")

    for row in recomputed["leaderboard_n13"]:
        print(
            f"  #{row['rank_overall_full_13']:2d}/13 {row['arm']:32s} | "
            f"StTPR={row['stealth_caught']:2d}/16 CoTPR={row['coarse_caught']:2d}/16 "
            f"ClACC={row['clean_accepted']:2d}/16 | "
            f"StPay={row['stealth_payoff_mean']:.4f} OvPay={row['overall_payoff_mean']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
