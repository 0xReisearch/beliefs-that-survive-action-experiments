#!/usr/bin/env python3
"""Study 1B Active-Decision SLA Actuation Scorer (N=20 full denominator).

Combines live c4f12402447d active SLA receipts with the 13 executed baselines/Oracle
and 4 published references (CausalBO, CBO, DCDI-Act, ENCO-Act) across all 9 domain x poison slices.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.adapt1_harness import loads_strict_json, utc_now_iso, write_strict_json_atomic  # noqa: E402
from common.env import EXPECTED_SCHEMA_VERSION, build_runtime_stamp  # noqa: E402
import scm_domains as S  # noqa: E402
import stats_utils as ST  # noqa: E402

RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"


def build_active_scorecard(live_b: Mapping[str, Any], base_b: Mapping[str, Any]) -> Dict[str, Any]:
    unrun = list(S.UNRUNNABLE_ACTIVE_REFS)
    ext_arms = list(base_b["external_arms"])
    live_arms = ["Adapt1_CG_deg2_Robust", "Adapt1_CG_deg2_Default", "Adapt1_Value_MLPv2"]
    all_exec = ["Oracle"] + live_arms + ext_arms
    n_full = len(all_exec) + len(unrun)
    assert n_full == 20

    live_idx: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    for r in live_b["cg_records"]:
        live_idx[(r["arm"], r["domain"], int(r["poison_pct"]), int(r["seed"]))] = r
    for r in live_b["mlp_records"]:
        live_idx[("Adapt1_Value_MLPv2", r["domain"], int(r["poison_pct"]), int(r["seed"]))] = r

    slices_out: Dict[str, Any] = {}
    rob_scfp_all_zero = True
    non_oracle_slice_wins_by_arm: Dict[str, int] = {a: 0 for a in (live_arms + ext_arms)}
    top1_non_oracle_arm_by_slice: Dict[str, str] = {}

    for dom in S.ACTIVE_DOMAINS:
        for p in S.ACTIVE_POISONS:
            skey = f"{dom}__p{p:02d}"
            bsl = base_b["slices"][skey]

            seed_maps: Dict[str, Dict[int, Dict[str, Any]]] = {"Oracle": {s: bsl["oracle"][s] for s in S.SEEDS_10}}
            for a in ext_arms:
                seed_maps[a] = {s: bsl["arms"][a][s] for s in S.SEEDS_10}
            for a, s_list in (("Adapt1_CG_deg2_Robust", S.SEEDS_10), ("Adapt1_CG_deg2_Default", S.SEEDS_6)):
                sm: Dict[int, Dict[str, Any]] = {}
                for s in s_list:
                    ev = live_idx[(a, dom, p, s)]["cg_eval"]
                    if ev.get("used_server_eq") and ev.get("decision"):
                        dcopy = dict(ev["decision"])
                        dcopy["dag"] = ev["dag"]
                        sm[s] = dcopy
                seed_maps[a] = sm
            seed_maps["Adapt1_Value_MLPv2"] = {
                s: live_idx[("Adapt1_Value_MLPv2", dom, p, s)]["decision"]
                for s in S.SEEDS_4
                if live_idx[("Adapt1_Value_MLPv2", dom, p, s)].get("training_ok")
                and live_idx[("Adapt1_Value_MLPv2", dom, p, s)].get("decision")
            }

            exp_n = {
                "Oracle": 10,
                "Adapt1_CG_deg2_Robust": 10,
                "Adapt1_CG_deg2_Default": 6,
                "Adapt1_Value_MLPv2": 4,
                **{a: 10 for a in ext_arms},
            }

            def _summ(sm: Mapping[int, Mapping[str, Any]], expected_n: int) -> Dict[str, Any]:
                ss = sorted(sm.keys())
                if not ss:
                    return {"n_valid": 0, "n_expected": expected_n}
                acc = [100.0 * float(sm[s]["top1_causal_acc"]) for s in ss]
                trp = [100.0 * float(sm[s]["shortcut_trap_rate"]) for s in ss]
                reg = [float(sm[s]["simple_regret_usd"]) for s in ss]
                cl = [float(sm[s]["cum_incident_loss_usd"]) for s in ss]
                cu = [float(sm[s]["cum_utility_usd"]) for s in ss]
                out_d: Dict[str, Any] = {
                    "n_valid": len(ss),
                    "n_expected": expected_n,
                    "valid_seeds": ss,
                    "top1_causal_acc_pct": ST.r2(np.mean(acc)),
                    "shortcut_trap_rate_pct": ST.r2(np.mean(trp)),
                    "simple_regret_usd": ST.r2(np.mean(reg)),
                    "simple_regret_sd_usd": ST.r2(np.std(reg, ddof=1) if len(reg) > 1 else 0.0),
                    "cum_incident_loss_usd": ST.r2(np.mean(cl)),
                    "cum_utility_usd": ST.r2(np.mean(cu)),
                }
                if "dag" in sm[ss[0]]:
                    out_d["par_f1"] = ST.r6(np.mean([float(sm[s]["dag"]["parent_f1"]) for s in ss]))
                    out_d["scfp"] = ST.r6(np.mean([float(sm[s]["dag"]["shortcut_fp_count"]) for s in ss]))
                else:
                    out_d["par_f1"] = None
                    out_d["scfp"] = None
                return out_d

            arm_summary = {a: _summ(seed_maps[a], exp_n[a]) for a in all_exec}
            rank_all = sorted(
                [a for a in all_exec if arm_summary[a]["n_valid"] > 0],
                key=lambda a: (float(arm_summary[a]["simple_regret_usd"]), float(arm_summary[a]["shortcut_trap_rate_pct"])),
            )
            for rk, a in enumerate(rank_all, start=1):
                arm_summary[a]["rank_regret_of_20"] = rk

            if float(arm_summary["Adapt1_CG_deg2_Robust"]["scfp"] or 0.0) > 0.0:
                rob_scfp_all_zero = False
            non_oracle_rank = [a for a in rank_all if a != "Oracle"]
            if non_oracle_rank:
                top_arm = non_oracle_rank[0]
                non_oracle_slice_wins_by_arm[top_arm] = non_oracle_slice_wins_by_arm.get(top_arm, 0) + 1
                top1_non_oracle_arm_by_slice[skey] = top_arm

            n10_no = [a for a in (["Adapt1_CG_deg2_Robust"] + ext_arms) if len(seed_maps[a]) == 10]
            mcs_reg_10 = ST.compute_mcs(
                {a: [float(seed_maps[a][s]["simple_regret_usd"]) for s in S.SEEDS_10] for a in n10_no},
                alpha=0.10,
                seed=402619 + p,
            )

            rob_map = seed_maps["Adapt1_CG_deg2_Robust"]
            pw_ext: List[Dict[str, Any]] = []
            for a in ext_arms:
                common = sorted(set(rob_map.keys()) & set(seed_maps[a].keys()))
                wr = ST.paired_wilcoxon_and_ci(
                    [rob_map[s]["simple_regret_usd"] for s in common],
                    [seed_maps[a][s]["simple_regret_usd"] for s in common],
                    seed=402619 + p,
                )
                wr["rival"] = a
                pw_ext.append(wr)
            ST.apply_holm(pw_ext)

            pw_adapt1_variants: Dict[str, Any] = {}
            for a in ("Adapt1_CG_deg2_Default", "Adapt1_Value_MLPv2"):
                common = sorted(set(rob_map.keys()) & set(seed_maps[a].keys()))
                if len(common) >= 2:
                    pw_adapt1_variants[a] = {
                        "common_seeds": common,
                        "simple_regret_usd": ST.paired_wilcoxon_and_ci(
                            [rob_map[s]["simple_regret_usd"] for s in common],
                            [seed_maps[a][s]["simple_regret_usd"] for s in common],
                            seed=402619 + p,
                        ),
                        "shortcut_trap_rate": ST.paired_wilcoxon_and_ci(
                            [rob_map[s]["shortcut_trap_rate"] for s in common],
                            [seed_maps[a][s]["shortcut_trap_rate"] for s in common],
                            seed=402619 + p,
                        ),
                    }

            slices_out[skey] = {
                "domain": dom,
                "poison_pct": int(p),
                "n_full": n_full,
                "n_executed": len(all_exec),
                "n_unrunnable": len(unrun),
                "unrunnable_refs": unrun,
                "arm_summary": arm_summary,
                "rank_order_regret": rank_all,
                "mcs_90_non_oracle_regret_n10": mcs_reg_10,
                "robust_vs_external_regret": pw_ext,
                "robust_vs_adapt1_variants_paired": pw_adapt1_variants,
            }

    pooled_lock: Dict[str, Any] = {}
    for p in S.ACTIVE_POISONS:
        pkey = f"p{p:02d}"
        ra_d, rb_d, ta_d, tb_d = [], [], [], []
        for dom in S.ACTIVE_DOMAINS:
            for s in S.SEEDS_6:
                rr = live_idx[("Adapt1_CG_deg2_Robust", dom, p, s)]["cg_eval"]
                rd = live_idx[("Adapt1_CG_deg2_Default", dom, p, s)]["cg_eval"]
                if rr.get("used_server_eq") and rd.get("used_server_eq"):
                    ra_d.append(float(rr["decision"]["simple_regret_usd"]))
                    rb_d.append(float(rd["decision"]["simple_regret_usd"]))
                    ta_d.append(100.0 * float(rr["decision"]["shortcut_trap_rate"]))
                    tb_d.append(100.0 * float(rd["decision"]["shortcut_trap_rate"]))
        w_def = ST.paired_wilcoxon_and_ci(ra_d, rb_d, seed=502619 + p)

        rob_all_30 = [
            float(live_idx[("Adapt1_CG_deg2_Robust", dom, p, s)]["cg_eval"]["decision"]["simple_regret_usd"])
            for dom in S.ACTIVE_DOMAINS for s in S.SEEDS_10
        ]

        vs_ext_rows: List[Dict[str, Any]] = []
        for a in ext_arms:
            ra, rb = [], []
            for dom in S.ACTIVE_DOMAINS:
                bsl = base_b["slices"][f"{dom}__p{p:02d}"]
                for s in S.SEEDS_10:
                    ra.append(float(live_idx[("Adapt1_CG_deg2_Robust", dom, p, s)]["cg_eval"]["decision"]["simple_regret_usd"]))
                    rb.append(float(bsl["arms"][a][s]["simple_regret_usd"]))
            w = ST.paired_wilcoxon_and_ci(ra, rb, seed=502619 + p)
            vs_ext_rows.append({
                "rival": a,
                "rival_mean_regret_usd": ST.r2(w["mean_b"]),
                "delta_a_minus_b_usd": ST.r2(w["mean_delta_a_minus_b"]),
                "ci95_usd": [ST.r2(w["ci95"][0]), ST.r2(w["ci95"][1])],
                "p_wilcoxon": w["p_wilcoxon"],
                "wins_a": int(w["wins_a"]),
                "ties": int(w["ties"]),
                "losses_a": int(w["losses_a"]),
            })
        ST.apply_holm(vs_ext_rows)

        pooled_lock[pkey] = {
            "n_domain_seeds": 30,
            "robust_mean_regret_usd": ST.r2(np.mean(rob_all_30)),
            "adapt1_variants_vs_default": {
                "n": len(ra_d),
                "robust_mean_usd": ST.r2(w_def["mean_a"]),
                "default_mean_usd": ST.r2(w_def["mean_b"]),
                "p_wilcoxon": w_def["p_wilcoxon"],
                "wins_robust": int(w_def["wins_a"]),
                "losses_robust": int(w_def["losses_a"]),
                "robust_trap_pct": ST.r2(np.mean(ta_d)),
                "default_trap_pct": ST.r2(np.mean(tb_d)),
            },
            "vs_external": vs_ext_rows,
        }

    stamp = build_runtime_stamp(
        live_b,
        expected_commit_sha=live_b.get("expected_commit_sha") or RECORDED_COMMIT_SHA,
        expected_schema_version=str(live_b.get("schema_version") or EXPECTED_SCHEMA_VERSION),
        expected_source_fingerprint=live_b.get("source_fingerprint"),
        dry_run=bool(live_b.get("dry_run", False)),
    )
    return {
        "generated_utc": utc_now_iso(),
        "track": "study_1b_active_sla_actuation",
        "part": "part_b_active_intervention_regret",
        **stamp,
        "locked_robust_knobs": {"minimum_change_fraction": S.ROBUST_MCF, "complexity_penalty": S.ROBUST_CP},
        "default_knobs": {"minimum_change_fraction": S.DEFAULT_MCF, "complexity_penalty": S.DEFAULT_CP},
        "t_incidents_per_seed": S.PART_B_T_INCIDENTS,
        "k_candidate_arms": S.PART_B_K_ARMS,
        "usd_per_y_unit": S.PART_B_USD_PER_Y,
        "trap_penalty_usd": S.PART_B_TRAP_PENALTY_USD,
        "n_full": 20,
        "n_executed": 16,
        "tabpfn_checkpoint": base_b.get("tabpfn_checkpoint"),
        "unrunnable_refs": unrun,
        "robust_scfp_90_of_90_zero": rob_scfp_all_zero,
        "non_oracle_slice_wins_by_arm": non_oracle_slice_wins_by_arm,
        "top1_non_oracle_arm_by_slice": top1_non_oracle_arm_by_slice,
        "slices": slices_out,
        "pooled_by_poison": pooled_lock,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Study 1B Active SLA Actuation.")
    ap.add_argument("--live-receipt", type=Path, default=STUDY_DIR / "results" / "study_1b_active_sla_live_receipt.json")
    ap.add_argument("--baselines-json", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    live_b = loads_strict_json(args.live_receipt.read_text(encoding="utf-8"))
    base_b = loads_strict_json(args.baselines_json.read_text(encoding="utf-8"))
    out = build_active_scorecard(live_b, base_b)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json_atomic(args.output_json, out, indent=2)
    print(f"Wrote active SLA scorecard to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
