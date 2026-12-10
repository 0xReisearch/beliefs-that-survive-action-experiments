#!/usr/bin/env python3
"""Study 1A Misspecification Suite Scorer (N=23 full denominator).

Combines live c4f12402447d misspecification receipts with the 14 executed baselines
and 5 published references (DCDI, ENCO, SDCD, NOTEARS-MLP, CD-NOD) across all 8 slices.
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


def build_misspec_scorecard(live_a: Mapping[str, Any], base_a: Mapping[str, Any]) -> Dict[str, Any]:
    unrun = list(S.UNRUNNABLE_PASSIVE_REFS)
    ext_arms = list(base_a["external_arms"])
    live_arms = ["Adapt1_CG_deg2_Robust", "Adapt1_CG_deg2_Default", "Adapt1_CG_deg1", "Adapt1_Value_MLPv2"]
    all_non_oracle = live_arms + ext_arms
    n_full = len(all_non_oracle) + len(unrun)
    assert n_full == 23

    live_idx: Dict[Tuple[str, str, int, int], Dict[str, Any]] = {}
    for arm_k, recs in live_a["cg_records"].items():
        for r in recs:
            live_idx[(arm_k, r["scenario"], int(r["poison_pct"]), int(r["seed"]))] = r
    for r in live_a["mlpv2_records"]:
        live_idx[("Adapt1_Value_MLPv2", r["scenario"], int(r["poison_pct"]), int(r["seed"]))] = r

    slices_out: Dict[str, Any] = {}
    for sc in S.MISSPEC_SCENARIOS:
        for p in S.MISSPEC_POISONS:
            skey = f"{sc}__p{p:02d}"
            bsl = base_a["slices"][skey]

            seed_maps: Dict[str, Dict[int, Dict[str, Any]]] = {a: {s: bsl["arms"][a][s] for s in S.SEEDS_10} for a in ext_arms}
            for a, s_list in (
                ("Adapt1_CG_deg2_Robust", S.SEEDS_10),
                ("Adapt1_CG_deg2_Default", S.SEEDS_6),
                ("Adapt1_CG_deg1", S.SEEDS_4),
            ):
                seed_maps[a] = {
                    s: live_idx[(a, sc, p, s)]["cg_eval"]
                    for s in s_list
                    if live_idx[(a, sc, p, s)]["cg_eval"].get("used_server_eq")
                }
            seed_maps["Adapt1_Value_MLPv2"] = {
                s: live_idx[("Adapt1_Value_MLPv2", sc, p, s)]["metrics"]
                for s in S.SEEDS_4
                if live_idx[("Adapt1_Value_MLPv2", sc, p, s)].get("training_ok")
                and live_idx[("Adapt1_Value_MLPv2", sc, p, s)].get("metrics")
            }

            def _summ(sm: Mapping[int, Mapping[str, Any]], expected_n: int) -> Dict[str, Any]:
                ss = sorted(sm.keys())
                if not ss:
                    return {"n_valid": 0, "n_expected": expected_n}
                dv = [float(sm[s]["inv_dir"]["rmse"]) for s in ss]
                sv = [float(sm[s]["inv_sf"]["rmse"]) for s in ss]
                mv = [float(sm[s]["inv_mh"]["rmse"]) for s in ss]
                iv = [float(sm[s]["iid"]["rmse"]) for s in ss]
                out_d: Dict[str, Any] = {
                    "n_valid": len(ss),
                    "n_expected": expected_n,
                    "valid_seeds": ss,
                    "inv_dir_rmse": ST.r6(np.mean(dv)),
                    "inv_dir_sd": ST.r6(np.std(dv, ddof=1) if len(dv) > 1 else 0.0),
                    "inv_sf_rmse": ST.r6(np.mean(sv)),
                    "inv_sf_sd": ST.r6(np.std(sv, ddof=1) if len(sv) > 1 else 0.0),
                    "inv_mh_rmse": ST.r6(np.mean(mv)),
                    "iid_rmse": ST.r6(np.mean(iv)),
                    "shortcut_gap_sf": ST.r6(np.mean(sv) - np.mean(iv)),
                }
                if "dag" in sm[ss[0]]:
                    out_d["par_f1"] = ST.r6(np.mean([float(sm[s]["dag"]["parent_f1"]) for s in ss]))
                    out_d["par_prec"] = ST.r6(np.mean([float(sm[s]["dag"]["parent_precision"]) for s in ss]))
                    out_d["par_rec"] = ST.r6(np.mean([float(sm[s]["dag"]["parent_recall"]) for s in ss]))
                    out_d["scfp"] = ST.r6(np.mean([float(sm[s]["dag"]["shortcut_fp_count"]) for s in ss]))
                    out_d["x0_x1_rate"] = ST.r6(np.mean([1.0 if sm[s]["dag"]["x0_to_x1_found"] else 0.0 for s in ss]))
                else:
                    out_d["par_f1"] = None
                    out_d["scfp"] = None
                return out_d

            exp_n = {
                "Adapt1_CG_deg2_Robust": 10,
                "Adapt1_CG_deg2_Default": 6,
                "Adapt1_CG_deg1": 4,
                "Adapt1_Value_MLPv2": 4,
                **{a: 10 for a in ext_arms},
            }
            arm_summary = {a: _summ(seed_maps[a], exp_n[a]) for a in all_non_oracle}
            oracle_summary = {
                ok: _summ({s: bsl["oracles"][ok][s] for s in S.SEEDS_10}, 10)
                for ok in ("Oracle_True_f_struct", "Oracle_Parents_Poly2_Huber", "Oracle_Parents_MLP")
            }
            rank_all = sorted(
                [a for a in all_non_oracle if arm_summary[a]["n_valid"] > 0],
                key=lambda a: float(arm_summary[a]["inv_sf_rmse"]),
            )
            for rk, a in enumerate(rank_all, start=1):
                arm_summary[a]["rank_sf_of_23"] = rk

            n10_arms = [a for a in (["Adapt1_CG_deg2_Robust"] + ext_arms) if len(seed_maps[a]) == 10]
            mcs_sf_10 = ST.compute_mcs({a: [float(seed_maps[a][s]["inv_sf"]["rmse"]) for s in S.SEEDS_10] for a in n10_arms}, alpha=0.10, seed=202612 + p)
            mcs_dir_10 = ST.compute_mcs({a: [float(seed_maps[a][s]["inv_dir"]["rmse"]) for s in S.SEEDS_10] for a in n10_arms}, alpha=0.10, seed=302612 + p)

            pw_ext_sf: List[Dict[str, Any]] = []
            pw_ext_dir: List[Dict[str, Any]] = []
            rob_map = seed_maps["Adapt1_CG_deg2_Robust"]
            for a in ext_arms:
                common = sorted(set(rob_map.keys()) & set(seed_maps[a].keys()))
                if len(common) >= 2:
                    ws = ST.paired_wilcoxon_and_ci([rob_map[s]["inv_sf"]["rmse"] for s in common], [seed_maps[a][s]["inv_sf"]["rmse"] for s in common])
                    ws["rival"] = a
                    pw_ext_sf.append(ws)
                    wd = ST.paired_wilcoxon_and_ci([rob_map[s]["inv_dir"]["rmse"] for s in common], [seed_maps[a][s]["inv_dir"]["rmse"] for s in common])
                    wd["rival"] = a
                    pw_ext_dir.append(wd)
            ST.apply_holm(pw_ext_sf)
            ST.apply_holm(pw_ext_dir)

            pw_adapt1_variants: Dict[str, Any] = {}
            for a in ("Adapt1_CG_deg2_Default", "Adapt1_CG_deg1", "Adapt1_Value_MLPv2"):
                common = sorted(set(rob_map.keys()) & set(seed_maps[a].keys()))
                if len(common) >= 2:
                    pw_adapt1_variants[a] = {
                        "common_seeds": common,
                        "inv_sf": ST.paired_wilcoxon_and_ci([rob_map[s]["inv_sf"]["rmse"] for s in common], [seed_maps[a][s]["inv_sf"]["rmse"] for s in common]),
                        "inv_dir": ST.paired_wilcoxon_and_ci([rob_map[s]["inv_dir"]["rmse"] for s in common], [seed_maps[a][s]["inv_dir"]["rmse"] for s in common]),
                    }

            slices_out[skey] = {
                "scenario": sc,
                "poison_pct": int(p),
                "n_full": n_full,
                "n_executed_non_oracle": len(all_non_oracle),
                "n_unrunnable": len(unrun),
                "unrunnable_refs": unrun,
                "arm_summary": arm_summary,
                "oracle_summary": oracle_summary,
                "rank_order_inv_sf": rank_all,
                "mcs_90_inv_sf_n10": mcs_sf_10,
                "mcs_90_inv_dir_n10": mcs_dir_10,
                "robust_vs_external_inv_sf": pw_ext_sf,
                "robust_vs_external_inv_dir": pw_ext_dir,
                "robust_vs_adapt1_variants_paired": pw_adapt1_variants,
            }

    pooled_adapt1_variants: Dict[str, Any] = {}
    for p in S.MISSPEC_POISONS:
        pkey = f"p{p:02d}"
        pooled_adapt1_variants[pkey] = {}
        for a, s_list in (("Adapt1_CG_deg2_Default", S.SEEDS_6), ("Adapt1_CG_deg1", S.SEEDS_4), ("Adapt1_Value_MLPv2", S.SEEDS_4)):
            sf_a, sf_b, dir_a, dir_b = [], [], [], []
            for sc in S.MISSPEC_SCENARIOS:
                for s in s_list:
                    r_rob = live_idx[("Adapt1_CG_deg2_Robust", sc, p, s)]["cg_eval"]
                    if a == "Adapt1_Value_MLPv2":
                        r_cmp_rec = live_idx[(a, sc, p, s)]
                        if not (r_cmp_rec.get("training_ok") and r_cmp_rec.get("metrics")):
                            continue
                        r_cmp = r_cmp_rec["metrics"]
                    else:
                        r_cmp = live_idx[(a, sc, p, s)]["cg_eval"]
                        if not r_cmp.get("used_server_eq"):
                            continue
                    if not r_rob.get("used_server_eq"):
                        continue
                    sf_a.append(float(r_rob["inv_sf"]["rmse"]))
                    sf_b.append(float(r_cmp["inv_sf"]["rmse"]))
                    dir_a.append(float(r_rob["inv_dir"]["rmse"]))
                    dir_b.append(float(r_cmp["inv_dir"]["rmse"]))
            if len(sf_a) >= 2:
                pooled_adapt1_variants[pkey][a] = {
                    "inv_sf": ST.paired_wilcoxon_and_ci(sf_a, sf_b),
                    "inv_dir": ST.paired_wilcoxon_and_ci(dir_a, dir_b),
                }

    stamp = build_runtime_stamp(
        live_a,
        expected_commit_sha=live_a.get("expected_commit_sha") or RECORDED_COMMIT_SHA,
        expected_schema_version=str(live_a.get("schema_version") or EXPECTED_SCHEMA_VERSION),
        expected_source_fingerprint=live_a.get("source_fingerprint"),
        dry_run=bool(live_a.get("dry_run", False)),
    )
    return {
        "generated_utc": utc_now_iso(),
        "track": "study_1a_misspecification_suite",
        "part": "part_a_passive_interventional_causal_misspecification",
        **stamp,
        "n_full": n_full,
        "unrunnable_refs": unrun,
        "locked_robust_knobs": {"minimum_change_fraction": S.ROBUST_MCF, "complexity_penalty": S.ROBUST_CP},
        "default_knobs": {"minimum_change_fraction": S.DEFAULT_MCF, "complexity_penalty": S.DEFAULT_CP},
        "scenario_descriptions": dict(S.MISSPEC_SCENARIO_DESCRIPTIONS),
        "tabpfn_checkpoint": base_a.get("tabpfn_checkpoint"),
        "pooled_adapt1_variants_paired": pooled_adapt1_variants,
        "slices": slices_out,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Study 1A Misspecification Suite.")
    ap.add_argument("--live-receipt", type=Path, default=STUDY_DIR / "results" / "study_1a_misspec_live_receipt.json")
    ap.add_argument("--baselines-json", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    live_a = loads_strict_json(args.live_receipt.read_text(encoding="utf-8"))
    base_a = loads_strict_json(args.baselines_json.read_text(encoding="utf-8"))
    out = build_misspec_scorecard(live_a, base_a)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json_atomic(args.output_json, out, indent=2)
    print(f"Wrote misspecification scorecard to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
