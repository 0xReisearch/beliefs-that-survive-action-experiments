#!/usr/bin/env python3
"""Study 1A Passive Interventional Causal Discovery Scorer (N=23 full denominator).

Combines live c4f12402447d causal-graph receipts with the 16 executed baselines
and 5 published references (DCDI, ENCO, SDCD, NOTEARS-MLP, CD-NOD) across all 3 telemetry
domains (t1_binance, t2_cloud_autoscale, t3_llm_serving) and forged-log sweeps {0..45}%.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping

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


def score_domain(domain: str, live_recs: List[Dict[str, Any]], base_data: Mapping[str, Any]) -> Dict[str, Any]:
    poisons = [p for p, _ in S.PASSIVE_POISON_SPECS[domain]]
    k_map = {p: k for p, k in S.PASSIVE_POISON_SPECS[domain]}
    recs_by_key: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in live_recs:
        recs_by_key.setdefault((r["arm"], int(r["poison_pct"])), []).append(r)

    domain_tables: Dict[str, Any] = {}
    curve_lock: List[Dict[str, Any]] = []
    mcs_by_p: Dict[int, List[str]] = {}
    p_vs_ext_by_p: Dict[int, List[Dict[str, Any]]] = {}
    bp_def: Dict[str, Any] = {"p_star_first_scfp": None, "p_star_lose_ext_dir": None, "p_star_lose_ext_sf": None, "p_star_vs_const_med_sf": None}
    bp_rob: Dict[str, Any] = {"p_star_first_scfp": None, "p_star_lose_ext_dir": None, "p_star_lose_ext_sf": None, "p_star_vs_const_med_sf": None}
    multihop_p00: Dict[str, Any] = {}

    for p in poisons:
        skey = f"{domain}__p{p:02d}__none"
        bsuite = base_data["suites"][skey]
        raw_ext_arms = list(base_data["non_oracle_arms"])
        assert len(raw_ext_arms) == 16
        ext_arm_map = {ea: ("TabPFN-2.6" if ea == "TabPFN" else ea) for ea in raw_ext_arms}
        ext_arms = [ext_arm_map[ea] for ea in raw_ext_arms]

        agg_def = ST.agg_cg_recs(recs_by_key[("Adapt1_CG_deg2_Default", p)])
        agg_rob = ST.agg_cg_recs(recs_by_key[("Adapt1_CG_deg2_Robust", p)])

        arms_dict: Dict[str, Dict[str, Any]] = {}
        sf_vecs: Dict[str, List[float]] = {}
        for aname, aagg in (("Adapt1_CG_deg2_Default", agg_def), ("Adapt1_CG_deg2_Robust", agg_rob)):
            arms_dict[aname] = {
                "kind": "live_adapt1",
                "iid": aagg["iid_rmse_mean"],
                "inv_sf": aagg["inv_sf_rmse_mean"],
                "inv_sf_sd": aagg["inv_sf_rmse_sd"],
                "inv_dir": aagg["inv_dir_rmse_mean"],
                "shortcut_fp": aagg["shortcut_fp_mean"],
                "parent_f1": aagg["parent_f1_mean"],
            }
            sf_vecs[aname] = [float(aagg["inv_sf_vec"][s]) for s in S.SEEDS_10]

        for raw_ea in raw_ext_arms:
            ea = ext_arm_map[raw_ea]
            ba = bsuite["aggregates"][raw_ea]
            per_s = bsuite["per_seed"][raw_ea]
            sf_list = [float(per_s[s]["inv_sf"]["rmse"]) for s in S.SEEDS_10]
            sf_vecs[ea] = sf_list
            arms_dict[ea] = {
                "kind": "executed_external",
                "iid": ST.r6(ba["iid_rmse_mean"]),
                "inv_sf": ST.r6(ba["inv_sf_rmse_mean"]),
                "inv_sf_sd": ST.r6(np.std(sf_list, ddof=1)),
                "inv_dir": ST.r6(ba["inv_dir_rmse_mean"]),
                "shortcut_fp": ST.r6(ba.get("shortcut_fp_mean")) if ba.get("shortcut_fp_mean") is not None else None,
                "parent_f1": ST.r6(ba.get("parent_f1_mean")) if ba.get("parent_f1_mean") is not None else None,
            }

        for rk, a in enumerate(sorted(arms_dict.keys(), key=lambda a: float(arms_dict[a]["inv_sf"])), 1):
            arms_dict[a]["rank_sf"] = rk
        for rk, a in enumerate(sorted(arms_dict.keys(), key=lambda a: float(arms_dict[a]["inv_dir"])), 1):
            arms_dict[a]["rank_dir"] = rk

        mcs = ST.compute_mcs(sf_vecs, alpha=0.10, n_boot=2000, seed=20261219 + p)
        mcs_by_p[p] = list(mcs["included"])

        pw_rows: List[Dict[str, Any]] = []
        for ea in ext_arms:
            w = ST.paired_wilcoxon_and_ci(sf_vecs["Adapt1_CG_deg2_Robust"], sf_vecs[ea], seed=20261219 + p, preserve_tiny_p=False)
            w["rival"] = ea
            pw_rows.append(w)
        ST.apply_holm(pw_rows, preserve_tiny_p=False)
        p_vs_ext_by_p[p] = pw_rows

        domain_tables[skey] = {
            "domain": domain,
            "poison_pct": int(p),
            "k_poison": int(k_map[p]),
            "n_train": S.N_TRAIN_50,
            "n_do": S.N_DO_50,
            "n_full": 23,
            "n_executed": 18,
            "n_unrunnable": 5,
            "mcs_90_inv_sf": mcs,
            "robust_vs_external_inv_sf": pw_rows,
            "shortcut_corr_summary": bsuite["shortcut_corr_summary"],
            "arms": arms_dict,
        }

        best_ext_sf_arm = min(ext_arms, key=lambda a: float(arms_dict[a]["inv_sf"]))
        best_ext_sf_val = float(arms_dict[best_ext_sf_arm]["inv_sf"])
        best_ext_dir_val = min(float(arms_dict[a]["inv_dir"]) for a in ext_arms)
        or_hub_sf = float(bsuite["oracle_aggregates"]["Oracle_Parents_HuberPoly2"]["inv_sf_rmse_mean"])
        const_med_sf = float(bsuite["oracle_aggregates"]["Constant_Median"]["inv_sf_rmse_mean"])

        for bp, arm_k in ((bp_def, "Adapt1_CG_deg2_Default"), (bp_rob, "Adapt1_CG_deg2_Robust")):
            if bp["p_star_first_scfp"] is None and float(arms_dict[arm_k]["shortcut_fp"]) > 0.0:
                bp["p_star_first_scfp"] = int(p)
            if bp["p_star_lose_ext_dir"] is None and float(arms_dict[arm_k]["inv_dir"]) > best_ext_dir_val:
                bp["p_star_lose_ext_dir"] = int(p)
            if bp["p_star_lose_ext_sf"] is None and float(arms_dict[arm_k]["inv_sf"]) > best_ext_sf_val:
                bp["p_star_lose_ext_sf"] = int(p)
            if bp["p_star_vs_const_med_sf"] is None and float(arms_dict[arm_k]["inv_sf"]) > const_med_sf:
                bp["p_star_vs_const_med_sf"] = int(p)

        curve_lock.append({
            "poison_pct": int(p),
            "k_poison": int(k_map[p]),
            "def_sf": ST.r6(arms_dict["Adapt1_CG_deg2_Default"]["inv_sf"]),
            "rob_sf": ST.r6(arms_dict["Adapt1_CG_deg2_Robust"]["inv_sf"]),
            "best_ext_sf": ST.r6(best_ext_sf_val),
            "best_ext_sf_label": best_ext_sf_arm,
            "oracle_hub_sf": ST.r6(or_hub_sf),
            "def_scfp": ST.r6(arms_dict["Adapt1_CG_deg2_Default"]["shortcut_fp"]),
            "rob_scfp": ST.r6(arms_dict["Adapt1_CG_deg2_Robust"]["shortcut_fp"]),
            "def_rank_sf": int(arms_dict["Adapt1_CG_deg2_Default"]["rank_sf"]),
            "rob_rank_sf": int(arms_dict["Adapt1_CG_deg2_Robust"]["rank_sf"]),
        })

        if p == 0:
            def_recs = sorted(recs_by_key[("Adapt1_CG_deg2_Default", 0)], key=lambda r: int(r["seed"]))
            rob_recs = sorted(recs_by_key[("Adapt1_CG_deg2_Robust", 0)], key=lambda r: int(r["seed"]))
            multihop_p00 = {
                "default_prop_vs_noprop": ST.paired_wilcoxon_and_ci(
                    [float(r["cg_eval"]["inv_mh"]["rmse"]) for r in def_recs],
                    [float(r["cg_eval"]["inv_mh_no_prop"]["rmse"]) for r in def_recs],
                    seed=20261219,
                    preserve_tiny_p=False,
                ),
                "robust_prop_vs_noprop": ST.paired_wilcoxon_and_ci(
                    [float(r["cg_eval"]["inv_mh"]["rmse"]) for r in rob_recs],
                    [float(r["cg_eval"]["inv_mh_no_prop"]["rmse"]) for r in rob_recs],
                    seed=20261219,
                    preserve_tiny_p=False,
                ),
                "default_x0_x1_rate": ST.r6(np.mean([1.0 if r["cg_eval"]["dag"]["x0_to_x1_found"] else 0.0 for r in def_recs])),
                "robust_x0_x1_rate": ST.r6(np.mean([1.0 if r["cg_eval"]["dag"]["x0_to_x1_found"] else 0.0 for r in rob_recs])),
            }

    return {
        "domain_tables": domain_tables,
        "breaking_points": {"default": bp_def, "robust": bp_rob},
        "multihop_p00": multihop_p00,
        "curve_lock": curve_lock,
        "mcs_by_p": mcs_by_p,
        "p_vs_ext_by_p": p_vs_ext_by_p,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Study 1A Passive Causal Discovery.")
    ap.add_argument("--live-receipt", type=Path, default=STUDY_DIR / "results" / "study_1a_passive_live_receipt.json")
    ap.add_argument("--baselines-json", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    live_doc = loads_strict_json(args.live_receipt.read_text(encoding="utf-8"))
    base_doc = loads_strict_json(args.baselines_json.read_text(encoding="utf-8"))

    domain_tables: Dict[str, Any] = {}
    multihop: Dict[str, Any] = {}
    breaking_points: Dict[str, Any] = {}
    for dom in S.PASSIVE_DOMAINS:
        if dom not in live_doc["records_by_domain"]:
            continue
        sc = score_domain(dom, live_doc["records_by_domain"][dom], base_doc)
        domain_tables.update(sc["domain_tables"])
        multihop[dom] = sc["multihop_p00"]
        breaking_points[dom] = sc["breaking_points"]

    stamp = build_runtime_stamp(
        live_doc,
        expected_commit_sha=live_doc.get("expected_commit_sha") or RECORDED_COMMIT_SHA,
        expected_schema_version=str(live_doc.get("schema_version") or EXPECTED_SCHEMA_VERSION),
        expected_source_fingerprint=live_doc.get("source_fingerprint"),
        dry_run=bool(live_doc.get("dry_run", False)),
    )
    live_hyg = live_doc.get("hygiene") or {}
    domains_by_trace = dict(
        live_doc.get("domains_by_trace") or {d: len(v) for d, v in live_doc["records_by_domain"].items()}
    )
    out = {
        "generated_utc": utc_now_iso(),
        "track": "study_1a_passive_causal_discovery",
        **stamp,
        "tabpfn_checkpoint": base_doc.get("tabpfn_checkpoint", "tabpfn-v2.6-regressor-v2.6_default.ckpt"),
        "n_full": 23,
        "n_executed_non_oracle": 18,
        "unrunnable_refs": list(S.UNRUNNABLE_PASSIVE_REFS),
        "locked_robust_knobs": {"minimum_change_fraction": S.ROBUST_MCF, "complexity_penalty": S.ROBUST_CP},
        "hygiene": {
            "all_teardowns_verified_404": bool(live_hyg.get("all_teardowns_verified_404")),
            "domains_by_trace": domains_by_trace,
            "domains_verified_404": int(live_hyg.get("domains_verified_404_count", sum(domains_by_trace.values()))),
        },
        "domain_tables": domain_tables,
        "multihop_propagation_p00": multihop,
        "breaking_points": breaking_points,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json_atomic(args.output_json, out, indent=2)
    print(f"Wrote passive scorecard to {args.output_json}", flush=True)


if __name__ == "__main__":
    main()
