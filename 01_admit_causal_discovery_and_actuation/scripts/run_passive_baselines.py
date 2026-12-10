#!/usr/bin/env python3
"""Study 1A Passive Interventional Causal Discovery Baselines (16 External + 4 Diagnostic Ceilings).

Executes all 16 external baselines and 4 diagnostic ceilings across:
  - t1_binance, t2_cloud_autoscale, t3_llm_serving
  - Forged log levels {0, 15, 25, 35, 45}% x n=10 paired seeds (150 cells total).

Runs on CPU with single-threaded worker processes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple
import warnings

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

warnings.filterwarnings("ignore")

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import torch

torch.set_num_threads(1)

from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.adapt1_harness import utc_now_iso, write_strict_json_atomic  # noqa: E402
from common.env import get_cache_dir  # noqa: E402
import causal_baselines_lib as BL  # noqa: E402
import scm_domains as S  # noqa: E402

NON_ORACLE_ARMS: Tuple[str, ...] = BL.PASSIVE_EXTERNAL_ARMS
ORACLE_ARMS: Tuple[str, ...] = (
    "Oracle_Parents_HuberPoly2",
    "Oracle_Parents_OLSPoly2",
    "Constant_Mean",
    "Constant_Median",
)

_W_TABPFN: Any = None
_W_TP_NAME: str = ""
_W_CB_DIR: str = ""


def _worker_init(cb_root: str) -> None:
    global _W_TABPFN, _W_TP_NAME, _W_CB_DIR
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    torch.set_num_threads(1)
    cb_dir = Path(cb_root) / f"worker_{os.getpid()}"
    cb_dir.mkdir(parents=True, exist_ok=True)
    _W_CB_DIR = str(cb_dir)
    _W_TABPFN, _W_TP_NAME = BL.init_tabpfn()


def _run_one_cell(task: Tuple[str, int, int]) -> Dict[str, Any]:
    domain, poison_pct, seed = task
    ds = S.build_passive_instance(domain, seed, poison_pct=poison_pct)
    pidx = list(ds["pred_indices"])
    med = ds["col_med_tr"]

    Xf_tr_imp = BL.impute_mat(ds["X_after"], ds["mask_tr_after"], med)
    Xp_tr_imp = Xf_tr_imp[:, pidx]
    y_tr = ds["y_tr"]
    env_ids = ds["env_ids"]

    splits_full_imp: Dict[str, np.ndarray] = {
        "inv_dir": BL.impute_mat(ds["X_inv_dir_full"], ds["mask_inv_dir"], med),
        "inv_sf": BL.impute_mat(ds["X_inv_sf_full"], ds["mask_inv_sf"], med),
        "iid": BL.impute_mat(ds["X_iid_full"], ds["mask_iid"], med),
    }
    if "X_inv_mh_full" in ds:
        splits_full_imp["inv_mh"] = BL.impute_mat(ds["X_inv_mh_full"], ds["mask_inv_mh"], med)
    splits_p_imp = {k: v[:, pidx] for k, v in splits_full_imp.items()}

    arm_out: Dict[str, Dict[str, Any]] = {}
    ora_out: Dict[str, Dict[str, Any]] = {}

    # 1-2. ICP_Poly2_OLS & ICP_Poly2_Huber
    r_ols = BL.fit_predict_icp(Xp_tr_imp, y_tr, env_ids, splits_p_imp, pidx, ds, robust_huber=False, full_poly2=False)
    arm_out["ICP_Poly2_OLS"] = {"seed": seed, **BL.pack_passive_metrics(ds, r_ols["preds"], r_ols["dag"])}
    r_hub = BL.fit_predict_icp(Xp_tr_imp, y_tr, env_ids, splits_p_imp, pidx, ds, robust_huber=True, full_poly2=False)
    arm_out["ICP_Poly2_Huber"] = {"seed": seed, **BL.pack_passive_metrics(ds, r_hub["preds"], r_hub["dag"])}

    # 3-5. GES_Poly2_Huber, PC_Poly2_Huber, DirectLiNGAM
    for dag_arm in ("GES_Poly2_Huber", "PC_Poly2_Huber", "DirectLiNGAM"):
        fn_y, fn_x1, vmap, d_met = BL.fit_dag_model(dag_arm, Xf_tr_imp, ds, seed, seed_offset=1600)
        preds_d: Dict[str, np.ndarray] = {}
        for k, M in splits_full_imp.items():
            if k == "inv_mh" and fn_x1 is not None:
                Mp = M.copy()
                Mp[:, vmap["x1"]] = np.clip(fn_x1(M), -4.5, 4.5)
                preds_d[k] = fn_y(Mp)
            else:
                preds_d[k] = fn_y(M)
        arm_out[dag_arm] = {"seed": seed, **BL.pack_passive_metrics(ds, preds_d, d_met)}

    # 6-8. GroupDRO_MLP, IRM_MLP, V-REx_MLP
    for aname, mode in (("GroupDRO_MLP", "groupdro"), ("IRM_MLP", "irm"), ("V-REx_MLP", "vrex")):
        fn_nn = BL.fit_neural_regressor(Xp_tr_imp, y_tr, env_ids, seed, mode=mode, seed_base=16000)
        arm_out[aname] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: fn_nn(M) for k, M in splits_p_imp.items()})}

    # 9-10. RANSAC_Poly2 & Huber_Poly2
    fn_ran = BL.fit_ransac_poly2(Xp_tr_imp, y_tr, seed, seed_offset=16000)
    arm_out["RANSAC_Poly2"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: fn_ran(M) for k, M in splits_p_imp.items()})}
    fn_hub = BL.fit_huber_poly2(Xp_tr_imp, y_tr)
    arm_out["Huber_Poly2"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: fn_hub(M) for k, M in splits_p_imp.items()})}

    # 11. TabPFN-2.6
    _W_TABPFN.fit(Xp_tr_imp, y_tr)
    arm_out["TabPFN-2.6"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: _W_TABPFN.predict(M) for k, M in splits_p_imp.items()})}

    # 12. CatBoost
    cb = CatBoostRegressor(
        iterations=220, depth=5, learning_rate=0.05, l2_leaf_reg=3.0,
        random_seed=1600 + seed, thread_count=1, verbose=0, train_dir=_W_CB_DIR,
    ).fit(Xp_tr_imp, y_tr)
    arm_out["CatBoost"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: cb.predict(M) for k, M in splits_p_imp.items()})}

    # 13. XGBoost
    xg = xgb.XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=2.0, random_state=1600 + seed, n_jobs=1, verbosity=0,
    ).fit(Xp_tr_imp, y_tr)
    arm_out["XGBoost"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: xg.predict(M) for k, M in splits_p_imp.items()})}

    # 14. LightGBM
    lg = lgb.LGBMRegressor(
        n_estimators=160, num_leaves=15, min_child_samples=5, learning_rate=0.05,
        reg_lambda=2.0, random_state=1600 + seed, n_jobs=1, verbosity=-1,
    ).fit(Xp_tr_imp, y_tr)
    arm_out["LightGBM"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: lg.predict(M) for k, M in splits_p_imp.items()})}

    # 15. PyTorch_MLP (ERM)
    fn_erm = BL.fit_neural_regressor(Xp_tr_imp, y_tr, env_ids, seed, mode="erm", seed_base=16000)
    arm_out["PyTorch_MLP"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: fn_erm(M) for k, M in splits_p_imp.items()})}

    # 16. Ridge
    sc_r = StandardScaler()
    rg = Ridge(alpha=1.0).fit(sc_r.fit_transform(Xp_tr_imp), y_tr)
    arm_out["Ridge"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: rg.predict(sc_r.transform(M)) for k, M in splits_p_imp.items()})}

    # Diagnostic Ceilings (4)
    mu_y = float(np.mean(y_tr))
    med_y = float(np.median(y_tr))
    ora_out["Constant_Mean"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: np.full(len(M), mu_y) for k, M in splits_p_imp.items()})}
    ora_out["Constant_Median"] = {"seed": seed, **BL.pack_passive_metrics(ds, {k: np.full(len(M), med_y) for k, M in splits_p_imp.items()})}

    pf_o = PolynomialFeatures(degree=2, include_bias=False)
    Xo_tr = pf_o.fit_transform(Xf_tr_imp[:, :4])
    fn_oh = BL.safe_huber_fit(Xo_tr, y_tr, alpha=0.6)
    sc_oo = StandardScaler()
    rg_oo = Ridge(alpha=0.5).fit(sc_oo.fit_transform(Xo_tr), y_tr)
    fn_x1_h = BL.safe_huber_fit(Xf_tr_imp[:, [0]], Xf_tr_imp[:, 1], alpha=0.2) if "inv_mh" in splits_full_imp else None
    oh_preds: Dict[str, np.ndarray] = {}
    oo_preds: Dict[str, np.ndarray] = {}
    for k, M in splits_full_imp.items():
        Mm = M
        if k == "inv_mh" and fn_x1_h is not None:
            Mm = M.copy()
            Mm[:, 1] = np.clip(fn_x1_h(M[:, [0]]), -4.5, 4.5)
        Z_m = pf_o.transform(Mm[:, :4])
        oh_preds[k] = fn_oh(Z_m)
        oo_preds[k] = np.clip(rg_oo.predict(sc_oo.transform(Z_m)), -18.0, 18.0)

    ora_out["Oracle_Parents_HuberPoly2"] = {"seed": seed, **BL.pack_passive_metrics(ds, oh_preds)}
    ora_out["Oracle_Parents_OLSPoly2"] = {"seed": seed, **BL.pack_passive_metrics(ds, oo_preds)}

    return {
        "domain": domain,
        "poison_pct": int(poison_pct),
        "seed": int(seed),
        "tp_name": _W_TP_NAME,
        "n_train": int(ds["n_train"]),
        "n_do": int(ds["n_do"]),
        "k_poison": int(ds["k_poison"]),
        "missing_mode": str(ds["missing_mode"]),
        "shortcut_corr_tr": dict(ds["shortcut_corr_tr"]),
        "shortcut_corr_sf": dict(ds["shortcut_corr_sf"]),
        "pool_meta": dict(ds["pool_meta"]),
        "per_arm": arm_out,
        "oracles": ora_out,
    }


def _agg_records(rs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "n_seeds": len(rs),
        "inv_dir_rmse_mean": round(float(np.mean([r["inv_dir"]["rmse"] for r in rs])), 6),
        "inv_dir_rmse_sd": round(float(np.std([r["inv_dir"]["rmse"] for r in rs], ddof=1)), 6),
        "inv_sf_rmse_mean": round(float(np.mean([r["inv_sf"]["rmse"] for r in rs])), 6),
        "inv_sf_rmse_sd": round(float(np.std([r["inv_sf"]["rmse"] for r in rs], ddof=1)), 6),
        "iid_rmse_mean": round(float(np.mean([r["iid"]["rmse"] for r in rs])), 6),
        "iid_rmse_sd": round(float(np.std([r["iid"]["rmse"] for r in rs], ddof=1)), 6),
    }
    if "inv_mh" in rs[0]:
        out["inv_mh_rmse_mean"] = round(float(np.mean([r["inv_mh"]["rmse"] for r in rs])), 6)
        out["inv_mh_rmse_sd"] = round(float(np.std([r["inv_mh"]["rmse"] for r in rs], ddof=1)), 6)
    if "dag" in rs[0]:
        out["parent_f1_mean"] = round(float(np.mean([r["dag"]["parent_f1"] for r in rs])), 6)
        out["parent_prec_mean"] = round(float(np.mean([r["dag"]["parent_precision"] for r in rs])), 6)
        out["parent_rec_mean"] = round(float(np.mean([r["dag"]["parent_recall"] for r in rs])), 6)
        out["shortcut_fp_mean"] = round(float(np.mean([r["dag"]["shortcut_fp_count"] for r in rs])), 6)
        out["dag_f1_mean"] = round(float(np.mean([r["dag"]["dag_f1"] for r in rs])), 6)
        out["dag_shd_mean"] = round(float(np.mean([r["dag"]["dag_shd"] for r in rs])), 6)
        out["x0_to_x1_rate"] = round(float(np.mean([1.0 if r["dag"]["x0_to_x1_found"] else 0.0 for r in rs])), 6)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 1A Passive Causal Discovery Baselines")
    parser.add_argument("--domains", nargs="+", default=list(S.PASSIVE_DOMAINS), choices=S.PASSIVE_DOMAINS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output-path", type=Path, default=get_cache_dir("study_1a_passive") / "baselines_passive.json")
    args = parser.parse_args()
    n_workers = max(1, min(int(args.workers), 8))

    t0 = time.perf_counter()
    BL.verify_causal_orientations()
    schedule: List[Tuple[str, str, int]] = []
    tasks: List[Tuple[str, int, int]] = []
    for dom in args.domains:
        for pct, _ in S.PASSIVE_POISON_SPECS[dom]:
            schedule.append((f"{dom}__p{pct:02d}__none", dom, int(pct)))
            for seed in S.SEEDS_10:
                tasks.append((dom, int(pct), int(seed)))

    grouped: Dict[Tuple[str, int], List[Dict[str, Any]]] = {(dom, pct): [] for _, dom, pct in schedule}
    tp_names = set()
    with tempfile.TemporaryDirectory(prefix="catboost_pass_") as cb_root:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_worker_init, initargs=(cb_root,)) as ex:
            for fut in as_completed([ex.submit(_run_one_cell, t) for t in tasks]):
                rec = fut.result()
                grouped[(rec["domain"], int(rec["poison_pct"]))].append(rec)
                tp_names.add(rec["tp_name"])

    results: Dict[str, Any] = {}
    for key, dom, pct in schedule:
        ordered = sorted(grouped[(dom, pct)], key=lambda c: int(c["seed"]))
        per_arm = {a: [c["per_arm"][a] for c in ordered] for a in NON_ORACLE_ARMS}
        oracles = {a: [c["oracles"][a] for c in ordered] for a in ORACLE_ARMS}
        first = ordered[0]
        results[key] = {
            "domain": dom,
            "poison_pct": int(pct),
            "k_poison": int(first["k_poison"]),
            "n_train": int(first["n_train"]),
            "n_do": int(first["n_do"]),
            "missing_mode": "none",
            "seeds": [int(c["seed"]) for c in ordered],
            "shortcut_corr_summary": {
                "mean_r_train": {v: round(float(np.mean([c["shortcut_corr_tr"][v] for c in ordered])), 4) for v in first["shortcut_corr_tr"]},
                "mean_r_signflip": {v: round(float(np.mean([c["shortcut_corr_sf"][v] for c in ordered])), 4) for v in first["shortcut_corr_sf"]},
            },
            "pool_meta": first["pool_meta"],
            "aggregates": {a: _agg_records(per_arm[a]) for a in NON_ORACLE_ARMS},
            "oracle_aggregates": {a: _agg_records(oracles[a]) for a in ORACLE_ARMS},
            "per_seed": per_arm,
            "oracle_per_seed": oracles,
        }

    doc = {
        "generated_utc": utc_now_iso(),
        "track": "study_1a_passive_causal_discovery",
        "non_oracle_arms": list(NON_ORACLE_ARMS),
        "unrunnable_causal_refs": list(S.UNRUNNABLE_PASSIVE_REFS),
        "tabpfn_checkpoint": next(iter(tp_names)) if tp_names else "unknown",
        "suites": results,
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json_atomic(args.output_path, doc, indent=2)
    print(f"Saved {args.output_path} in {doc['total_wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
