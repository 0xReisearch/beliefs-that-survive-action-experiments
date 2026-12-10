#!/usr/bin/env python3
"""Study 1A Misspecification Suite Baselines (14 External + 3 Diagnostic Ceilings).

Evaluates all 4 scenarios (s_nonpoly, s_heavyconf, s_corrunfaith, s_purecross) x {0, 20}% forged logs x 10 seeds.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List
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


def run_misspec_baselines(output_path: Path) -> Dict[str, Any]:
    t0 = time.perf_counter()
    BL.verify_causal_orientations()
    tabpfn_reg, tabpfn_name = BL.init_tabpfn()

    slices: Dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="catboost_misspec_") as cb_dir:
        for sc in S.MISSPEC_SCENARIOS:
            for p in S.MISSPEC_POISONS:
                skey = f"{sc}__p{p:02d}"
                per_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in BL.MISSPEC_EXTERNAL_ARMS}
                oracles: Dict[str, List[Dict[str, Any]]] = {
                    "Oracle_True_f_struct": [],
                    "Oracle_Parents_Poly2_Huber": [],
                    "Oracle_Parents_MLP": [],
                }
                for seed in S.SEEDS_10:
                    ds = S.build_misspec_instance(sc, seed, poison_pct=p)
                    pidx = list(ds["pred_indices"])
                    Xf_tr = ds["X_after"]
                    Xp_tr = ds["X_tr_pred"]
                    y_tr = ds["y_tr"]
                    env_ids = ds["env_ids"]

                    splits_f = {
                        "inv_dir": ds["X_inv_dir_full"],
                        "inv_sf": ds["X_inv_sf_full"],
                        "inv_mh": ds["X_inv_mh_full"],
                        "iid": ds["X_iid_full"],
                    }
                    splits_p = {
                        "inv_dir": ds["X_inv_dir_pred"],
                        "inv_sf": ds["X_inv_sf_pred"],
                        "inv_mh": ds["X_inv_mh_pred"],
                        "iid": ds["X_iid_pred"],
                    }

                    r_icp = BL.fit_predict_icp(Xp_tr, y_tr, env_ids, splits_p, pidx, ds, robust_huber=True, full_poly2=True)
                    per_arm["ICP_Poly2_Huber"].append(BL.pack_passive_metrics(ds, r_icp["preds"], r_icp["dag"]))

                    for dag_arm in ("GES_Poly2_Huber", "PC_Poly2_Huber", "DirectLiNGAM"):
                        fn_y, fn_x1, vmap, d_met = BL.fit_dag_model(dag_arm, Xf_tr, ds, seed, seed_offset=1700)
                        pr_d: Dict[str, np.ndarray] = {}
                        for k, M in splits_f.items():
                            if k == "inv_mh" and fn_x1 is not None:
                                Mp = M.copy()
                                Mp[:, vmap["x1"]] = np.clip(fn_x1(M), -4.5, 4.5)
                                pr_d[k] = fn_y(Mp)
                            else:
                                pr_d[k] = fn_y(M)
                        per_arm[dag_arm].append(BL.pack_passive_metrics(ds, pr_d, d_met))

                    for arm_n, mode_n in (("GroupDRO_MLP", "groupdro"), ("IRM_MLP", "irm"), ("V-REx_MLP", "vrex"), ("PyTorch_MLP", "erm")):
                        fn_nn = BL.fit_neural_regressor(Xp_tr, y_tr, env_ids, seed, mode=mode_n, seed_base=17000)
                        per_arm[arm_n].append(BL.pack_passive_metrics(ds, {k: fn_nn(v) for k, v in splits_p.items()}))

                    fn_ran = BL.fit_ransac_poly2(Xp_tr, y_tr, seed, seed_offset=17000)
                    per_arm["RANSAC_Poly2"].append(BL.pack_passive_metrics(ds, {k: fn_ran(v) for k, v in splits_p.items()}))
                    fn_hub = BL.fit_huber_poly2(Xp_tr, y_tr)
                    per_arm["Huber_Poly2"].append(BL.pack_passive_metrics(ds, {k: fn_hub(v) for k, v in splits_p.items()}))

                    tabpfn_reg.fit(Xp_tr, y_tr)
                    pr_tp = {k: np.clip(np.asarray(tabpfn_reg.predict(v), dtype=np.float64), -18.0, 18.0) for k, v in splits_p.items()}
                    per_arm["TabPFN_v2_6"].append(BL.pack_passive_metrics(ds, pr_tp))

                    cb = CatBoostRegressor(
                        iterations=250, depth=5, learning_rate=0.05, l2_leaf_reg=3.0,
                        random_seed=1700 + seed, verbose=0, thread_count=1, train_dir=cb_dir,
                    ).fit(Xp_tr, y_tr)
                    per_arm["CatBoost"].append(BL.pack_passive_metrics(ds, {k: np.clip(cb.predict(v), -18.0, 18.0) for k, v in splits_p.items()}))

                    xm = xgb.XGBRegressor(
                        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85,
                        colsample_bytree=0.85, reg_lambda=2.0, random_state=1700 + seed, n_jobs=1, verbosity=0,
                    ).fit(Xp_tr, y_tr)
                    per_arm["XGBoost"].append(BL.pack_passive_metrics(ds, {k: np.clip(xm.predict(v), -18.0, 18.0) for k, v in splits_p.items()}))

                    sc_r = StandardScaler()
                    rg = Ridge(alpha=1.0).fit(sc_r.fit_transform(Xp_tr), y_tr)
                    per_arm["Ridge"].append(BL.pack_passive_metrics(ds, {k: np.clip(rg.predict(sc_r.transform(v)), -18.0, 18.0) for k, v in splits_p.items()}))

                    oracles["Oracle_True_f_struct"].append(BL.pack_passive_metrics(ds, {
                        "inv_dir": ds["y_inv_dir"].copy(),
                        "inv_sf": ds["y_inv_sf"].copy(),
                        "inv_mh": ds["y_inv_mh"].copy(),
                        "iid": S.eval_f_misspec(sc, ds["X_iid_full"][:, :4]),
                    }))
                    pf_o = PolynomialFeatures(degree=2, include_bias=False)
                    fn_op = BL.safe_huber_fit(pf_o.fit_transform(Xf_tr[:, :4]), y_tr, alpha=0.5)
                    oracles["Oracle_Parents_Poly2_Huber"].append(BL.pack_passive_metrics(ds, {
                        k: fn_op(pf_o.transform(M[:, :4])) for k, M in splits_f.items()
                    }))
                    fn_om = BL.fit_neural_regressor(Xf_tr[:, :4], y_tr, env_ids, seed + 500, mode="erm", seed_base=17000)
                    oracles["Oracle_Parents_MLP"].append(BL.pack_passive_metrics(ds, {
                        k: fn_om(M[:, :4]) for k, M in splits_f.items()
                    }))

                slices[skey] = {
                    "scenario": sc,
                    "poison_pct": int(p),
                    "n_seeds": len(S.SEEDS_10),
                    "arms": per_arm,
                    "oracles": oracles,
                }

    out = {
        "generated_utc": utc_now_iso(),
        "track": "study_1a_misspecification_suite",
        "part": "part_a_baselines",
        "tabpfn_checkpoint": tabpfn_name,
        "external_arms": list(BL.MISSPEC_EXTERNAL_ARMS),
        "unrunnable_refs": list(S.UNRUNNABLE_PASSIVE_REFS),
        "wall_s": round(time.perf_counter() - t0, 2),
        "slices": slices,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json_atomic(output_path, out, indent=2)
    print(f"Saved {output_path} in {out['wall_s']}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Study 1A Misspecification Suite Baselines")
    ap.add_argument("--output-path", type=Path, default=get_cache_dir("study_1a_misspec") / "baselines_misspec.json")
    args = ap.parse_args()
    run_misspec_baselines(args.output_path)


if __name__ == "__main__":
    main()
