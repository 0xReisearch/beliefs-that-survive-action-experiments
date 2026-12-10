#!/usr/bin/env python3
"""Study 1B Active-Decision SLA Actuation Baselines & Oracle (n=10 Paired Seeds).

Evaluates all 12 external non-oracle arms + Oracle across 9 domain x poison slices (90 cells):
  - Domains: t1_binance, t2_cloud_autoscale, t3_llm_serving
  - Forged log levels: {0, 20, 35}%
  - Published references counted in N=20 full denominator: CausalBO, CBO, DCDI-Act, ENCO-Act.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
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

_WORKER_TABPFN: Optional[Any] = None
_WORKER_TABPFN_NAME: str = ""
_WORKER_CB_DIR: Optional[Path] = None


def _worker_init(cb_root: str) -> None:
    global _WORKER_TABPFN, _WORKER_TABPFN_NAME, _WORKER_CB_DIR
    torch.set_num_threads(1)
    cb_dir = Path(cb_root) / f"worker_{os.getpid()}"
    cb_dir.mkdir(parents=True, exist_ok=True)
    _WORKER_CB_DIR = cb_dir
    _WORKER_TABPFN, _WORKER_TABPFN_NAME = BL.init_tabpfn()


def _run_cell(task: Tuple[str, int, int]) -> Dict[str, Any]:
    dom, p, seed = task
    assert _WORKER_TABPFN is not None and _WORKER_CB_DIR is not None

    T, K = S.PART_B_T_INCIDENTS, S.PART_B_K_ARMS
    ds = S.build_active_instance(dom, seed, poison_pct=p)
    pidx = list(ds["pred_indices"])
    Xf_tr = ds["X_after"]
    Xp_tr = ds["X_tr_pred"]
    y_tr = ds["y_tr"]
    env_ids = ds["env_ids"]
    Xcand_p_flat = ds["X_cand_pred"].reshape(T * K, len(pidx))
    Xcand_f = ds["X_cand_full"]

    arms_out: Dict[str, Dict[str, Any]] = {}

    r_icp = BL.fit_predict_icp(Xp_tr, y_tr, env_ids, {}, pidx, ds, robust_huber=True, full_poly2=True)
    dec_icp = S.eval_part_b_decisions(r_icp["pred_fn"](Xcand_p_flat).reshape(T, K), ds)
    dec_icp["dag"] = r_icp["dag"]
    arms_out["ICP_Poly2_Huber"] = dec_icp

    fn_y, fn_x1, vmap, d_met = BL.fit_dag_model("GES_Poly2_Huber", Xf_tr, ds, seed, seed_offset=1700)
    Xc_g = Xcand_f.copy()
    if fn_x1 is not None:
        Xc_g[:, 0, vmap["x1"]] = np.clip(fn_x1(Xc_g[:, 0, :]), -4.5, 4.5)
    dec_ges = S.eval_part_b_decisions(fn_y(Xc_g.reshape(T * K, -1)).reshape(T, K), ds)
    dec_ges["dag"] = d_met
    arms_out["GES_Poly2_Huber"] = dec_ges

    for arm_n, mode_n in (("GroupDRO_MLP", "groupdro"), ("IRM_MLP", "irm"), ("V-REx_MLP", "vrex"), ("PyTorch_MLP", "erm")):
        fn_nn = BL.fit_neural_regressor(Xp_tr, y_tr, env_ids, seed, mode=mode_n, seed_base=17000)
        arms_out[arm_n] = S.eval_part_b_decisions(fn_nn(Xcand_p_flat).reshape(T, K), ds)

    _WORKER_TABPFN.fit(Xp_tr, y_tr)
    yh_tp = np.asarray(_WORKER_TABPFN.predict(Xcand_p_flat), dtype=np.float64).reshape(T, K)
    arms_out["TabPFN_v2_6"] = S.eval_part_b_decisions(yh_tp, ds)

    cb = CatBoostRegressor(
        iterations=250, depth=5, learning_rate=0.05, l2_leaf_reg=3.0,
        random_seed=1750 + seed, verbose=0, thread_count=1, train_dir=str(_WORKER_CB_DIR),
    ).fit(Xp_tr, y_tr)
    arms_out["CatBoost"] = S.eval_part_b_decisions(cb.predict(Xcand_p_flat).reshape(T, K), ds)

    xm = xgb.XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.85,
        colsample_bytree=0.85, reg_lambda=2.0, random_state=1750 + seed, n_jobs=1, verbosity=0,
    ).fit(Xp_tr, y_tr)
    arms_out["XGBoost"] = S.eval_part_b_decisions(xm.predict(Xcand_p_flat).reshape(T, K), ds)

    arms_out["LinUCB"] = S.eval_part_b_decisions(BL.score_active_linucb(ds), ds)
    arms_out["NeuralUCB"] = S.eval_part_b_decisions(BL.score_active_neuralucb(ds, seed), ds)

    dom_idx = S.ACTIVE_DOMAINS.index(dom)
    rng_r = np.random.default_rng(99000 + seed * 31 + p * 7 + dom_idx)
    arms_out["Random"] = S.eval_part_b_decisions(rng_r.random((T, K)), ds)

    oracle_rec = S.eval_part_b_decisions(ds["true_utility_usd"], ds)
    return {
        "domain": dom,
        "poison_pct": int(p),
        "seed": int(seed),
        "tabpfn_checkpoint": _WORKER_TABPFN_NAME,
        "arms": arms_out,
        "oracle": oracle_rec,
    }


def run_active_baselines(*, output_path: Path, n_workers: int = 4) -> Dict[str, Any]:
    t0 = time.perf_counter()
    BL.verify_causal_orientations()
    tasks = [(dom, int(p), int(seed)) for dom in S.ACTIVE_DOMAINS for p in S.ACTIVE_POISONS for seed in S.SEEDS_10]
    cell_map: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    ckpt_names = set()

    with tempfile.TemporaryDirectory(prefix="catboost_active_") as cb_root:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_worker_init, initargs=(cb_root,)) as ex:
            for fut in as_completed([ex.submit(_run_cell, t) for t in tasks]):
                res = fut.result()
                cell_map[(res["domain"], int(res["poison_pct"]), int(res["seed"]))] = res
                ckpt_names.add(res["tabpfn_checkpoint"])

    slices: Dict[str, Any] = {}
    for dom in S.ACTIVE_DOMAINS:
        for p in S.ACTIVE_POISONS:
            skey = f"{dom}__p{p:02d}"
            per_arm: Dict[str, List[Dict[str, Any]]] = {a: [] for a in BL.ACTIVE_EXTERNAL_ARMS}
            oracle_recs: List[Dict[str, Any]] = []
            for seed in S.SEEDS_10:
                cell = cell_map[(dom, int(p), int(seed))]
                for a in BL.ACTIVE_EXTERNAL_ARMS:
                    per_arm[a].append(cell["arms"][a])
                oracle_recs.append(cell["oracle"])
            slices[skey] = {
                "domain": dom,
                "poison_pct": int(p),
                "n_seeds": len(S.SEEDS_10),
                "arms": per_arm,
                "oracle": oracle_recs,
            }

    out = {
        "generated_utc": utc_now_iso(),
        "track": "study_1b_active_sla_actuation",
        "part": "part_b_baselines",
        "tabpfn_checkpoint": next(iter(ckpt_names)) if ckpt_names else "unknown",
        "external_arms": list(BL.ACTIVE_EXTERNAL_ARMS),
        "unrunnable_refs": list(S.UNRUNNABLE_ACTIVE_REFS),
        "wall_s": round(time.perf_counter() - t0, 2),
        "slices": slices,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_strict_json_atomic(output_path, out, indent=2)
    print(f"Saved {output_path} in {out['wall_s']}s", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Study 1B Active SLA Actuation Baselines")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--output-path", type=Path, default=get_cache_dir("study_1b_active_sla") / "baselines_active_sla.json")
    args = ap.parse_args()
    run_active_baselines(output_path=args.output_path, n_workers=max(1, min(int(args.workers), 8)))


if __name__ == "__main__":
    main()
