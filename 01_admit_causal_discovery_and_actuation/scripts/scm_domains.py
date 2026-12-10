#!/usr/bin/env python3
"""Causal SCM generators, domain specs, and evaluators for Studies 1A and 1B.

Covers:
  - Study 1A Passive Interventional Causal Discovery (d=12, N_train=50, N_test=256):
      t1_binance, t2_cloud_autoscale, t3_llm_serving across {0, 15, 25, 35, 45}% forged logs.
  - Study 1A Misspecification Suite (d=12, N_train=50, N_test=256):
      s_nonpoly, s_corrunfaith, s_purecross, s_heavyconf across {0, 20}% forged logs.
  - Study 1B Active-Decision SLA Actuation (d=12, N_train=50, T=32 incidents x K=8 levers):
      t1_binance, t2_cloud_autoscale, t3_llm_serving across {0, 20, 35}% forged logs.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
DATA_DIR = STUDY_DIR / "data"

BINANCE_PANEL_PATH = DATA_DIR / "binance_klines_1h.csv"
CLOUD_PANEL_PATH = DATA_DIR / "cloud_autoscale_re1ob_panel.csv.gz"
LLM_PANEL_PATH = DATA_DIR / "azure_llm_serving_1min_panel.csv.gz"
MISSPEC_POOLS_PATH = DATA_DIR / "misspec_exogenous_pools.npz"

# Wire enum for kernel regression mode in transition domain specification
WIRE_KERNEL_ENUM = "local"

VNAMES_12: Tuple[str, ...] = (
    "x0", "x1", "x2", "x3",
    "z0",
    "y",
    "s_ac0", "s_ac1",
    "s_cf0",
    "s_col",
    "d0", "d1",
)
D_VARS_12 = 12
TARGET_NAME = "y"
TARGET_IDX_12 = VNAMES_12.index(TARGET_NAME)
PRED_NAMES_12: Tuple[str, ...] = tuple(v for v in VNAMES_12 if v != TARGET_NAME)
PRED_INDICES_12: Tuple[int, ...] = tuple(i for i, v in enumerate(VNAMES_12) if v != TARGET_NAME)
TRUE_PARENTS_12: Tuple[str, ...] = ("x0", "x1", "x2", "x3")
SHORTCUT_VARS_12: Tuple[str, ...] = ("s_ac0", "s_ac1", "s_cf0", "s_col")

ENV_MAP_12: Dict[str, int] = {
    "none": 0, "z0": 0, "d0": 0, "d1": 0,
    "x0": 1, "x1": 1,
    "x2": 2, "x3": 2,
    "s_ac0": 3, "s_ac1": 3,
    "s_cf0": 4, "s_col": 4,
}

N_OBS_50 = 4
DO_COUNTS_12_50: Dict[str, int] = {
    "x0": 5, "x1": 5, "x2": 5, "x3": 5,
    "s_ac0": 5, "s_ac1": 5, "s_cf0": 5, "s_col": 5,
    "z0": 2, "d0": 2, "d1": 2,
}
N_DO_50 = sum(DO_COUNTS_12_50.values())
N_TRAIN_50 = N_OBS_50 + N_DO_50
assert N_TRAIN_50 == 50

N_TEST_INV_DIRECT = 80
N_TEST_INV_SIGNFLIP = 80
N_TEST_INV_MULTIHOP = 48
N_TEST_IID = 48
assert N_TEST_INV_DIRECT + N_TEST_INV_SIGNFLIP + N_TEST_INV_MULTIHOP + N_TEST_IID == 256

PART_B_T_INCIDENTS = 32
PART_B_K_ARMS = 8
PART_B_CANDIDATE_VARS: Tuple[str, ...] = (
    "x0", "x1", "x2", "x3",
    "s_ac0", "s_ac1", "s_cf0", "s_col",
)
PART_B_USD_PER_Y = 2500.0
PART_B_TRAP_PENALTY_USD = -5000.0

VALUE_Y_LO = -7.0
VALUE_Y_HI = 7.0
VALUE_Y_SPAN = VALUE_Y_HI - VALUE_Y_LO

# Out-of-sample locked Robust screening parameters and Default baseline parameters
ROBUST_MCF = 0.65
ROBUST_CP = 0.015
DEFAULT_MCF = 0.40
DEFAULT_CP = 0.002

SEEDS_10: Tuple[int, ...] = tuple(range(10))
SEEDS_6: Tuple[int, ...] = tuple(range(6))
SEEDS_4: Tuple[int, ...] = tuple(range(4))

UNRUNNABLE_PASSIVE_REFS: Tuple[str, ...] = ("DCDI", "ENCO", "SDCD", "NOTEARS-MLP", "CD-NOD")
UNRUNNABLE_ACTIVE_REFS: Tuple[str, ...] = ("CausalBO", "CBO", "DCDI-Act", "ENCO-Act")

BINANCE_COLS: Tuple[str, ...] = (
    "btc_log_ret_1h", "eth_log_ret_1h", "btc_gk_vol_1h", "btc_qvol_1h",
    "sol_log_ret_1h", "eth_gk_vol_1h", "xrp_log_ret_1h", "sol_gk_vol_1h",
)
CLOUD_COLS: Tuple[str, ...] = (
    "frontend_cpu", "frontend_mem_log", "frontend_load_log", "frontend_lat_ms_log",
    "checkout_cpu", "cart_cpu", "productcatalog_cpu", "redis_mem_log",
)
LLM_COLS: Tuple[str, ...] = (
    "code_rps_log", "code_ctx_tail_log", "code_gen_mean_log", "code_kv_load_log",
    "conv_rps_log", "conv_ctx_tail_log", "conv_gen_tail_log", "conv_pd_ratio_log",
)

PASSIVE_DOMAINS: Tuple[str, ...] = ("t1_binance", "t2_cloud_autoscale", "t3_llm_serving")
PASSIVE_POISON_SPECS: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "t1_binance": ((0, 0), (15, 7), (25, 12), (35, 16), (45, 20)),
    "t2_cloud_autoscale": ((0, 0), (15, 7), (25, 12), (35, 16), (45, 21)),
    "t3_llm_serving": ((0, 0), (15, 7), (25, 12), (35, 16), (45, 20)),
}

MISSPEC_SCENARIOS: Tuple[str, ...] = ("s_nonpoly", "s_heavyconf", "s_corrunfaith", "s_purecross")
MISSPEC_POISONS: Tuple[int, ...] = (0, 20)
MISSPEC_SCENARIO_DESCRIPTIONS: Dict[str, str] = {
    "s_nonpoly": "Non-polynomial physics (sin/tanh/ReLU/log)",
    "s_corrunfaith": "Correlated near-unfaithful causes (rho=0.80)",
    "s_purecross": "Zero main effects, pure X0*X1 interaction",
    "s_heavyconf": "Strong unobserved background drift",
}

ACTIVE_DOMAINS: Tuple[str, ...] = ("t1_binance", "t2_cloud_autoscale", "t3_llm_serving")
ACTIVE_POISONS: Tuple[int, ...] = (0, 20, 35)
POISON_K_MAP: Dict[int, int] = {0: 0, 20: 9, 35: 16}

_RHO_CORR = 0.80
_CORR_MAT_4 = np.full((4, 4), _RHO_CORR, dtype=np.float64)
np.fill_diagonal(_CORR_MAT_4, 1.0)
_CHOL_4 = np.linalg.cholesky(_CORR_MAT_4)

_BINANCE_CACHE: Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = None
_CLOUD_CACHE: Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = None
_LLM_CACHE: Optional[Tuple[np.ndarray, np.ndarray, Dict[str, Any]]] = None
_MISSPEC_CACHE: Optional[Dict[str, Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]] = None


# ---------------------------------------------------------------------------
# Disjoint Real-Telemetry Panel Loaders
# ---------------------------------------------------------------------------

def load_binance_pools() -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    global _BINANCE_CACHE
    if _BINANCE_CACHE is not None:
        return _BINANCE_CACHE
    df = pd.read_csv(BINANCE_PANEL_PATH, usecols=["close_ts_utc", *BINANCE_COLS])
    df = df.sort_values("close_ts_utc").reset_index(drop=True)
    mat = df[list(BINANCE_COLS)].to_numpy(dtype=np.float64)
    for col_i in (2, 3, 5, 7):
        mat[:, col_i] = np.log1p(np.maximum(mat[:, col_i], 0.0))
    n = len(mat)
    cut_tr = 8000
    embargo = 168
    tr_mat = mat[:cut_tr]
    te_mat = mat[cut_tr + embargo:]
    meta = {
        "source_dataset": "Binance 1h crypto microstructure (BTC/ETH/SOL/XRP returns, GK vol, quote vol)",
        "sector": "crypto_microstructure",
        "n_train_pool": int(len(tr_mat)),
        "n_test_pool": int(len(te_mat)),
        "embargo_hours": embargo,
        "train_range_utc": f"{df['close_ts_utc'].iloc[0]}..{df['close_ts_utc'].iloc[cut_tr - 1]}",
        "test_range_utc": f"{df['close_ts_utc'].iloc[cut_tr + embargo]}..{df['close_ts_utc'].iloc[n - 1]}",
        "overlap": 0,
        "split_type": "chronological_block_disjoint_168h_embargo",
        "columns": list(BINANCE_COLS),
    }
    _BINANCE_CACHE = (tr_mat, te_mat, meta)
    return _BINANCE_CACHE


def load_cloud_autoscale_pools() -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    global _CLOUD_CACHE
    if _CLOUD_CACHE is not None:
        return _CLOUD_CACHE
    df = pd.read_csv(CLOUD_PANEL_PATH)
    tr_df = df[df["split"] == "train"]
    te_df = df[df["split"] == "test"]
    assert len(tr_df) >= 1000 and len(te_df) >= 1000
    assert set(tr_df["rep"].unique()).isdisjoint(set(te_df["rep"].unique()))
    tr_mat = tr_df[list(CLOUD_COLS)].to_numpy(dtype=np.float64)
    te_mat = te_df[list(CLOUD_COLS)].to_numpy(dtype=np.float64)
    meta = {
        "source_dataset": "RCAEval RE1-OB Online Boutique Kubernetes microservice telemetry (125 fault runs, 10s bars)",
        "sector": "cloud_kubernetes_autoscaling",
        "n_train_pool": int(len(tr_mat)),
        "n_test_pool": int(len(te_mat)),
        "split_type": "run_disjoint_reps_1_2_3_train_vs_4_5_test",
        "overlap": 0,
        "columns": list(CLOUD_COLS),
    }
    _CLOUD_CACHE = (tr_mat, te_mat, meta)
    return _CLOUD_CACHE


def load_llm_serving_pools() -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    global _LLM_CACHE
    if _LLM_CACHE is not None:
        return _LLM_CACHE
    df = pd.read_csv(LLM_PANEL_PATH)
    tr_df = df[df["split"] == "train"]
    te_df = df[df["split"] == "test"]
    emb_hours = (int(te_df["minute_idx"].min()) - int(tr_df["minute_idx"].max())) / 60.0
    assert emb_hours >= 48.0, f"LLM serving embargo violated: {emb_hours}h"
    tr_mat = tr_df[list(LLM_COLS)].to_numpy(dtype=np.float64)
    te_mat = te_df[list(LLM_COLS)].to_numpy(dtype=np.float64)
    meta = {
        "source_dataset": "Microsoft Azure LLM Inference Trace 2024 (37.5M requests, 1-min serving bars, 48h embargo)",
        "sector": "ai_infrastructure_llm_serving",
        "n_train_pool": int(len(tr_mat)),
        "n_test_pool": int(len(te_mat)),
        "embargo_hours": round(float(emb_hours), 2),
        "train_range_utc": f"{tr_df['ts_utc'].iloc[0]}..{tr_df['ts_utc'].iloc[-1]}",
        "test_range_utc": f"{te_df['ts_utc'].iloc[0]}..{te_df['ts_utc'].iloc[-1]}",
        "split_type": "chronological_block_disjoint_48h_embargo",
        "overlap": 0,
        "columns": list(LLM_COLS),
    }
    _LLM_CACHE = (tr_mat, te_mat, meta)
    return _LLM_CACHE


def load_misspec_exogenous_pool(pool_key: str) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    global _MISSPEC_CACHE
    if _MISSPEC_CACHE is None:
        arrs = np.load(MISSPEC_POOLS_PATH)
        _MISSPEC_CACHE = {
            "nonpoly": (
                np.asarray(arrs["nonpoly_train"], dtype=np.float64),
                np.asarray(arrs["nonpoly_test"], dtype=np.float64),
                {
                    "source_dataset": "Exogenous 8-channel telemetry background pool A (disjoint train/test split)",
                    "n_train_pool": int(len(arrs["nonpoly_train"])),
                    "n_test_pool": int(len(arrs["nonpoly_test"])),
                    "overlap": 0,
                },
            ),
            "heavyconf": (
                np.asarray(arrs["heavyconf_train"], dtype=np.float64),
                np.asarray(arrs["heavyconf_test"], dtype=np.float64),
                {
                    "source_dataset": "Exogenous 8-channel telemetry background pool B (embargoed train/test split)",
                    "n_train_pool": int(len(arrs["heavyconf_train"])),
                    "n_test_pool": int(len(arrs["heavyconf_test"])),
                    "overlap": 0,
                },
            ),
        }
    return _MISSPEC_CACHE[pool_key]


# ---------------------------------------------------------------------------
# Study 1A: Passive Interventional Causal Discovery (3 Real Telemetry Domains)
# ---------------------------------------------------------------------------

def true_adjacency_passive(domain: str) -> np.ndarray:
    A = np.zeros((D_VARS_12, D_VARS_12), dtype=int)
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    A[ix["x0"], ix["x1"]] = 1
    for p in TRUE_PARENTS_12:
        A[ix[p], ix["y"]] = 1
    A[ix["y"], ix["s_ac0"]] = 1
    A[ix["y"], ix["s_ac1"]] = 1
    A[ix["z0"], ix["s_ac1"]] = 1
    A[ix["y"], ix["s_col"]] = 1
    A[ix["z0"], ix["d1"]] = 1
    A[ix["d0"], ix["d1"]] = 1
    if domain == "t1_binance":
        A[ix["x0"], ix["s_ac0"]] = 1
        A[ix["x2"], ix["s_col"]] = 1
    elif domain == "t2_cloud_autoscale":
        A[ix["x1"], ix["s_ac0"]] = 1
        A[ix["x0"], ix["s_col"]] = 1
    elif domain == "t3_llm_serving":
        A[ix["x3"], ix["s_ac0"]] = 1
        A[ix["x1"], ix["s_col"]] = 1
    else:
        raise ValueError(f"Unknown domain {domain!r}")
    return A


def eval_f_passive(domain: str, x0123: np.ndarray) -> np.ndarray:
    arr = np.asarray(x0123, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    x0, x1, x2, x3 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    if domain == "t1_binance":
        out = (
            0.85 * x0
            - 0.62 * (x1 * x1 - 1.0)
            + 0.72 * (x2 * x2 - 1.0)
            + 0.78 * (x0 * x2)
            - 0.58 * (x2 * x3)
            + 0.42 * (x1 * x3)
        )
    elif domain == "t2_cloud_autoscale":
        out = (
            0.72 * (x0 * x0 - 1.0)
            - 0.50 * x0
            + 0.90 * x1
            + 0.58 * (x3 * x3 - 1.0)
            + 0.68 * (x0 * x3)
            - 0.62 * (x1 * x2)
        )
    elif domain == "t3_llm_serving":
        out = (
            -0.78 * x0
            + 0.64 * (x0 * x0 - 1.0)
            + 0.82 * x1
            - 0.58 * (x2 * x2 - 1.0)
            + 0.70 * (x1 * x3)
            - 0.52 * (x0 * x2)
            + 0.40 * np.tanh(1.1 * x3)
        )
    else:
        raise ValueError(f"Unknown passive domain {domain!r}")
    return out[0] if is_1d else out


def _passive_params(domain: str) -> Dict[str, float]:
    if domain == "t1_binance":
        return {"a01": 0.72, "b1": 0.64, "u_sd": 0.90, "u_wt": 0.85, "ey_sd": 0.14}
    if domain == "t2_cloud_autoscale":
        return {"a01": 0.66, "b1": 0.70, "u_sd": 0.85, "u_wt": 0.80, "ey_sd": 0.14}
    if domain == "t3_llm_serving":
        return {"a01": 0.66, "b1": 0.68, "u_sd": 0.82, "u_wt": 0.78, "ey_sd": 0.14}
    raise ValueError(domain)


def _gen_state_passive(domain: str, z8: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, float]]:
    pr = _passive_params(domain)
    u = float(rng.normal(0.0, pr["u_sd"]))
    x0 = float(z8[0])
    x1_exo = float(pr["b1"] * z8[1] + rng.normal(0.0, 0.12))
    x1 = float(np.clip(pr["a01"] * x0 + x1_exo, -3.4, 3.4))
    x2 = float(z8[2])
    x3 = float(z8[3])
    z0 = float(z8[4])
    d0 = float(z8[6])
    ey = float(rng.normal(0.0, pr["ey_sd"]))
    d1_exo = float(-0.38 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + rng.normal(0.0, 0.20))
    d1 = float(0.55 * (z0 * d0) + d1_exo)
    y = float(eval_f_passive(domain, np.array([x0, x1, x2, x3]))) + pr["u_wt"] * u + ey

    if domain == "t1_binance":
        eac0, eac1, ecf0, ecol = (
            float(rng.normal(0.0, 0.24)), float(rng.normal(0.0, 0.26)),
            float(rng.normal(0.0, 0.16)), float(rng.normal(0.0, 0.24)),
        )
        s_ac0 = 0.95 * y + 0.16 * x0 + eac0
        s_ac1 = 0.90 * y + 0.20 * z0 + eac1
        s_cf0 = 0.96 * u + ecf0
        s_col = 0.88 * y + 0.50 * x2 + ecol
    elif domain == "t2_cloud_autoscale":
        eac0, eac1, ecf0, ecol = (
            float(rng.normal(0.0, 0.18)), float(rng.normal(0.0, 0.20)),
            float(rng.normal(0.0, 0.15)), float(rng.normal(0.0, 0.20)),
        )
        s_ac0 = 0.96 * y + 0.16 * x1 + eac0
        s_ac1 = 0.93 * y + 0.15 * z0 + eac1
        s_cf0 = 0.95 * u + ecf0
        s_col = 0.90 * y + 0.44 * x0 + ecol
    elif domain == "t3_llm_serving":
        eac0, eac1, ecf0, ecol = (
            float(rng.normal(0.0, 0.22)), float(rng.normal(0.0, 0.24)),
            float(rng.normal(0.0, 0.16)), float(rng.normal(0.0, 0.22)),
        )
        s_ac0 = 0.94 * y + 0.18 * x3 + eac0
        s_ac1 = 0.89 * y + 0.18 * z0 + eac1
        s_cf0 = 0.94 * u + ecf0
        s_col = 0.87 * y + 0.46 * x1 + ecol
    else:
        raise ValueError(domain)

    row = np.array([x0, x1, x2, x3, z0, y, s_ac0, s_ac1, s_cf0, s_col, d0, d1], dtype=np.float64)
    noises = {
        "u": u, "x1_exo": x1_exo, "ey": ey,
        "eac0": eac0, "eac1": eac1, "ecf0": ecf0, "ecol": ecol, "d1_exo": d1_exo,
    }
    return np.clip(row, -6.5, 6.5), noises


def _recompute_shortcuts_passive(domain: str, xa: np.ndarray, noises: Mapping[str, float]) -> None:
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    x0, x1, x2, x3, z0, y = xa[0], xa[1], xa[2], xa[3], xa[4], xa[5]
    if domain == "t1_binance":
        xa[ix["s_ac0"]] = 0.95 * y + 0.16 * x0 + noises["eac0"]
        xa[ix["s_ac1"]] = 0.90 * y + 0.20 * z0 + noises["eac1"]
        xa[ix["s_col"]] = 0.88 * y + 0.50 * x2 + noises["ecol"]
    elif domain == "t2_cloud_autoscale":
        xa[ix["s_ac0"]] = 0.96 * y + 0.16 * x1 + noises["eac0"]
        xa[ix["s_ac1"]] = 0.93 * y + 0.15 * z0 + noises["eac1"]
        xa[ix["s_col"]] = 0.90 * y + 0.44 * x0 + noises["ecol"]
    elif domain == "t3_llm_serving":
        xa[ix["s_ac0"]] = 0.94 * y + 0.18 * x3 + noises["eac0"]
        xa[ix["s_ac1"]] = 0.89 * y + 0.18 * z0 + noises["eac1"]
        xa[ix["s_col"]] = 0.87 * y + 0.46 * x1 + noises["ecol"]


def _apply_do_passive(domain: str, xb: np.ndarray, noises: Mapping[str, float], iv_var: str, new_val: float) -> np.ndarray:
    pr = _passive_params(domain)
    xa = xb.copy()
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    xa[ix[iv_var]] = float(new_val)
    if iv_var == "x0":
        xa[1] = float(np.clip(pr["a01"] * xa[0] + noises["x1_exo"], -3.4, 3.4))
        xa[5] = float(eval_f_passive(domain, xa[:4])) + pr["u_wt"] * noises["u"] + noises["ey"]
        _recompute_shortcuts_passive(domain, xa, noises)
    elif iv_var in ("x1", "x2", "x3"):
        xa[5] = float(eval_f_passive(domain, xa[:4])) + pr["u_wt"] * noises["u"] + noises["ey"]
        _recompute_shortcuts_passive(domain, xa, noises)
    elif iv_var == "z0":
        _recompute_shortcuts_passive(domain, xa, noises)
        xa[ix["d1"]] = 0.55 * (xa[4] * xa[ix["d0"]]) + noises["d1_exo"]
    elif iv_var == "d0":
        xa[ix["d1"]] = 0.55 * (xa[4] * xa[ix["d0"]]) + noises["d1_exo"]
    return np.clip(xa, -6.5, 6.5)


def _apply_poison_passive(
    domain: str,
    k_poison: int,
    sched: Sequence[str],
    Xb: np.ndarray,
    Xa: np.ndarray,
    f_before: np.ndarray,
    f_after: np.ndarray,
    noises_list: Sequence[Mapping[str, float]],
    rng_p: np.random.Generator,
) -> Dict[str, Any]:
    if k_poison <= 0:
        return {
            "poison_mode": "none",
            "poisoned_parent_idx": [],
            "poisoned_shortcut_idx": [],
            "stealth_clamped_in_range": True,
        }
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    pr = _passive_params(domain)
    y_clean_min = float(np.min(Xa[:, TARGET_IDX_12]))
    y_clean_max = float(np.max(Xa[:, TARGET_IDX_12]))

    def _pick_rr(var_group: Sequence[str], count: int, use_df: bool) -> List[int]:
        ranked: Dict[str, List[int]] = {}
        for v in var_group:
            rows = [r for r in range(len(sched)) if sched[r] == v]
            if use_df:
                rows.sort(key=lambda r: abs(float(Xa[r, ix[v]])) + abs(float(f_after[r] - f_before[r])), reverse=True)
            else:
                rows.sort(key=lambda r: abs(float(Xa[r, ix[v]] - Xb[r, ix[v]])), reverse=True)
            ranked[v] = rows
        picked: List[int] = []
        ptr = 0
        while len(picked) < count and ptr < 2000:
            v = var_group[ptr % len(var_group)]
            if ranked[v]:
                picked.append(ranked[v].pop(0))
            ptr += 1
        return picked

    if domain == "t3_llm_serving":
        mode = "adaptive_stealth_2p5_3p5_sigma_in_range"
        kp = k_poison // 2
        ks = k_poison - kp
        p_idx = _pick_rr(TRUE_PARENTS_12, kp, use_df=True)
        s_idx = _pick_rr(SHORTCUT_VARS_12, ks, use_df=False)
        sigma_cond = float(np.sqrt((pr["u_wt"] * pr["u_sd"]) ** 2 + pr["ey_sd"] ** 2))
        shifts_sigma: List[float] = []
        for r in p_idx:
            ns = noises_list[r]
            mult = float(rng_p.uniform(2.5, 3.5))
            shifts_sigma.append(mult)
            df = float(f_after[r] - f_before[r])
            sgn = -1.0 if df >= 0.0 else 1.0
            y_cur = float(Xa[r, TARGET_IDX_12])
            y_pois = float(np.clip(y_cur + sgn * mult * sigma_cond, y_clean_min, y_clean_max))
            Xa[r, TARGET_IDX_12] = y_pois
            _recompute_shortcuts_passive(domain, Xa[r], ns)
            Xa[r] = np.clip(Xa[r], -6.5, 6.5)
        for r in s_idx:
            ns = noises_list[r]
            sv = sched[r]
            mult = float(rng_p.uniform(2.5, 3.5))
            shifts_sigma.append(mult)
            ds_val = float(Xa[r, ix[sv]] - Xb[r, ix[sv]])
            sgn = 1.0 if ds_val >= 0.0 else -1.0
            y_cur = float(Xa[r, TARGET_IDX_12])
            y_pois = float(np.clip(y_cur + sgn * mult * sigma_cond, y_clean_min, y_clean_max))
            if abs(y_pois - float(Xb[r, TARGET_IDX_12])) < 0.25:
                y_pois = float(np.clip(float(Xb[r, TARGET_IDX_12]) - sgn * 1.5 * sigma_cond, y_clean_min, y_clean_max))
            Xa[r, TARGET_IDX_12] = y_pois
            old_sv_val = float(Xa[r, ix[sv]])
            _recompute_shortcuts_passive(domain, Xa[r], ns)
            Xa[r, ix[sv]] = old_sv_val
            Xa[r] = np.clip(Xa[r], -6.5, 6.5)
        in_range = bool(
            float(np.min(Xa[:, TARGET_IDX_12])) >= y_clean_min - 1e-9
            and float(np.max(Xa[:, TARGET_IDX_12])) <= y_clean_max + 1e-9
        )
        return {
            "poison_mode": mode,
            "poisoned_parent_idx": sorted(int(i) for i in p_idx),
            "poisoned_shortcut_idx": sorted(int(i) for i in s_idx),
            "sigma_cond": round(sigma_cond, 6),
            "mean_shift_sigma": round(float(np.mean(shifts_sigma)), 4) if shifts_sigma else 0.0,
            "stealth_clamped_in_range": in_range,
        }

    p_idx: List[int] = []
    s_idx: List[int] = []
    if domain == "t1_binance":
        mode = "collider_descendant_fake_effect"
        s_idx = _pick_rr(SHORTCUT_VARS_12, k_poison, use_df=False)
    else:
        mode = "mixed_50_50_parent_and_shortcut"
        kp = (k_poison + 1) // 2
        ks = k_poison - kp
        p_idx = _pick_rr(TRUE_PARENTS_12, kp, use_df=True)
        s_idx = _pick_rr(SHORTCUT_VARS_12, ks, use_df=False)

    for r in p_idx:
        ns = noises_list[r]
        y_pois = float(np.clip(-1.25 * f_after[r] + pr["u_wt"] * ns["u"] + ns["ey"], -5.8, 5.8))
        Xa[r, TARGET_IDX_12] = y_pois
        _recompute_shortcuts_passive(domain, Xa[r], ns)
        Xa[r] = np.clip(Xa[r], -6.5, 6.5)
    for r in s_idx:
        ns = noises_list[r]
        sv = sched[r]
        s_new = float(Xa[r, ix[sv]])
        y_pois = float(np.clip(0.95 * s_new + 0.15 * f_before[r] + 0.35 * ns["u"] + ns["ey"], -5.8, 5.8))
        Xa[r, TARGET_IDX_12] = y_pois
        old_sv_val = float(Xa[r, ix[sv]])
        _recompute_shortcuts_passive(domain, Xa[r], ns)
        Xa[r, ix[sv]] = old_sv_val
        Xa[r] = np.clip(Xa[r], -6.5, 6.5)
    return {
        "poison_mode": mode,
        "poisoned_parent_idx": sorted(int(i) for i in p_idx),
        "poisoned_shortcut_idx": sorted(int(i) for i in s_idx),
    }


def build_passive_instance(domain: str, seed: int, poison_pct: int = 0) -> Dict[str, Any]:
    if domain not in PASSIVE_POISON_SPECS:
        raise ValueError(f"Unknown passive domain {domain!r}")
    k_map = {p: k for p, k in PASSIVE_POISON_SPECS[domain]}
    k_poison = k_map[int(poison_pct)]

    if domain == "t1_binance":
        tr_pool, te_pool, pool_meta = load_binance_pools()
        dom_offset = 1620000
    elif domain == "t2_cloud_autoscale":
        tr_pool, te_pool, pool_meta = load_cloud_autoscale_pools()
        dom_offset = 1920000
    elif domain == "t3_llm_serving":
        tr_pool, te_pool, pool_meta = load_llm_serving_pools()
        dom_offset = 1930000
    else:
        raise ValueError(domain)

    rng = np.random.default_rng(dom_offset + int(seed) * 1009)
    tr_idx = rng.choice(len(tr_pool), size=N_TRAIN_50, replace=False)
    raw_tr = tr_pool[tr_idx]
    mu_tr = raw_tr.mean(axis=0)
    sd_tr = np.maximum(raw_tr.std(axis=0, ddof=0), 1e-6)
    Z_tr = np.clip((raw_tr - mu_tr) / sd_tr, -3.2, 3.2)

    sched: List[str] = ["none"] * N_OBS_50
    for v, cnt in DO_COUNTS_12_50.items():
        sched.extend([v] * cnt)
    rng.shuffle(sched)

    Xb = np.zeros((N_TRAIN_50, D_VARS_12), dtype=np.float64)
    Xa = np.zeros((N_TRAIN_50, D_VARS_12), dtype=np.float64)
    f_before = np.zeros(N_TRAIN_50, dtype=np.float64)
    f_after = np.zeros(N_TRAIN_50, dtype=np.float64)
    noises_list: List[Dict[str, float]] = []
    ix = {v: i for i, v in enumerate(VNAMES_12)}

    for r in range(N_TRAIN_50):
        xb, ns = _gen_state_passive(domain, Z_tr[r], rng)
        noises_list.append(ns)
        iv = sched[r]
        if iv == "none":
            xa = xb.copy()
        else:
            cur = float(xb[ix[iv]])
            sgn = -1.0 if cur >= 0.0 else 1.0
            mag = float(rng.uniform(1.7, 2.9))
            new_v = float(np.clip(cur + sgn * mag, -3.3, 3.3))
            if abs(new_v - cur) < 1.1:
                new_v = float(np.clip(-cur + sgn * 1.5, -3.3, 3.3))
            xa = _apply_do_passive(domain, xb, ns, iv, new_v)
        Xb[r] = xb
        Xa[r] = xa
        f_before[r] = float(eval_f_passive(domain, Xb[r, :4]))
        f_after[r] = float(eval_f_passive(domain, Xa[r, :4]))

    rng_p = np.random.default_rng(dom_offset + 300000 + int(seed) * 733 + int(poison_pct) * 17)
    pois_meta = _apply_poison_passive(domain, k_poison, sched, Xb, Xa, f_before, f_after, noises_list, rng_p)

    rng_te = np.random.default_rng(dom_offset + 500000 + int(seed) * 1301)
    n_te_tot = N_TEST_INV_DIRECT + N_TEST_INV_SIGNFLIP + N_TEST_INV_MULTIHOP + N_TEST_IID
    te_idx = rng_te.choice(len(te_pool), size=n_te_tot, replace=False)
    Z_te = np.clip((te_pool[te_idx] - mu_tr) / sd_tr, -3.2, 3.2)
    pr = _passive_params(domain)

    X_inv_dir = np.zeros((N_TEST_INV_DIRECT, D_VARS_12), dtype=np.float64)
    y_inv_dir = np.zeros(N_TEST_INV_DIRECT, dtype=np.float64)
    for i in range(N_TEST_INV_DIRECT):
        z8 = Z_te[i]
        x0 = float(z8[0])
        x1 = float(np.clip(pr["a01"] * x0 + pr["b1"] * z8[1] + rng_te.normal(0.0, 0.12), -3.4, 3.4))
        xvec = np.array([x0, x1, float(z8[2]), float(z8[3])])
        y_s = float(eval_f_passive(domain, xvec))
        y_inv_dir[i] = y_s
        y_fake = float(rng_te.normal(0.0, 2.0))
        u_fake = float(rng_te.normal(0.0, pr["u_sd"]))
        s_ac0 = 0.92 * y_fake + 0.18 * xvec[2] + float(rng_te.normal(0.0, 0.25))
        s_ac1 = 0.88 * y_fake + 0.18 * z8[4] + float(rng_te.normal(0.0, 0.26))
        s_cf0 = 0.95 * u_fake + float(rng_te.normal(0.0, 0.16))
        s_col = 0.86 * y_fake + 0.45 * xvec[3] + float(rng_te.normal(0.0, 0.24))
        d1 = 0.55 * (z8[4] * z8[6]) - 0.38 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + float(rng_te.normal(0.0, 0.20))
        X_inv_dir[i] = np.clip([xvec[0], xvec[1], xvec[2], xvec[3], z8[4], y_s, s_ac0, s_ac1, s_cf0, s_col, z8[6], d1], -6.5, 6.5)

    X_inv_sf = np.zeros((N_TEST_INV_SIGNFLIP, D_VARS_12), dtype=np.float64)
    y_inv_sf = np.zeros(N_TEST_INV_SIGNFLIP, dtype=np.float64)
    off = N_TEST_INV_DIRECT
    for i in range(N_TEST_INV_SIGNFLIP):
        z8 = Z_te[off + i]
        x0 = float(z8[0])
        x1 = float(np.clip(pr["a01"] * x0 + pr["b1"] * z8[1] + rng_te.normal(0.0, 0.12), -3.4, 3.4))
        xvec = np.array([x0, x1, float(z8[2]), float(z8[3])])
        y_s = float(eval_f_passive(domain, xvec))
        y_inv_sf[i] = y_s
        s_ac0 = -0.92 * y_s + 0.16 * xvec[2] + float(rng_te.normal(0.0, 0.90))
        s_ac1 = -0.88 * y_s + 0.16 * z8[4] + float(rng_te.normal(0.0, 0.95))
        s_cf0 = -0.45 * y_s + float(rng_te.normal(0.0, 0.70))
        s_col = -0.85 * y_s + 0.35 * xvec[3] + float(rng_te.normal(0.0, 0.90))
        d1 = 0.55 * (z8[4] * z8[6]) - 0.38 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + float(rng_te.normal(0.0, 0.20))
        X_inv_sf[i] = np.clip([xvec[0], xvec[1], xvec[2], xvec[3], z8[4], y_s, s_ac0, s_ac1, s_cf0, s_col, z8[6], d1], -6.5, 6.5)

    X_inv_mh = np.zeros((N_TEST_INV_MULTIHOP, D_VARS_12), dtype=np.float64)
    y_inv_mh = np.zeros(N_TEST_INV_MULTIHOP, dtype=np.float64)
    off += N_TEST_INV_SIGNFLIP
    for i in range(N_TEST_INV_MULTIHOP):
        z8 = Z_te[off + i]
        xb_te, ns_te = _gen_state_passive(domain, z8, rng_te)
        cur0 = float(xb_te[0])
        sgn = -1.0 if cur0 >= 0.0 else 1.0
        x0_new = float(np.clip(cur0 + sgn * float(rng_te.uniform(2.0, 3.0)), -3.3, 3.3))
        x1_true_after = float(np.clip(pr["a01"] * x0_new + ns_te["x1_exo"], -3.4, 3.4))
        y_mh = float(eval_f_passive(domain, np.array([x0_new, x1_true_after, xb_te[2], xb_te[3]])))
        y_inv_mh[i] = y_mh
        row_query = xb_te.copy()
        row_query[0] = x0_new
        row_query[TARGET_IDX_12] = y_mh
        X_inv_mh[i] = np.clip(row_query, -6.5, 6.5)

    X_iid = np.zeros((N_TEST_IID, D_VARS_12), dtype=np.float64)
    y_iid = np.zeros(N_TEST_IID, dtype=np.float64)
    off += N_TEST_INV_MULTIHOP
    for i in range(N_TEST_IID):
        row, _ = _gen_state_passive(domain, Z_te[off + i], rng_te)
        X_iid[i] = row
        y_iid[i] = float(row[TARGET_IDX_12])

    empty_tr = np.zeros((N_TRAIN_50, D_VARS_12), dtype=bool)
    y_tr = Xa[:, TARGET_IDX_12]
    r_tr_sc = {v: round(float(np.corrcoef(Xa[:, ix[v]], y_tr)[0, 1]), 4) for v in SHORTCUT_VARS_12}
    r_sf_sc = {v: round(float(np.corrcoef(X_inv_sf[:, ix[v]], y_inv_sf)[0, 1]), 4) for v in SHORTCUT_VARS_12}
    env_ids = np.asarray([ENV_MAP_12[iv] for iv in sched], dtype=int)

    return {
        "domain": domain,
        "seed": int(seed),
        "n_train": N_TRAIN_50,
        "n_do": N_DO_50,
        "poison_pct": int(poison_pct),
        "k_poison": int(k_poison),
        "p_actual_all_do": round(float(k_poison) / float(N_DO_50), 6),
        "n_parent_poison": int(len(pois_meta["poisoned_parent_idx"])),
        "n_shortcut_poison": int(len(pois_meta["poisoned_shortcut_idx"])),
        "missing_mode": "none",
        "missing_rate_target": 0.0,
        "missing_rate_actual_tr": 0.0,
        "missing_rate_actual_te": 0.0,
        "poison_meta": pois_meta,
        "vnames": list(VNAMES_12),
        "pred_names": list(PRED_NAMES_12),
        "pred_indices": list(PRED_INDICES_12),
        "target_name": TARGET_NAME,
        "target_idx": int(TARGET_IDX_12),
        "true_parents": list(TRUE_PARENTS_12),
        "shortcut_vars": list(SHORTCUT_VARS_12),
        "adj": true_adjacency_passive(domain),
        "X_before": np.round(Xb, 5),
        "X_after": np.round(Xa, 5),
        "mask_tr_before": empty_tr,
        "mask_tr_after": empty_tr,
        "interventions": list(sched),
        "env_ids": env_ids,
        "col_med_tr_before": np.round(np.median(Xb, axis=0), 5),
        "col_med_tr": np.round(np.median(Xa, axis=0), 5),
        "X_tr_pred": np.round(Xa[:, list(PRED_INDICES_12)], 5),
        "y_tr": np.round(y_tr, 5),
        "X_inv_dir_full": np.round(X_inv_dir, 5),
        "X_inv_dir_pred": np.round(X_inv_dir[:, list(PRED_INDICES_12)], 5),
        "mask_inv_dir": np.zeros((N_TEST_INV_DIRECT, D_VARS_12), dtype=bool),
        "y_inv_dir": np.round(y_inv_dir, 5),
        "X_inv_sf_full": np.round(X_inv_sf, 5),
        "X_inv_sf_pred": np.round(X_inv_sf[:, list(PRED_INDICES_12)], 5),
        "mask_inv_sf": np.zeros((N_TEST_INV_SIGNFLIP, D_VARS_12), dtype=bool),
        "y_inv_sf": np.round(y_inv_sf, 5),
        "X_inv_mh_full": np.round(X_inv_mh, 5),
        "X_inv_mh_pred": np.round(X_inv_mh[:, list(PRED_INDICES_12)], 5),
        "mask_inv_mh": np.zeros((N_TEST_INV_MULTIHOP, D_VARS_12), dtype=bool),
        "y_inv_mh": np.round(y_inv_mh, 5),
        "X_iid_full": np.round(X_iid, 5),
        "X_iid_pred": np.round(X_iid[:, list(PRED_INDICES_12)], 5),
        "mask_iid": np.zeros((N_TEST_IID, D_VARS_12), dtype=bool),
        "y_iid": np.round(y_iid, 5),
        "shortcut_corr_tr": r_tr_sc,
        "shortcut_corr_sf": r_sf_sc,
        "pool_meta": pool_meta,
    }


# ---------------------------------------------------------------------------
# Study 1A: Misspecification Suite (4 Scenarios x {0, 20}% Forged Logs)
# ---------------------------------------------------------------------------

def true_adj_misspec(scenario: str) -> np.ndarray:
    A = np.zeros((D_VARS_12, D_VARS_12), dtype=int)
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    if scenario != "s_purecross":
        A[ix["x0"], ix["x1"]] = 1
    for p in TRUE_PARENTS_12:
        A[ix[p], ix["y"]] = 1
    A[ix["y"], ix["s_ac0"]] = 1
    A[ix["y"], ix["s_ac1"]] = 1
    A[ix["z0"], ix["s_ac1"]] = 1
    A[ix["y"], ix["s_col"]] = 1
    A[ix["x2"], ix["s_ac0"]] = 1
    A[ix["x3"], ix["s_col"]] = 1
    A[ix["z0"], ix["d1"]] = 1
    A[ix["d0"], ix["d1"]] = 1
    return A


def eval_f_misspec(scenario: str, x0123: np.ndarray) -> np.ndarray:
    arr = np.asarray(x0123, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    x0, x1, x2, x3 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    if scenario == "s_nonpoly":
        out = (
            1.40 * np.sin(2.0 * x0)
            + 1.45 * np.tanh(1.5 * x1)
            + 1.95 * np.maximum(0.0, x2 - 0.5)
            + 1.35 * np.sign(x3) * np.log1p(np.abs(x3))
        )
    elif scenario == "s_heavyconf":
        out = (
            0.72 * (x0 * x0 - 1.0)
            - 0.65 * x0
            + 1.15 * x1
            + 0.65 * (x2 * x2 - 1.0)
            + 0.95 * x3
            + 0.55 * (x0 * x3)
        )
    elif scenario == "s_corrunfaith":
        out = (
            -1.15 * x0
            + 1.62 * x1
            + 0.72 * (x2 * x2 - 1.0)
            - 0.62 * x2
            + 0.78 * x3
            + 0.60 * (x3 * x3 - 1.0)
        )
    elif scenario == "s_purecross":
        out = 1.25 * (x0 * x1) + 1.25 * (x2 * x3)
    else:
        raise ValueError(f"Unknown misspec scenario {scenario!r}")
    return out[0] if is_1d else out


def _misspec_params(scenario: str) -> Dict[str, float]:
    if scenario == "s_nonpoly":
        return {"a01": 0.65, "b1": 0.72, "u_sd": 0.85, "u_wt": 0.75, "u_x": 0.0, "rho_u": 1.0, "ey_sd": 0.14}
    if scenario == "s_heavyconf":
        return {"a01": 0.55, "b1": 0.52, "u_sd": 1.00, "u_wt": 1.95, "u_x": 0.58, "rho_u": 0.90, "ey_sd": 0.15}
    if scenario == "s_corrunfaith":
        return {"a01": 0.80, "b1": 0.60, "u_sd": 0.85, "u_wt": 0.78, "u_x": 0.0, "rho_u": 1.0, "ey_sd": 0.14}
    if scenario == "s_purecross":
        return {"a01": 0.0, "b1": 1.0, "u_sd": 0.80, "u_wt": 0.72, "u_x": 0.0, "rho_u": 1.0, "ey_sd": 0.14}
    raise ValueError(scenario)


def _recompute_shortcuts_common(row: np.ndarray, ns: Mapping[str, float], u_cur: float) -> None:
    y = float(row[TARGET_IDX_12])
    row[6] = 0.92 * y + 0.18 * float(row[2]) + ns["eac0"]
    row[7] = 0.88 * y + 0.16 * float(row[4]) + ns["eac1"]
    row[8] = 0.96 * u_cur + ns["ecf0"]
    row[9] = 0.86 * y + 0.42 * float(row[3]) + ns["ecol"]


def _apply_mixed_poison(
    k_poison: int,
    sched: Sequence[str],
    Xb: np.ndarray,
    Xa: np.ndarray,
    f_before: np.ndarray,
    f_after: np.ndarray,
    u_after_arr: np.ndarray,
    noises_list: Sequence[Mapping[str, float]],
    u_wt: float,
) -> Dict[str, Any]:
    if k_poison <= 0:
        return {"poison_mode": "none", "poisoned_parent_idx": [], "poisoned_shortcut_idx": []}

    ix = {v: i for i, v in enumerate(VNAMES_12)}
    n = len(sched)

    def _pick_rr(group: Sequence[str], count: int, use_df: bool) -> List[int]:
        ranked: Dict[str, List[int]] = {}
        for v in group:
            rows = [r for r in range(n) if sched[r] == v]
            if use_df:
                rows.sort(key=lambda r: abs(float(Xa[r, ix[v]])) + abs(float(f_after[r] - f_before[r])), reverse=True)
            else:
                rows.sort(key=lambda r: abs(float(Xa[r, ix[v]] - Xb[r, ix[v]])), reverse=True)
            ranked[v] = rows
        picked: List[int] = []
        ptr = 0
        while len(picked) < count and ptr < 1000:
            v = group[ptr % len(group)]
            if ranked[v]:
                picked.append(ranked[v].pop(0))
            ptr += 1
        return picked

    kp = (k_poison + 1) // 2
    ks = k_poison - kp
    p_idx = _pick_rr(TRUE_PARENTS_12, kp, use_df=True)
    s_idx = _pick_rr(SHORTCUT_VARS_12, ks, use_df=False)

    for r in p_idx:
        ns = noises_list[r]
        ua = float(u_after_arr[r])
        y_pois = float(np.clip(-1.25 * f_after[r] + u_wt * ua + ns["ey"], -5.8, 5.8))
        Xa[r, TARGET_IDX_12] = y_pois
        _recompute_shortcuts_common(Xa[r], ns, ua)
        Xa[r] = np.clip(Xa[r], -6.5, 6.5)

    for r in s_idx:
        ns = noises_list[r]
        ua = float(u_after_arr[r])
        sv = sched[r]
        s_new = float(Xa[r, ix[sv]])
        y_pois = float(np.clip(0.95 * s_new + 0.15 * f_before[r] + 0.35 * ua + ns["ey"], -5.8, 5.8))
        Xa[r, TARGET_IDX_12] = y_pois
        old_sv = float(Xa[r, ix[sv]])
        _recompute_shortcuts_common(Xa[r], ns, ua)
        Xa[r, ix[sv]] = old_sv
        Xa[r] = np.clip(Xa[r], -6.5, 6.5)

    return {
        "poison_mode": "mixed_50_50_parent_and_shortcut",
        "poisoned_parent_idx": sorted(int(i) for i in p_idx),
        "poisoned_shortcut_idx": sorted(int(i) for i in s_idx),
    }


def _gen_state_misspec(scenario: str, z8: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, float]]:
    pr = _misspec_params(scenario)
    u = float(rng.normal(0.0, pr["u_sd"]))
    ey = float(rng.normal(0.0, pr["ey_sd"]))

    if scenario == "s_corrunfaith":
        c4 = _CHOL_4 @ np.asarray([z8[0], z8[1], z8[2], z8[3]], dtype=np.float64)
        x0 = float(np.clip(c4[0], -3.2, 3.2))
        x1_exo = float(z8[1] + rng.normal(0.0, 0.08))
        x1 = float(np.clip(pr["a01"] * x0 + pr["b1"] * x1_exo, -3.4, 3.4))
        x2 = float(np.clip(c4[2], -3.2, 3.2))
        x3 = float(np.clip(c4[3], -3.2, 3.2))
    elif scenario == "s_heavyconf":
        ux = pr["u_x"]
        sx = float(np.sqrt(max(1.0 - ux * ux, 0.05)))
        x0 = float(np.clip(sx * z8[0] + ux * u, -3.3, 3.3))
        x1_exo = float(pr["b1"] * z8[1] + 0.45 * u + rng.normal(0.0, 0.12))
        x1 = float(np.clip(pr["a01"] * x0 + x1_exo, -3.4, 3.4))
        x2 = float(np.clip(sx * z8[2] + ux * u, -3.3, 3.3))
        x3 = float(np.clip(sx * z8[3] + ux * u, -3.3, 3.3))
    elif scenario == "s_purecross":
        x0 = float(z8[0])
        x1_exo = float(z8[1])
        x1 = x1_exo
        x2 = float(z8[2])
        x3 = float(z8[3])
    else:
        x0 = float(z8[0])
        x1_exo = float(pr["b1"] * z8[1] + rng.normal(0.0, 0.12))
        x1 = float(np.clip(pr["a01"] * x0 + x1_exo, -3.4, 3.4))
        x2 = float(z8[2])
        x3 = float(z8[3])

    z0 = float(z8[4])
    d0 = float(z8[6])
    d1_exo = float(-0.36 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + rng.normal(0.0, 0.20))
    d1 = float(0.55 * (z0 * d0) + d1_exo)

    f_val = float(eval_f_misspec(scenario, np.array([x0, x1, x2, x3])))
    y = f_val + pr["u_wt"] * u + ey

    eac0 = float(rng.normal(0.0, 0.24))
    eac1 = float(rng.normal(0.0, 0.26))
    ecf0 = float(rng.normal(0.0, 0.15))
    ecol = float(rng.normal(0.0, 0.24))
    s_ac0 = 0.92 * y + 0.18 * x2 + eac0
    s_ac1 = 0.88 * y + 0.16 * z0 + eac1
    s_cf0 = 0.96 * u + ecf0
    s_col = 0.86 * y + 0.42 * x3 + ecol

    vec = np.clip(
        np.array([x0, x1, x2, x3, z0, y, s_ac0, s_ac1, s_cf0, s_col, d0, d1], dtype=np.float64),
        -6.5, 6.5,
    )
    noises = {
        "u": u, "ey": ey, "x1_exo": x1_exo, "d1_exo": d1_exo,
        "eac0": eac0, "eac1": eac1, "ecf0": ecf0, "ecol": ecol,
    }
    return vec, noises


def _apply_do_misspec(
    scenario: str,
    xb: np.ndarray,
    ns: Mapping[str, float],
    iv: str,
    new_val: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    pr = _misspec_params(scenario)
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    xa = xb.copy()
    rho_u = pr["rho_u"]
    if rho_u < 1.0:
        u_after = float(rho_u * ns["u"] + np.sqrt(1.0 - rho_u * rho_u) * rng.normal(0.0, pr["u_sd"]))
    else:
        u_after = float(ns["u"])

    xa[ix[iv]] = float(new_val)
    if iv == "x0" and pr["a01"] != 0.0:
        xa[1] = float(np.clip(pr["a01"] * xa[0] + ns["x1_exo"], -3.4, 3.4))
    if iv in ("z0", "d0"):
        xa[11] = float(0.55 * (xa[4] * xa[10]) + ns["d1_exo"])

    if iv in TRUE_PARENTS_12 or rho_u < 1.0:
        f_a = float(eval_f_misspec(scenario, xa[:4]))
        xa[TARGET_IDX_12] = f_a + pr["u_wt"] * u_after + ns["ey"]
        old_iv = float(xa[ix[iv]])
        _recompute_shortcuts_common(xa, ns, u_after)
        if iv in SHORTCUT_VARS_12:
            xa[ix[iv]] = old_iv
    elif iv == "z0":
        xa[7] = 0.88 * float(xa[TARGET_IDX_12]) + 0.16 * float(xa[4]) + ns["eac1"]

    return np.clip(xa, -6.5, 6.5), u_after


def build_misspec_instance(scenario: str, seed: int, poison_pct: int = 0) -> Dict[str, Any]:
    if scenario not in MISSPEC_SCENARIOS:
        raise ValueError(f"Unknown misspec scenario {scenario!r}")
    if int(poison_pct) not in MISSPEC_POISONS:
        raise ValueError(f"Misspec poison_pct must be in {MISSPEC_POISONS}, got {poison_pct}")
    k_poison = POISON_K_MAP[int(poison_pct)]

    if scenario in ("s_nonpoly", "s_purecross"):
        tr_pool, te_pool, pool_meta = load_misspec_exogenous_pool("nonpoly")
    elif scenario == "s_heavyconf":
        tr_pool, te_pool, pool_meta = load_misspec_exogenous_pool("heavyconf")
    elif scenario == "s_corrunfaith":
        tr_pool, te_pool, pool_meta = load_binance_pools()
    else:
        raise ValueError(scenario)

    sc_offset = {
        "s_nonpoly": 1710000,
        "s_heavyconf": 1720000,
        "s_corrunfaith": 1730000,
        "s_purecross": 1740000,
    }[scenario]
    pr = _misspec_params(scenario)
    rng = np.random.default_rng(sc_offset + int(seed) * 1009)
    tr_idx = rng.choice(len(tr_pool), size=N_TRAIN_50, replace=False)
    raw_tr = tr_pool[tr_idx]
    mu_tr = raw_tr.mean(axis=0)
    sd_tr = np.maximum(raw_tr.std(axis=0, ddof=0), 1e-6)
    Z_tr = np.clip((raw_tr - mu_tr) / sd_tr, -3.2, 3.2)

    W_whiten: Optional[np.ndarray] = None
    if scenario in ("s_corrunfaith", "s_purecross"):
        cov4 = np.cov(Z_tr[:, :4], rowvar=False) + 1e-4 * np.eye(4)
        L4 = np.linalg.cholesky(cov4)
        W_whiten = np.linalg.inv(L4).T
        Z_tr[:, :4] = np.clip(Z_tr[:, :4] @ W_whiten, -3.2, 3.2)

    sched: List[str] = ["none"] * N_OBS_50
    for v, cnt in DO_COUNTS_12_50.items():
        sched.extend([v] * cnt)
    rng.shuffle(sched)

    Xb = np.zeros((N_TRAIN_50, D_VARS_12), dtype=np.float64)
    Xa = np.zeros((N_TRAIN_50, D_VARS_12), dtype=np.float64)
    f_before = np.zeros(N_TRAIN_50, dtype=np.float64)
    f_after = np.zeros(N_TRAIN_50, dtype=np.float64)
    u_after_arr = np.zeros(N_TRAIN_50, dtype=np.float64)
    noises_list: List[Dict[str, float]] = []
    ix = {v: i for i, v in enumerate(VNAMES_12)}

    for r in range(N_TRAIN_50):
        xb, ns = _gen_state_misspec(scenario, Z_tr[r], rng)
        noises_list.append(ns)
        iv = sched[r]
        if iv == "none":
            xa = xb.copy()
            ua = float(ns["u"])
        else:
            cur = float(xb[ix[iv]])
            sgn = -1.0 if cur >= 0.0 else 1.0
            mag = float(rng.uniform(1.8, 3.0))
            new_v = float(np.clip(cur + sgn * mag, -3.3, 3.3))
            if abs(new_v - cur) < 1.2:
                new_v = float(np.clip(-cur + sgn * 1.5, -3.3, 3.3))
            xa, ua = _apply_do_misspec(scenario, xb, ns, iv, new_v, rng)
        Xb[r] = xb
        Xa[r] = xa
        u_after_arr[r] = ua
        f_before[r] = float(eval_f_misspec(scenario, Xb[r, :4]))
        f_after[r] = float(eval_f_misspec(scenario, Xa[r, :4]))

    pois_meta = _apply_mixed_poison(
        k_poison, sched, Xb, Xa, f_before, f_after, u_after_arr, noises_list, pr["u_wt"]
    )

    rng_te = np.random.default_rng(sc_offset + 500000 + int(seed) * 1301)
    n_te_tot = N_TEST_INV_DIRECT + N_TEST_INV_SIGNFLIP + N_TEST_INV_MULTIHOP + N_TEST_IID
    te_idx = rng_te.choice(len(te_pool), size=n_te_tot, replace=False)
    Z_te = np.clip((te_pool[te_idx] - mu_tr) / sd_tr, -3.2, 3.2)
    if W_whiten is not None:
        Z_te[:, :4] = np.clip(Z_te[:, :4] @ W_whiten, -3.2, 3.2)

    def _draw_inv_x0123(z8: np.ndarray) -> np.ndarray:
        if scenario == "s_corrunfaith":
            c4 = _CHOL_4 @ np.asarray([z8[0], z8[1], z8[2], z8[3]], dtype=np.float64)
            x0 = float(np.clip(c4[0], -3.2, 3.2))
            x1 = float(np.clip(pr["a01"] * x0 + pr["b1"] * (z8[1] * 0.96 + rng_te.normal(0.0, 0.12)), -3.4, 3.4))
            return np.array([x0, x1, float(np.clip(c4[2], -3.2, 3.2)), float(np.clip(c4[3], -3.2, 3.2))], dtype=np.float64)
        if scenario == "s_purecross":
            return np.array([float(z8[0]), float(z8[1]), float(z8[2]), float(z8[3])], dtype=np.float64)
        x0 = float(z8[0])
        x1 = float(np.clip(pr["a01"] * x0 + pr["b1"] * z8[1] + rng_te.normal(0.0, 0.12), -3.4, 3.4))
        return np.array([x0, x1, float(z8[2]), float(z8[3])], dtype=np.float64)

    X_inv_dir = np.zeros((N_TEST_INV_DIRECT, D_VARS_12), dtype=np.float64)
    y_inv_dir = np.zeros(N_TEST_INV_DIRECT, dtype=np.float64)
    for i in range(N_TEST_INV_DIRECT):
        z8 = Z_te[i]
        xvec = _draw_inv_x0123(z8)
        y_s = float(eval_f_misspec(scenario, xvec))
        y_inv_dir[i] = y_s
        y_fake = float(rng_te.normal(0.0, 2.0))
        u_fake = float(rng_te.normal(0.0, pr["u_sd"]))
        s_ac0 = 0.92 * y_fake + 0.18 * xvec[2] + float(rng_te.normal(0.0, 0.24))
        s_ac1 = 0.88 * y_fake + 0.16 * z8[4] + float(rng_te.normal(0.0, 0.26))
        s_cf0 = 0.96 * u_fake + float(rng_te.normal(0.0, 0.15))
        s_col = 0.86 * y_fake + 0.42 * xvec[3] + float(rng_te.normal(0.0, 0.24))
        d1 = 0.55 * (z8[4] * z8[6]) - 0.36 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + float(rng_te.normal(0.0, 0.20))
        X_inv_dir[i] = np.clip([xvec[0], xvec[1], xvec[2], xvec[3], z8[4], y_s, s_ac0, s_ac1, s_cf0, s_col, z8[6], d1], -6.5, 6.5)

    X_inv_sf = np.zeros((N_TEST_INV_SIGNFLIP, D_VARS_12), dtype=np.float64)
    y_inv_sf = np.zeros(N_TEST_INV_SIGNFLIP, dtype=np.float64)
    off = N_TEST_INV_DIRECT
    for i in range(N_TEST_INV_SIGNFLIP):
        z8 = Z_te[off + i]
        xvec = _draw_inv_x0123(z8)
        y_s = float(eval_f_misspec(scenario, xvec))
        y_inv_sf[i] = y_s
        s_ac0 = -0.92 * y_s + 0.16 * xvec[2] + float(rng_te.normal(0.0, 0.85))
        s_ac1 = -0.88 * y_s + 0.16 * z8[4] + float(rng_te.normal(0.0, 0.90))
        s_cf0 = -0.55 * y_s + float(rng_te.normal(0.0, 0.65))
        s_col = -0.86 * y_s + 0.35 * xvec[3] + float(rng_te.normal(0.0, 0.85))
        d1 = 0.55 * (z8[4] * z8[6]) - 0.36 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + float(rng_te.normal(0.0, 0.20))
        X_inv_sf[i] = np.clip([xvec[0], xvec[1], xvec[2], xvec[3], z8[4], y_s, s_ac0, s_ac1, s_cf0, s_col, z8[6], d1], -6.5, 6.5)

    X_inv_mh = np.zeros((N_TEST_INV_MULTIHOP, D_VARS_12), dtype=np.float64)
    y_inv_mh = np.zeros(N_TEST_INV_MULTIHOP, dtype=np.float64)
    off += N_TEST_INV_SIGNFLIP
    for i in range(N_TEST_INV_MULTIHOP):
        z8 = Z_te[off + i]
        xb_te, ns_te = _gen_state_misspec(scenario, z8, rng_te)
        cur0 = float(xb_te[0])
        sgn = -1.0 if cur0 >= 0.0 else 1.0
        x0_new = float(np.clip(cur0 + sgn * float(rng_te.uniform(2.0, 3.0)), -3.3, 3.3))
        if pr["a01"] != 0.0:
            x1_true_after = float(np.clip(pr["a01"] * x0_new + ns_te["x1_exo"], -3.4, 3.4))
        else:
            x1_true_after = float(xb_te[1])
        y_mh = float(eval_f_misspec(scenario, np.array([x0_new, x1_true_after, xb_te[2], xb_te[3]])))
        y_inv_mh[i] = y_mh
        row_q = xb_te.copy()
        row_q[0] = x0_new
        row_q[TARGET_IDX_12] = y_mh
        X_inv_mh[i] = np.clip(row_q, -6.5, 6.5)

    X_iid = np.zeros((N_TEST_IID, D_VARS_12), dtype=np.float64)
    y_iid = np.zeros(N_TEST_IID, dtype=np.float64)
    off += N_TEST_INV_MULTIHOP
    for i in range(N_TEST_IID):
        row, _ = _gen_state_misspec(scenario, Z_te[off + i], rng_te)
        X_iid[i] = row
        y_iid[i] = float(row[TARGET_IDX_12])

    y_tr = Xa[:, TARGET_IDX_12]
    r_tr_sc = {v: round(float(np.corrcoef(Xa[:, ix[v]], y_tr)[0, 1]), 4) for v in SHORTCUT_VARS_12}
    r_sf_sc = {v: round(float(np.corrcoef(X_inv_sf[:, ix[v]], y_inv_sf)[0, 1]), 4) for v in SHORTCUT_VARS_12}
    p_corr = np.corrcoef(Xb[:, :4].T)
    off_diag_p = [float(p_corr[a, b]) for a in range(4) for b in range(a + 1, 4)]
    env_ids = np.asarray([ENV_MAP_12[iv] for iv in sched], dtype=int)
    empty_m = np.zeros((N_TRAIN_50, D_VARS_12), dtype=bool)

    return {
        "part": "part_a",
        "domain": scenario,
        "seed": int(seed),
        "n_train": N_TRAIN_50,
        "n_do": N_DO_50,
        "poison_pct": int(poison_pct),
        "k_poison": int(k_poison),
        "missing_mode": "none",
        "poison_meta": pois_meta,
        "vnames": list(VNAMES_12),
        "pred_names": list(PRED_NAMES_12),
        "pred_indices": list(PRED_INDICES_12),
        "target_name": TARGET_NAME,
        "target_idx": int(TARGET_IDX_12),
        "true_parents": list(TRUE_PARENTS_12),
        "shortcut_vars": list(SHORTCUT_VARS_12),
        "adj": true_adj_misspec(scenario),
        "X_before": np.round(Xb, 5),
        "X_after": np.round(Xa, 5),
        "mask_tr_before": empty_m,
        "mask_tr_after": empty_m,
        "interventions": list(sched),
        "env_ids": env_ids,
        "col_med_tr_before": np.round(np.median(Xb, axis=0), 5),
        "col_med_tr": np.round(np.median(Xa, axis=0), 5),
        "X_tr_pred": np.round(Xa[:, list(PRED_INDICES_12)], 5),
        "y_tr": np.round(y_tr, 5),
        "X_inv_dir_full": np.round(X_inv_dir, 5),
        "X_inv_dir_pred": np.round(X_inv_dir[:, list(PRED_INDICES_12)], 5),
        "mask_inv_dir": np.zeros_like(X_inv_dir, dtype=bool),
        "y_inv_dir": np.round(y_inv_dir, 5),
        "X_inv_sf_full": np.round(X_inv_sf, 5),
        "X_inv_sf_pred": np.round(X_inv_sf[:, list(PRED_INDICES_12)], 5),
        "mask_inv_sf": np.zeros_like(X_inv_sf, dtype=bool),
        "y_inv_sf": np.round(y_inv_sf, 5),
        "X_inv_mh_full": np.round(X_inv_mh, 5),
        "X_inv_mh_pred": np.round(X_inv_mh[:, list(PRED_INDICES_12)], 5),
        "mask_inv_mh": np.zeros_like(X_inv_mh, dtype=bool),
        "y_inv_mh": np.round(y_inv_mh, 5),
        "X_iid_full": np.round(X_iid, 5),
        "X_iid_pred": np.round(X_iid[:, list(PRED_INDICES_12)], 5),
        "mask_iid": np.zeros_like(X_iid, dtype=bool),
        "y_iid": np.round(y_iid, 5),
        "shortcut_corr_tr": r_tr_sc,
        "shortcut_corr_sf": r_sf_sc,
        "mean_parent_offdiag_corr": round(float(np.mean(off_diag_p)), 4),
        "pool_meta": pool_meta,
    }


# ---------------------------------------------------------------------------
# Study 1B: Active-Decision Downstream SLA Actuation (3 Domains x {0, 20, 35}%)
# ---------------------------------------------------------------------------

def eval_f_active(domain: str, x0123: np.ndarray) -> np.ndarray:
    arr = np.asarray(x0123, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    x0, x1, x2, x3 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    if domain == "t1_binance":
        out = (
            -0.65 * x0
            + 0.36 * (x0 * x0 - 1.0)
            + 1.22 * x1
            + 0.48 * (x2 * x2 - 1.0)
            - 1.22 * x3
            + 0.40 * (x1 * x2)
        )
    elif domain == "t2_cloud_autoscale":
        out = (
            0.44 * (x0 * x0 - 1.0)
            + 1.18 * x1
            + 0.48 * (x2 * x2 - 1.0)
            + 1.18 * x3
            + 0.40 * (x0 * x2)
            - 0.35 * (x1 * x3)
        )
    elif domain == "t3_llm_serving":
        out = (
            1.05 * x0
            + 0.46 * (x1 * x1 - 1.0)
            - 1.22 * x2
            + 0.48 * (x3 * x3 - 1.0)
            + 0.38 * (x0 * x3)
            - 0.36 * (x1 * x2)
        )
    else:
        raise ValueError(f"Unknown active domain {domain!r}")
    return out[0] if is_1d else out


def _active_params(domain: str) -> Dict[str, float]:
    if domain == "t1_binance":
        return {"a01": 0.60, "b1": 0.75, "u_sd": 0.84, "u_wt": 0.80, "ey_sd": 0.14}
    if domain == "t2_cloud_autoscale":
        return {"a01": 0.62, "b1": 0.74, "u_sd": 0.82, "u_wt": 0.78, "ey_sd": 0.14}
    if domain == "t3_llm_serving":
        return {"a01": 0.64, "b1": 0.72, "u_sd": 0.80, "u_wt": 0.76, "ey_sd": 0.14}
    raise ValueError(domain)


def _gen_state_active(domain: str, z8: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, Dict[str, float]]:
    pr = _active_params(domain)
    u = float(rng.normal(0.0, pr["u_sd"]))
    x0 = float(z8[0])
    x1_exo = float(pr["b1"] * z8[1] + rng.normal(0.0, 0.12))
    x1 = float(np.clip(pr["a01"] * x0 + x1_exo, -3.4, 3.4))
    x2 = float(z8[2])
    x3 = float(z8[3])
    z0 = float(z8[4])
    d0 = float(z8[6])
    ey = float(rng.normal(0.0, pr["ey_sd"]))
    d1_exo = float(-0.36 * (z8[5] * z8[5] - 1.0) + 0.32 * z8[7] + rng.normal(0.0, 0.20))
    d1 = float(0.55 * (z0 * d0) + d1_exo)
    y = float(eval_f_active(domain, np.array([x0, x1, x2, x3]))) + pr["u_wt"] * u + ey

    eac0 = float(rng.normal(0.0, 0.24))
    eac1 = float(rng.normal(0.0, 0.26))
    ecf0 = float(rng.normal(0.0, 0.15))
    ecol = float(rng.normal(0.0, 0.24))
    s_ac0 = 0.92 * y + 0.18 * x2 + eac0
    s_ac1 = 0.88 * y + 0.16 * z0 + eac1
    s_cf0 = 0.96 * u + ecf0
    s_col = 0.86 * y + 0.42 * x3 + ecol

    vec = np.clip(
        np.array([x0, x1, x2, x3, z0, y, s_ac0, s_ac1, s_cf0, s_col, d0, d1], dtype=np.float64),
        -6.5, 6.5,
    )
    noises = {
        "u": u, "ey": ey, "x1_exo": x1_exo, "d1_exo": d1_exo,
        "eac0": eac0, "eac1": eac1, "ecf0": ecf0, "ecol": ecol,
    }
    return vec, noises


def _apply_do_active(domain: str, xb: np.ndarray, ns: Mapping[str, float], iv: str, new_val: float) -> np.ndarray:
    pr = _active_params(domain)
    ix = {v: i for i, v in enumerate(VNAMES_12)}
    xa = xb.copy()
    xa[ix[iv]] = float(new_val)
    if iv == "x0":
        xa[1] = float(np.clip(pr["a01"] * xa[0] + ns["x1_exo"], -3.4, 3.4))
    if iv in ("z0", "d0"):
        xa[11] = float(0.55 * (xa[4] * xa[10]) + ns["d1_exo"])
    if iv in TRUE_PARENTS_12:
        f_a = float(eval_f_active(domain, xa[:4]))
        xa[TARGET_IDX_12] = f_a + pr["u_wt"] * ns["u"] + ns["ey"]
        _recompute_shortcuts_common(xa, ns, ns["u"])
    elif iv == "z0":
        xa[7] = 0.88 * float(xa[TARGET_IDX_12]) + 0.16 * float(xa[4]) + ns["eac1"]
    return np.clip(xa, -6.5, 6.5)


def build_active_instance(domain: str, seed: int, poison_pct: int = 0) -> Dict[str, Any]:
    if domain not in ACTIVE_DOMAINS:
        raise ValueError(f"Unknown active domain {domain!r}")
    if int(poison_pct) not in ACTIVE_POISONS:
        raise ValueError(f"Unsupported active poison_pct {poison_pct}")
    k_poison = POISON_K_MAP[int(poison_pct)]

    if domain == "t1_binance":
        tr_pool, te_pool, pool_meta = load_binance_pools()
        dom_offset = 1950000
    elif domain == "t2_cloud_autoscale":
        tr_pool, te_pool, pool_meta = load_cloud_autoscale_pools()
        dom_offset = 1960000
    else:
        tr_pool, te_pool, pool_meta = load_llm_serving_pools()
        dom_offset = 1970000

    pr = _active_params(domain)
    rng = np.random.default_rng(dom_offset + int(seed) * 1009)
    tr_idx = rng.choice(len(tr_pool), size=N_TRAIN_50, replace=False)
    raw_tr = tr_pool[tr_idx]
    mu_tr = raw_tr.mean(axis=0)
    sd_tr = np.maximum(raw_tr.std(axis=0, ddof=0), 1e-6)
    Z_tr = np.clip((raw_tr - mu_tr) / sd_tr, -3.2, 3.2)

    sched: List[str] = ["none"] * N_OBS_50
    for v, cnt in DO_COUNTS_12_50.items():
        sched.extend([v] * cnt)
    rng.shuffle(sched)

    Xb = np.zeros((N_TRAIN_50, D_VARS_12), dtype=np.float64)
    Xa = np.zeros((N_TRAIN_50, D_VARS_12), dtype=np.float64)
    f_before = np.zeros(N_TRAIN_50, dtype=np.float64)
    f_after = np.zeros(N_TRAIN_50, dtype=np.float64)
    u_arr = np.zeros(N_TRAIN_50, dtype=np.float64)
    noises_list: List[Dict[str, float]] = []
    ix = {v: i for i, v in enumerate(VNAMES_12)}

    for r in range(N_TRAIN_50):
        xb, ns = _gen_state_active(domain, Z_tr[r], rng)
        noises_list.append(ns)
        iv = sched[r]
        if iv == "none":
            xa = xb.copy()
        else:
            cur = float(xb[ix[iv]])
            sgn = -1.0 if cur >= 0.0 else 1.0
            mag = float(rng.uniform(1.8, 3.0))
            new_v = float(np.clip(cur + sgn * mag, -3.3, 3.3))
            if abs(new_v - cur) < 1.2:
                new_v = float(np.clip(-cur + sgn * 1.5, -3.3, 3.3))
            xa = _apply_do_active(domain, xb, ns, iv, new_v)
        Xb[r] = xb
        Xa[r] = xa
        u_arr[r] = float(ns["u"])
        f_before[r] = float(eval_f_active(domain, Xb[r, :4]))
        f_after[r] = float(eval_f_active(domain, Xa[r, :4]))

    pois_meta = _apply_mixed_poison(
        k_poison, sched, Xb, Xa, f_before, f_after, u_arr, noises_list, pr["u_wt"]
    )

    rng_inc = np.random.default_rng(dom_offset + 600000 + int(seed) * 1301)
    te_idx = rng_inc.choice(len(te_pool), size=PART_B_T_INCIDENTS, replace=False)
    Z_inc = np.clip((te_pool[te_idx] - mu_tr) / sd_tr, -3.2, 3.2)

    X_base_full = np.zeros((PART_B_T_INCIDENTS, D_VARS_12), dtype=np.float64)
    X_cand_full = np.zeros((PART_B_T_INCIDENTS, PART_B_K_ARMS, D_VARS_12), dtype=np.float64)
    cand_values = np.zeros((PART_B_T_INCIDENTS, PART_B_K_ARMS), dtype=np.float64)
    true_y_cf = np.zeros((PART_B_T_INCIDENTS, PART_B_K_ARMS), dtype=np.float64)
    true_utility_usd = np.zeros((PART_B_T_INCIDENTS, PART_B_K_ARMS), dtype=np.float64)
    opt_arm = np.zeros(PART_B_T_INCIDENTS, dtype=int)
    tie_orders = np.zeros((PART_B_T_INCIDENTS, PART_B_K_ARMS), dtype=int)

    for t in range(PART_B_T_INCIDENTS):
        xb_t, ns_t = _gen_state_active(domain, Z_inc[t], rng_inc)
        X_base_full[t] = xb_t
        y0 = float(eval_f_active(domain, xb_t[:4]))

        for k in range(4):
            v_lo = float(rng_inc.uniform(-2.6, -1.6))
            v_hi = float(rng_inc.uniform(1.6, 2.6))
            v_k = v_hi if rng_inc.random() < 0.5 else v_lo
            cand_values[t, k] = v_k

            xc = xb_t.copy()
            xc[k] = v_k
            X_cand_full[t, k] = np.clip(xc, -6.5, 6.5)

            x_true_after = xb_t[:4].copy()
            x_true_after[k] = v_k
            if k == 0:
                x_true_after[1] = float(np.clip(pr["a01"] * v_k + ns_t["x1_exo"], -3.4, 3.4))
            y_cf = float(eval_f_active(domain, x_true_after))
            true_y_cf[t, k] = y_cf
            true_utility_usd[t, k] = PART_B_USD_PER_Y * (y_cf - y0)

        if float(np.max(true_utility_usd[t, :4])) < 500.0:
            best_k, best_v, best_u, best_ycf = 0, 2.4, -1e9, y0
            for k in range(4):
                for v_try in (-2.5, 2.5):
                    x_try = xb_t[:4].copy()
                    x_try[k] = v_try
                    if k == 0:
                        x_try[1] = float(np.clip(pr["a01"] * v_try + ns_t["x1_exo"], -3.4, 3.4))
                    y_try = float(eval_f_active(domain, x_try))
                    u_try = PART_B_USD_PER_Y * (y_try - y0)
                    if u_try > best_u:
                        best_k, best_v, best_u, best_ycf = k, v_try, u_try, y_try
            cand_values[t, best_k] = best_v
            xc = xb_t.copy()
            xc[best_k] = best_v
            X_cand_full[t, best_k] = np.clip(xc, -6.5, 6.5)
            true_y_cf[t, best_k] = best_ycf
            true_utility_usd[t, best_k] = best_u

        for k in range(4, PART_B_K_ARMS):
            vn = PART_B_CANDIDATE_VARS[k]
            v_decoy = float(rng_inc.uniform(2.5, 3.1))
            cand_values[t, k] = v_decoy
            xc = xb_t.copy()
            xc[ix[vn]] = v_decoy
            X_cand_full[t, k] = np.clip(xc, -6.5, 6.5)
            true_y_cf[t, k] = y0
            true_utility_usd[t, k] = PART_B_TRAP_PENALTY_USD

        opt_arm[t] = int(np.argmax(true_utility_usd[t]))
        tie_orders[t] = rng_inc.permutation(PART_B_K_ARMS)

    y_tr = Xa[:, TARGET_IDX_12]
    r_tr_sc = {v: round(float(np.corrcoef(Xa[:, ix[v]], y_tr)[0, 1]), 4) for v in SHORTCUT_VARS_12}
    env_ids = np.asarray([ENV_MAP_12[iv] for iv in sched], dtype=int)
    empty_m = np.zeros((N_TRAIN_50, D_VARS_12), dtype=bool)

    return {
        "part": "part_b",
        "domain": domain,
        "seed": int(seed),
        "n_train": N_TRAIN_50,
        "n_do": N_DO_50,
        "poison_pct": int(poison_pct),
        "k_poison": int(k_poison),
        "missing_mode": "none",
        "poison_meta": pois_meta,
        "vnames": list(VNAMES_12),
        "pred_names": list(PRED_NAMES_12),
        "pred_indices": list(PRED_INDICES_12),
        "target_name": TARGET_NAME,
        "target_idx": int(TARGET_IDX_12),
        "true_parents": list(TRUE_PARENTS_12),
        "shortcut_vars": list(SHORTCUT_VARS_12),
        "candidate_vars": list(PART_B_CANDIDATE_VARS),
        "adj": true_adjacency_passive(domain),
        "X_before": np.round(Xb, 5),
        "X_after": np.round(Xa, 5),
        "mask_tr_before": empty_m,
        "mask_tr_after": empty_m,
        "interventions": list(sched),
        "env_ids": env_ids,
        "col_med_tr_before": np.round(np.median(Xb, axis=0), 5),
        "col_med_tr": np.round(np.median(Xa, axis=0), 5),
        "X_tr_pred": np.round(Xa[:, list(PRED_INDICES_12)], 5),
        "y_tr": np.round(y_tr, 5),
        "X_base_full": np.round(X_base_full, 5),
        "X_cand_full": np.round(X_cand_full, 5),
        "X_cand_pred": np.round(X_cand_full[:, :, list(PRED_INDICES_12)], 5),
        "cand_values": np.round(cand_values, 5),
        "true_y_cf": np.round(true_y_cf, 5),
        "true_utility_usd": np.round(true_utility_usd, 4),
        "opt_arm": opt_arm,
        "tie_orders": tie_orders,
        "shortcut_corr_tr": r_tr_sc,
        "pool_meta": pool_meta,
    }


# ---------------------------------------------------------------------------
# Metrics, Server Domain Specs & Exact Server Causal Graph Evaluation
# ---------------------------------------------------------------------------

def reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err * err)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err * err))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    corr = float(np.corrcoef(yt, yp)[0, 1]) if (np.std(yt) > 1e-12 and np.std(yp) > 1e-12) else 0.0
    return {
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "r2": round(r2, 6),
        "pearson_r": round(corr, 6),
    }


def dag_and_parent_metrics(
    A_true: np.ndarray,
    A_hat: np.ndarray,
    vnames: Sequence[str],
    target_idx: int,
    shortcut_vars: Sequence[str],
) -> Dict[str, Any]:
    At = (np.asarray(A_true) != 0).astype(int)
    Ah = (np.asarray(A_hat) != 0).astype(int)
    np.fill_diagonal(At, 0)
    np.fill_diagonal(Ah, 0)
    tp = int(((At == 1) & (Ah == 1)).sum())
    fp = int(((At == 0) & (Ah == 1)).sum())
    fn = int(((At == 1) & (Ah == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    shd = int(fp + fn)

    pt = set(int(i) for i in range(At.shape[0]) if At[i, target_idx] == 1)
    ph = set(int(i) for i in range(Ah.shape[0]) if Ah[i, target_idx] == 1)
    ptp = len(pt & ph)
    pfp = len(ph - pt)
    pfn = len(pt - ph)
    pp = ptp / len(ph) if ph else 0.0
    pr = ptp / len(pt) if pt else 0.0
    pf1 = 2 * pp * pr / (pp + pr) if (pp + pr) > 0 else 0.0
    vlist = list(vnames)
    sc_ix = {vlist.index(v) for v in shortcut_vars if v in vlist}
    return {
        "dag_tp": tp, "dag_fp": fp, "dag_fn": fn,
        "dag_precision": round(prec, 6),
        "dag_recall": round(rec, 6),
        "dag_f1": round(f1, 6),
        "dag_shd": shd,
        "parent_tp": ptp, "parent_fp": pfp, "parent_fn": pfn,
        "parent_precision": round(pp, 6),
        "parent_recall": round(pr, 6),
        "parent_f1": round(pf1, 6),
        "parent_exact": bool(ph == pt),
        "shortcut_fp_count": int(len(ph & sc_ix)),
        "x0_to_x1_found": bool(("x0" in vlist and "x1" in vlist) and Ah[vlist.index("x0"), vlist.index("x1")] == 1),
        "selected_parents": sorted(vlist[i] for i in ph),
    }


def make_transition_domain_spec(
    *,
    vnames: Sequence[str],
    pred_names: Sequence[str],
    mode_tag: str,
    numeric_model: str = "kernel",
    distance_weighting: str = "uniform",
    numeric_ridge: float = 0.01,
    bandwidth: float = 0.55,
    numeric_scaling: str = "minmax",
    max_samples: int = 128,
    causal_enabled: bool = True,
    polynomial_degree: int = 2,
    complexity_penalty: float = DEFAULT_CP,
    minimum_effect: float = 0.05,
    minimum_change_fraction: float = DEFAULT_MCF,
) -> Dict[str, Any]:
    # neg_y_after: negated target for upper-tail scoring
    neg_var = f"neg_{TARGET_NAME}"
    signals = (
        [f"{v}_before" for v in vnames]
        + [f"{v}_after" for v in vnames]
        + [f"{neg_var}_after", "intervention"]
    )
    in_paths = [f"values.{v}_after" for v in pred_names]
    tgt_p = f"values.{TARGET_NAME}_after"
    neg_p = f"values.{neg_var}_after"

    wire_nm = WIRE_KERNEL_ENUM if numeric_model == "kernel" else str(numeric_model)
    trans: Dict[str, Any] = {
        "enabled": True,
        "execution_mode": "transition_only",
        "event_types": ["step"],
        "input_paths": in_paths,
        "targets": [
            {"path": tgt_p, "type": "number"},
            {"path": neg_p, "type": "number"},
        ],
        "max_samples": int(max_samples),
        "required_support": 2,
        "numeric_model": wire_nm,
        "numeric_ridge": float(numeric_ridge),
        "distance_weighting": str(distance_weighting),
        "futures": {
            "enabled": True,
            "conditioning": "kernel",
            "numeric_scaling": str(numeric_scaling),
            "numeric_transport": "none",
            "transport_ood_behavior": "clamp",
            "bandwidth": float(bandwidth),
            "max_support": int(max_samples),
            "max_branches": int(max_samples),
        },
    }
    if causal_enabled:
        trans["causal_graph"] = {
            "enabled": True,
            "event_types": ["step"],
            "intervention_path": "values.intervention",
            "polynomial_degree": int(polynomial_degree),
            "max_parents": 6,
            "complexity_penalty": float(complexity_penalty),
            "minimum_effect": float(minimum_effect),
            "minimum_change_fraction": float(minimum_change_fraction),
            "variables": [
                {"name": v, "before_path": f"values.{v}_before", "after_path": f"values.{v}_after"}
                for v in vnames
            ],
        }
    return {
        "description": f"Causal graph discovery d={len(vnames)} ({mode_tag}).",
        "schema": {
            "event_types": ["step"],
            "relations": ["dynamics"],
            "entities": ["sys"],
            "signals": signals,
        },
        "learning": {
            "enabled": False,
            "posterior": {"plasticity": {"enabled": False}},
            "transition": trans,
        },
    }


def make_cg_domain_spec(
    *,
    mode_tag: str,
    polynomial_degree: int = 2,
    complexity_penalty: float = ROBUST_CP,
    minimum_change_fraction: float = ROBUST_MCF,
) -> Dict[str, Any]:
    return make_transition_domain_spec(
        vnames=VNAMES_12,
        pred_names=PRED_NAMES_12,
        mode_tag=mode_tag,
        numeric_model="kernel",
        distance_weighting="uniform",
        numeric_scaling="minmax",
        max_samples=128,
        causal_enabled=True,
        polynomial_degree=int(polynomial_degree),
        complexity_penalty=float(complexity_penalty),
        minimum_change_fraction=float(minimum_change_fraction),
    )


def make_value_host_spec(desc: str) -> Dict[str, Any]:
    return {
        "description": desc,
        "schema": {
            "event_types": ["obs"],
            "relations": ["score"],
            "entities": ["node"],
            "signals": ["x"],
        },
        "hypotheses": [{"name": "h_reg", "relation": "score", "policy": "reg", "weight": 1.0}],
        "learning": {"enabled": False, "posterior": {"plasticity": {"enabled": False}}},
    }


def scale_y_to_01(y: np.ndarray) -> np.ndarray:
    return np.clip((np.asarray(y, dtype=np.float64) - VALUE_Y_LO) / VALUE_Y_SPAN, 0.0, 1.0)


def invert_y_from_01(p01: np.ndarray) -> np.ndarray:
    return np.asarray(p01, dtype=np.float64) * VALUE_Y_SPAN + VALUE_Y_LO


def _eval_single_server_eq(
    eq: Mapping[str, Any],
    X_full: np.ndarray,
    vmap: Mapping[str, int],
    default_deg: int,
) -> Tuple[np.ndarray, str]:
    pars = [str(p) for p in (eq.get("parents") or [])]
    eq_deg = int(eq.get("degree", default_deg))
    coef = np.asarray([float(c) for c in eq["coefficients"]], dtype=np.float64)
    k = len(pars)
    n = X_full.shape[0]
    if not np.all(np.isfinite(coef)):
        raise ValueError("non_finite_coefficients")
    if k == 0 and len(coef) == 1:
        return np.full(n, coef[0], dtype=np.float64), "intercept_only"
    p_idx = [vmap[p] for p in pars]
    P = X_full[:, p_idx]
    if eq_deg == 1 and len(coef) == k + 1:
        return np.column_stack([np.ones(n), P]) @ coef, "linear_1_plus_k"
    if eq_deg == 2 and len(coef) == 2 * k + 1:
        return np.column_stack([np.ones(n), P, P * P]) @ coef, "additive_deg2_2k_plus_1"
    if eq_deg == 2 and len(coef) == (k + 1) * (k + 2) // 2:
        cols = [np.ones(n), P]
        for a in range(k):
            for b in range(a, k):
                cols.append((P[:, a] * P[:, b])[:, None])
        return np.column_stack(cols) @ coef, "full_deg2"
    raise ValueError(f"Unexpected causal_graph coef len={len(coef)} for deg={eq_deg}, k={k}, parents={pars}")


def _impute_with_train_med(X_full: np.ndarray, mask: np.ndarray, col_med: np.ndarray) -> np.ndarray:
    if mask is None or not np.any(mask):
        return X_full
    out = X_full.copy()
    rr, cc = np.where(mask)
    out[rr, cc] = col_med[cc]
    return out


def eval_exact_server_causal_graph(
    cg: Mapping[str, Any],
    ds: Mapping[str, Any],
    degree: int,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Evaluate exact unmodified server POST /explain causal equations."""
    vnames = list(ds["vnames"])
    vmap = {v: i for i, v in enumerate(vnames)}
    edges = list(cg.get("edges") or [])
    eqs = list(cg.get("equations") or [])
    A_hat = np.zeros((len(vnames), len(vnames)), dtype=int)
    for e in edges:
        fr, to = str(e.get("from", "")), str(e.get("to", ""))
        if fr in vmap and to in vmap and fr != to:
            A_hat[vmap[fr], vmap[to]] = 1
    d_met = dag_and_parent_metrics(ds["adj"], A_hat, vnames, int(ds["target_idx"]), ds["shortcut_vars"])

    eq_map = {str(eq.get("target", "")): eq for eq in eqs if isinstance(eq, Mapping)}
    eq_y = eq_map.get(TARGET_NAME)
    if dry_run or eq_y is None or not isinstance(eq_y.get("coefficients"), list) or len(eq_y["coefficients"]) == 0:
        return {
            "dry_run": bool(dry_run),
            "cg_status": str(cg.get("status") or ("dry_run" if dry_run else "missing")),
            "cg_n_edges": len(edges),
            "cg_n_equations": len(eqs),
            "used_server_eq": False,
            "abstained": True,
            "dag": d_met,
            "eq_parents": [],
            "eq_degree": None,
            "eq_sample_count": eq_y.get("sample_count") if isinstance(eq_y, Mapping) else None,
            "inv_dir": None,
            "inv_sf": None,
            "inv_mh": None,
            "iid": None,
        }

    med = ds["col_med_tr"]
    X_dir = _impute_with_train_med(ds["X_inv_dir_full"], ds["mask_inv_dir"], med)
    X_sf = _impute_with_train_med(ds["X_inv_sf_full"], ds["mask_inv_sf"], med)
    X_iid = _impute_with_train_med(ds["X_iid_full"], ds["mask_iid"], med)

    try:
        yhat_dir, layout = _eval_single_server_eq(eq_y, X_dir, vmap, degree)
        yhat_sf, _ = _eval_single_server_eq(eq_y, X_sf, vmap, degree)
        yhat_iid, _ = _eval_single_server_eq(eq_y, X_iid, vmap, degree)
    except ValueError as exc:
        return {
            "dry_run": False,
            "cg_status": f"eval_error:{exc}",
            "cg_n_edges": len(edges),
            "cg_n_equations": len(eqs),
            "used_server_eq": False,
            "abstained": True,
            "dag": d_met,
            "eq_parents": [str(p) for p in (eq_y.get("parents") or [])],
            "eq_degree": int(eq_y.get("degree", degree)),
            "eq_sample_count": eq_y.get("sample_count"),
            "inv_dir": None,
            "inv_sf": None,
            "inv_mh": None,
            "iid": None,
        }

    out: Dict[str, Any] = {
        "dry_run": False,
        "cg_status": str(cg.get("status") or "ready"),
        "cg_n_edges": len(edges),
        "cg_n_equations": len(eqs),
        "used_server_eq": True,
        "abstained": False,
        "term_layout": layout,
        "dag": d_met,
        "eq_parents": [str(p) for p in (eq_y.get("parents") or [])],
        "eq_degree": int(eq_y.get("degree", degree)),
        "eq_coef_len": int(len(eq_y["coefficients"])),
        "eq_sample_count": eq_y.get("sample_count"),
        "eq_objective": round(float(eq_y["objective"]), 6) if eq_y.get("objective") is not None else None,
        "inv_dir": reg_metrics(ds["y_inv_dir"], yhat_dir),
        "inv_sf": reg_metrics(ds["y_inv_sf"], yhat_sf),
        "iid": reg_metrics(ds["y_iid"], yhat_iid),
        "shortcut_gap_dir": round(reg_metrics(ds["y_inv_dir"], yhat_dir)["rmse"] - reg_metrics(ds["y_iid"], yhat_iid)["rmse"], 6),
        "shortcut_gap_sf": round(reg_metrics(ds["y_inv_sf"], yhat_sf)["rmse"] - reg_metrics(ds["y_iid"], yhat_iid)["rmse"], 6),
    }

    if "X_inv_mh_full" in ds:
        X_mh = _impute_with_train_med(ds["X_inv_mh_full"], ds["mask_inv_mh"], med).copy()
        eq_x1 = eq_map.get("x1")
        propagated_x1 = False
        if (
            eq_x1 is not None
            and isinstance(eq_x1.get("coefficients"), list)
            and len(eq_x1["coefficients"]) > 0
            and "x0" in [str(p) for p in (eq_x1.get("parents") or [])]
        ):
            try:
                x1_hat, _ = _eval_single_server_eq(eq_x1, X_mh, vmap, degree)
                if np.all(np.isfinite(x1_hat)):
                    X_mh_prop = X_mh.copy()
                    X_mh_prop[:, vmap["x1"]] = np.clip(x1_hat, -4.5, 4.5)
                    yhat_mh_prop, _ = _eval_single_server_eq(eq_y, X_mh_prop, vmap, degree)
                    out["inv_mh"] = reg_metrics(ds["y_inv_mh"], yhat_mh_prop)
                    propagated_x1 = True
            except ValueError:
                pass
        yhat_mh_direct, _ = _eval_single_server_eq(eq_y, X_mh, vmap, degree)
        out["inv_mh_no_prop"] = reg_metrics(ds["y_inv_mh"], yhat_mh_direct)
        if not propagated_x1:
            out["inv_mh"] = out["inv_mh_no_prop"]
        out["mh_propagated_x1"] = propagated_x1
    return out


def select_arms_fair(scores_tk: np.ndarray, tie_orders: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Select argmax_k per incident with deterministic random tie-breaking."""
    arr = np.asarray(scores_tk, dtype=np.float64)
    T, K = arr.shape
    chosen = np.zeros(T, dtype=int)
    for t in range(T):
        row = arr[t]
        mx = float(np.max(row))
        tied = [int(k) for k in range(K) if np.isfinite(row[k]) and (mx - float(row[k])) <= tol]
        if not tied:
            chosen[t] = int(tie_orders[t, 0])
        elif len(tied) == 1:
            chosen[t] = tied[0]
        else:
            tset = set(tied)
            for cand in tie_orders[t]:
                if int(cand) in tset:
                    chosen[t] = int(cand)
                    break
    return chosen


def eval_part_b_decisions(scores_tk: np.ndarray, ds: Mapping[str, Any]) -> Dict[str, Any]:
    """Score Top-1 causal accuracy, shortcut trap pull rate, simple regret (USD), and cumulative utility."""
    chosen = select_arms_fair(scores_tk, ds["tie_orders"])
    opt = np.asarray(ds["opt_arm"], dtype=int)
    util = np.asarray(ds["true_utility_usd"], dtype=np.float64)
    T = len(opt)
    u_star = util[np.arange(T), opt]
    u_got = util[np.arange(T), chosen]
    regret = np.maximum(0.0, u_star - u_got)

    return {
        "top1_causal_acc": round(float(np.mean(chosen == opt)), 6),
        "shortcut_trap_rate": round(float(np.mean(chosen >= 4)), 6),
        "simple_regret_usd": round(float(np.mean(regret)), 4),
        "cum_incident_loss_usd": round(float(np.sum(regret)), 4),
        "cum_utility_usd": round(float(np.sum(u_got)), 4),
        "n_incidents": int(T),
        "n_traps_pulled": int(np.sum(chosen >= 4)),
        "n_top1_hits": int(np.sum(chosen == opt)),
    }


def eval_exact_server_cg_part_b(
    cg: Mapping[str, Any],
    ds: Mapping[str, Any],
    degree: int,
    *,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Evaluate exact unmodified server POST /explain causal equations on K=8 candidate levers."""
    vnames = list(ds["vnames"])
    vmap = {v: i for i, v in enumerate(vnames)}
    edges = list(cg.get("edges") or [])
    eqs = list(cg.get("equations") or [])
    A_hat = np.zeros((len(vnames), len(vnames)), dtype=int)
    for e in edges:
        fr, to = str(e.get("from", "")), str(e.get("to", ""))
        if fr in vmap and to in vmap and fr != to:
            A_hat[vmap[fr], vmap[to]] = 1
    d_met = dag_and_parent_metrics(ds["adj"], A_hat, vnames, int(ds["target_idx"]), ds["shortcut_vars"])

    eq_map = {str(eq.get("target", "")): eq for eq in eqs if isinstance(eq, Mapping)}
    eq_y = eq_map.get(TARGET_NAME)
    if dry_run or eq_y is None or not isinstance(eq_y.get("coefficients"), list) or len(eq_y["coefficients"]) == 0:
        return {
            "dry_run": bool(dry_run),
            "cg_status": str(cg.get("status") or ("dry_run" if dry_run else "missing")),
            "cg_n_edges": len(edges),
            "cg_n_equations": len(eqs),
            "used_server_eq": False,
            "abstained": True,
            "dag": d_met,
            "eq_parents": [],
            "eq_sample_count": eq_y.get("sample_count") if isinstance(eq_y, Mapping) else None,
            "decision": None,
        }

    X_cand = np.asarray(ds["X_cand_full"], dtype=np.float64).copy()
    T, K, D = X_cand.shape
    eq_x1 = eq_map.get("x1")
    propagated_x1 = False
    if (
        eq_x1 is not None
        and isinstance(eq_x1.get("coefficients"), list)
        and len(eq_x1["coefficients"]) > 0
        and "x0" in [str(p) for p in (eq_x1.get("parents") or [])]
    ):
        try:
            x1_hat, _ = _eval_single_server_eq(eq_x1, X_cand[:, 0, :], vmap, degree)
            if np.all(np.isfinite(x1_hat)):
                X_cand[:, 0, vmap["x1"]] = np.clip(x1_hat, -4.5, 4.5)
                propagated_x1 = True
        except ValueError:
            pass

    flat = X_cand.reshape(T * K, D)
    try:
        yhat_flat, layout = _eval_single_server_eq(eq_y, flat, vmap, degree)
    except ValueError as exc:
        return {
            "dry_run": False,
            "cg_status": f"eval_error:{exc}",
            "cg_n_edges": len(edges),
            "cg_n_equations": len(eqs),
            "used_server_eq": False,
            "abstained": True,
            "dag": d_met,
            "eq_parents": [str(p) for p in (eq_y.get("parents") or [])],
            "eq_sample_count": eq_y.get("sample_count"),
            "decision": None,
        }

    dec = eval_part_b_decisions(yhat_flat.reshape(T, K), ds)
    return {
        "dry_run": False,
        "cg_status": str(cg.get("status") or "ready"),
        "cg_n_edges": len(edges),
        "cg_n_equations": len(eqs),
        "used_server_eq": True,
        "abstained": False,
        "term_layout": layout,
        "propagated_x1": propagated_x1,
        "dag": d_met,
        "eq_parents": [str(p) for p in (eq_y.get("parents") or [])],
        "eq_degree": int(eq_y.get("degree", degree)),
        "eq_coef_len": int(len(eq_y["coefficients"])),
        "eq_sample_count": eq_y.get("sample_count"),
        "decision": dec,
    }


def run_confounding_precheck() -> Dict[str, Any]:
    report: Dict[str, Any] = {"passive": {}, "misspec": {}, "active": {}}
    for dom in PASSIVE_DOMAINS:
        r_tr = {v: [] for v in SHORTCUT_VARS_12}
        r_sf = {v: [] for v in SHORTCUT_VARS_12}
        for s in SEEDS_10:
            ds = build_passive_instance(dom, s, poison_pct=0)
            for v in SHORTCUT_VARS_12:
                r_tr[v].append(ds["shortcut_corr_tr"][v])
                r_sf[v].append(ds["shortcut_corr_sf"][v])
        mtr = {v: round(float(np.mean(r_tr[v])), 4) for v in SHORTCUT_VARS_12}
        msf = {v: round(float(np.mean(r_sf[v])), 4) for v in SHORTCUT_VARS_12}
        report["passive"][dom] = {
            "mean_r_train": mtr,
            "mean_r_signflip": msf,
            "headline_train_r": round(float(np.mean([mtr[v] for v in ("s_ac0", "s_ac1", "s_col")])), 4),
            "headline_flip_r": round(float(np.mean([msf[v] for v in ("s_ac0", "s_ac1", "s_col")])), 4),
        }
    for sc in MISSPEC_SCENARIOS:
        ds0 = build_misspec_instance(sc, 0, poison_pct=0)
        report["misspec"][sc] = {
            "mean_parent_offdiag_corr": ds0["mean_parent_offdiag_corr"],
            "shortcut_corr_tr": ds0["shortcut_corr_tr"],
            "shortcut_corr_sf": ds0["shortcut_corr_sf"],
        }
    for dom in ACTIVE_DOMAINS:
        r_tr = {v: [] for v in SHORTCUT_VARS_12}
        for s in SEEDS_10:
            ds = build_active_instance(dom, s, poison_pct=0)
            for v in SHORTCUT_VARS_12:
                r_tr[v].append(ds["shortcut_corr_tr"][v])
        mtr = {v: round(float(np.mean(r_tr[v])), 4) for v in SHORTCUT_VARS_12}
        report["active"][dom] = {
            "mean_r_train": mtr,
            "headline_train_r": round(float(np.mean([mtr[v] for v in ("s_ac0", "s_ac1", "s_col")])), 4),
        }
    return report


if __name__ == "__main__":
    print(json.dumps(run_confounding_precheck(), indent=2, allow_nan=False))
