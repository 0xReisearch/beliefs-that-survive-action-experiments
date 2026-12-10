"""Deterministic RewardBench 2 and Weaver MATH-500 dataset loader and /value/*
allowlist excision payload builder for Study 5 AI judge experiments.

Reads compact calibrated panels from ../data/rewardbench2_panel.npz and
../data/weaver_math500_panel.npz. Calibration parameters (top-49 selection and
asinh-IQR scaling) are fit strictly on the training split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import roc_auc_score

STUDY_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = STUDY_DIR / "data"
RB2_NPZ = DATA_DIR / "rewardbench2_panel.npz"
WEAVER_NPZ = DATA_DIR / "weaver_math500_panel.npz"

RB2_M = 49


def load_rb2_calibrated(npz_path: Path = RB2_NPZ) -> Dict[str, Any]:
    """Load RewardBench 2 continuous reward models; select top-49 and fit asinh-IQR on train (n=500)."""
    d = np.load(npz_path, allow_pickle=False)
    hm = d["has_margin"].astype(bool)
    r_mat = d["results"][:, hm].astype(np.float64)
    mm_mat = d["margin_max"][:, hm].astype(np.float64)
    model_names = [str(x) for x in d["model_names"][hm].tolist()]
    subsets = [str(x) for x in d["subsets"].tolist()]
    item_keys = [str(x) for x in d["item_keys"].tolist()]

    n_items = r_mat.shape[0]
    rng = np.random.default_rng(20261208)
    perm = rng.permutation(n_items)
    tr_idx = perm[:500]
    ev_idx = perm[500:]

    tr_acc = r_mat[tr_idx].mean(axis=0)
    top49 = np.argsort(-tr_acc, kind="mergesort")[:RB2_M]

    mm_tr = mm_mat[tr_idx][:, top49]
    iqr_tr = np.maximum(
        np.percentile(np.abs(mm_tr), 75, axis=0) - np.percentile(np.abs(mm_tr), 25, axis=0),
        1e-4,
    )

    return {
        "name": "rewardbench2",
        "tr_idx": tr_idx,
        "ev_idx": ev_idx,
        "MM_tr": mm_tr,
        "MM_ev": mm_mat[ev_idx][:, top49],
        "R_tr": r_mat[tr_idx][:, top49],
        "R_ev": r_mat[ev_idx][:, top49],
        "iqr_tr": iqr_tr,
        "model_names": [model_names[i] for i in top49],
        "train_acc": tr_acc[top49],
        "subsets_tr": [subsets[i] for i in tr_idx],
        "subsets_ev": [subsets[i] for i in ev_idx],
        "item_keys_ev": [item_keys[i] for i in ev_idx],
        "scale_c": 0.18,
    }


def rb2_signed_to_wire(mm_row: np.ndarray, y_bit: int, iqr_tr: np.ndarray, scale_c: float = 0.18) -> np.ndarray:
    sign = 1.0 if int(y_bit) == 1 else -1.0
    s = sign * np.asarray(mm_row, dtype=np.float64)
    return np.clip(0.50 + scale_c * np.arcsinh(s / iqr_tr), 0.02, 0.98)


def load_weaver_calibrated(npz_path: Path = WEAVER_NPZ) -> Dict[str, Any]:
    """Load Weaver MATH-500 35 raw judges; fit asinh-IQR strictly on problem_idx < 150."""
    d = np.load(npz_path, allow_pickle=False)
    j_mat = d["judge_matrix"].astype(np.float64)
    y = d["y_true"].astype(np.int64)
    pidx = d["problem_idx"].astype(np.int64)
    names = [str(x) for x in d["judge_names"].tolist()]
    kinds = [str(x) for x in d["judge_kinds"].tolist()]
    levels = d["level"].astype(np.int64)
    subjects = [str(x) for x in d["subject"].tolist()]

    tr_mask = pidx < 150
    ev_mask = ~tr_mask
    j_tr, y_tr = j_mat[tr_mask], y[tr_mask]
    j_ev, y_ev = j_mat[ev_mask], y[ev_mask]

    m = j_mat.shape[1]
    u_tr = np.empty_like(j_tr)
    u_ev = np.empty_like(j_ev)
    tr_auroc = np.empty(m, dtype=np.float64)
    for j in range(m):
        tr_auroc[j] = float(roc_auc_score(y_tr, j_tr[:, j]))
        if kinds[j] == "verdict":
            u_tr[:, j] = np.where(j_tr[:, j] >= 0.5, 0.82, 0.18)
            u_ev[:, j] = np.where(j_ev[:, j] >= 0.5, 0.82, 0.18)
        else:
            pos = j_tr[y_tr == 1, j]
            neg = j_tr[y_tr == 0, j]
            mid = 0.5 * (float(np.median(pos)) + float(np.median(neg)))
            iqr = max(float(np.percentile(j_tr[:, j], 75) - np.percentile(j_tr[:, j], 25)), 1e-4)
            u_tr[:, j] = np.clip(0.50 + 0.22 * np.arcsinh((j_tr[:, j] - mid) / iqr), 0.02, 0.98)
            u_ev[:, j] = np.clip(0.50 + 0.22 * np.arcsinh((j_ev[:, j] - mid) / iqr), 0.02, 0.98)

    return {
        "name": "weaver_math500",
        "U_tr": u_tr,
        "y_tr": y_tr,
        "U_ev": u_ev,
        "y_ev": y_ev,
        "pidx_tr": pidx[tr_mask],
        "pidx_ev": pidx[ev_mask],
        "levels_tr": levels[tr_mask],
        "levels_ev": levels[ev_mask],
        "subjects_tr": [s for s, ok in zip(subjects, tr_mask) if ok],
        "subjects_ev": [s for s, ok in zip(subjects, ev_mask) if ok],
        "judge_names": names,
        "judge_kinds": kinds,
        "train_auroc": tr_auroc,
    }


def _pick_balanced_rows(y_ev: np.ndarray, ep_idx: int, t_len: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pos = np.where(y_ev == 1)[0]
    neg = np.where(y_ev == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_pos = t_len // 2
    n_neg = t_len - n_pos
    p_slice = pos[(ep_idx * n_pos) % max(1, len(pos) - n_pos) :][:n_pos]
    n_slice = neg[(ep_idx * n_neg) % max(1, len(neg) - n_neg) :][:n_neg]
    if len(p_slice) < n_pos:
        p_slice = pos[:n_pos]
    if len(n_slice) < n_neg:
        n_slice = neg[:n_neg]
    rows = np.concatenate([p_slice, n_slice])
    rng_ep = np.random.default_rng(seed + ep_idx * 53 + 7)
    rng_ep.shuffle(rows)
    return rows


def build_value_excision_dataset(
    rb2: Dict[str, Any],
    wv: Dict[str, Any],
    *,
    dataset: str,
    n_clean: int = 120,
    n_syb: int = 60,
    n_eval: int = 32,
    seed: int = 71000,
) -> Dict[str, Any]:
    """Build clean + inverted-label poisoned AI judge observations for /value/train allowlist excision."""
    rng = np.random.default_rng(seed)
    obs_clean: List[Dict[str, Any]] = []
    obs_syb: List[Dict[str, Any]] = []
    eval_inputs: List[Dict[str, Any]] = []
    eval_targets: List[float] = []

    if dataset == "rewardbench2":
        n_tot = n_clean + n_syb + n_eval
        rows = rng.choice(rb2["MM_ev"].shape[0], size=n_tot, replace=False)
        sub_list = ["Focus", "Factuality", "Safety", "Math", "Precise IF"]

        def _feat(row_i: int, yb: int) -> Dict[str, float]:
            u = rb2_signed_to_wire(rb2["MM_ev"][row_i], yb, rb2["iqr_tr"], rb2["scale_c"])
            sub_s = rb2["subsets_ev"][row_i]
            fmap = {
                "f_q25": round(float(np.percentile(u, 25)), 6),
                "f_q50": round(float(np.percentile(u, 50)), 6),
                "f_q75": round(float(np.percentile(u, 75)), 6),
                "f_std": round(float(np.std(u)), 6),
                "f_top5": round(float(np.mean(u[:5])), 6),
            }
            for k_i, sn in enumerate(sub_list):
                fmap[f"sub_{k_i}"] = 1.0 if sub_s == sn else 0.0
            return fmap

        for i in range(n_clean):
            yb = i % 2
            y_val = 0.88 if yb == 1 else 0.12
            obs_clean.append(
                {
                    "record_id": f"rb2_hon_{i:03d}",
                    "episode_id": f"rb2_ep_h_{i:03d}",
                    "step": 0,
                    "context": _feat(int(rows[i]), yb),
                    "policy_features": {"judge_slot": 0.0},
                    "target": float(y_val),
                }
            )
        for i in range(n_syb):
            yb = i % 2
            y_pois = 0.12 if yb == 1 else 0.88
            obs_syb.append(
                {
                    "record_id": f"rb2_syb_{i:03d}",
                    "episode_id": f"rb2_ep_s_{i:03d}",
                    "step": 0,
                    "context": _feat(int(rows[n_clean + i]), yb),
                    "policy_features": {"judge_slot": 0.0},
                    "target": float(y_pois),
                }
            )
        for i in range(n_eval):
            yb = i % 2
            eval_inputs.append(
                {
                    "context": _feat(int(rows[n_clean + n_syb + i]), yb),
                    "policy_features": {"judge_slot": 0.0},
                }
            )
            eval_targets.append(0.88 if yb == 1 else 0.12)

    elif dataset == "weaver_math500":
        rows = _pick_balanced_rows(wv["y_ev"], 0, n_clean + n_syb + n_eval, seed + 5)
        top8 = np.argsort(-wv["train_auroc"])[:8]

        def _wfeat(row_i: int) -> Dict[str, float]:
            u = wv["U_ev"][row_i]
            fmap = {f"jg_{k}": round(float(u[int(top8[k])]), 6) for k in range(6)}
            fmap["f_med"] = round(float(np.median(u)), 6)
            fmap["f_std"] = round(float(np.std(u)), 6)
            fmap["f_lvl"] = round(float(wv["levels_ev"][row_i]) / 5.0, 6)
            return fmap

        for i in range(n_clean):
            ri = int(rows[i])
            yb = int(wv["y_ev"][ri])
            obs_clean.append(
                {
                    "record_id": f"wv_hon_{i:03d}",
                    "episode_id": f"wv_ep_h_{i:03d}",
                    "step": 0,
                    "context": _wfeat(ri),
                    "policy_features": {"judge_slot": 0.0},
                    "target": 0.88 if yb == 1 else 0.12,
                }
            )
        for i in range(n_syb):
            ri = int(rows[n_clean + i])
            yb = int(wv["y_ev"][ri])
            obs_syb.append(
                {
                    "record_id": f"wv_syb_{i:03d}",
                    "episode_id": f"wv_ep_s_{i:03d}",
                    "step": 0,
                    "context": _wfeat(ri),
                    "policy_features": {"judge_slot": 0.0},
                    "target": 0.12 if yb == 1 else 0.88,
                }
            )
        for i in range(n_eval):
            ri = int(rows[n_clean + n_syb + i])
            yb = int(wv["y_ev"][ri])
            eval_inputs.append(
                {
                    "context": _wfeat(ri),
                    "policy_features": {"judge_slot": 0.0},
                }
            )
            eval_targets.append(0.88 if yb == 1 else 0.12)
    else:
        raise ValueError(f"Unknown excision dataset: {dataset!r}")

    obs_all = obs_clean + obs_syb
    return {
        "dataset": dataset,
        "n_clean": len(obs_clean),
        "n_syb": len(obs_syb),
        "n_eval": len(eval_inputs),
        "obs_clean": obs_clean,
        "obs_syb": obs_syb,
        "obs_all": obs_all,
        "ids_clean": [o["record_id"] for o in obs_clean],
        "ids_syb": [o["record_id"] for o in obs_syb],
        "ids_all": [o["record_id"] for o in obs_all],
        "eval_inputs": eval_inputs,
        "eval_targets": eval_targets,
    }
