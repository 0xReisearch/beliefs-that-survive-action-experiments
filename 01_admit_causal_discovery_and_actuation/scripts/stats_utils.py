#!/usr/bin/env python3
"""Paired statistical inference and Model Confidence Set utilities for Studies 1A and 1B."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common.adapt1_harness import loads_strict_json, write_strict_json_atomic  # noqa: E402
from common.stats import assert_finite, holm_bonferroni  # noqa: E402


def r6(x: Any) -> Optional[float]:
    if x is None:
        return None
    fv = float(x)
    if not np.isfinite(fv):
        return None
    v = round(fv, 6)
    return 0.0 if v == 0.0 else v


def r2(x: Any) -> Optional[float]:
    if x is None:
        return None
    fv = float(x)
    if not np.isfinite(fv):
        return None
    v = round(fv, 2)
    return 0.0 if v == 0.0 else v


def rp(x: Any) -> Optional[float]:
    if x is None:
        return None
    fv = float(x)
    if not np.isfinite(fv):
        return None
    if fv == 0.0:
        return 0.0
    if abs(fv) < 1e-4:
        return float(f"{fv:.3e}")
    return round(fv, 6)


def paired_wilcoxon_and_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10000,
    seed: int = 20261217,
    preserve_tiny_p: bool = True,
) -> Dict[str, Any]:
    """Paired two-sided exact Wilcoxon signed-rank test + bootstrap 95% CI (delta = a - b)."""
    xa = np.asarray(a, dtype=np.float64)
    xb = np.asarray(b, dtype=np.float64)
    assert len(xa) == len(xb) and len(xa) >= 2
    diff = xa - xb
    n = len(diff)
    wins_a = int(np.sum(diff < -1e-12))
    ties = int(np.sum(np.abs(diff) <= 1e-12))
    losses_a = int(np.sum(diff > 1e-12))
    if np.all(np.abs(diff) <= 1e-12):
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(diff, alternative="two-sided", method="exact", zero_method="wilcox").pvalue)
        except Exception:
            pval = float(wilcoxon(diff, alternative="two-sided", zero_method="wilcox").pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bmeans = diff[idx].mean(axis=1)
    p_fmt = rp(pval) if preserve_tiny_p else r6(pval)
    return {
        "n": int(n),
        "mean_a": r6(np.mean(xa)),
        "mean_b": r6(np.mean(xb)),
        "mean_delta_a_minus_b": r6(np.mean(diff)),
        "ci95": [r6(np.quantile(bmeans, 0.025)), r6(np.quantile(bmeans, 0.975))],
        "wins_a": wins_a,
        "ties": ties,
        "losses_a": losses_a,
        "p_wilcoxon": p_fmt,
    }


def apply_holm(rows: List[Dict[str, Any]], p_key: str = "p_wilcoxon", *, preserve_tiny_p: bool = True) -> None:
    if not rows:
        return
    adjusted = holm_bonferroni([float(r[p_key]) for r in rows])
    for row, adj in zip(rows, adjusted):
        row["p_holm"] = rp(adj) if preserve_tiny_p else r6(adj)


def compute_mcs(
    loss_map: Mapping[str, Sequence[float]],
    *,
    alpha: float = 0.10,
    n_boot: int = 2000,
    seed: int = 20261217,
) -> Dict[str, Any]:
    """Hansen-Lunde-Nason Model Confidence Set using paired bootstrap range statistic T_R."""
    names = sorted(loss_map.keys())
    if len(names) <= 1:
        return {"alpha": alpha, "included": names, "p_values": {n: 1.0 for n in names}, "eliminated_order": []}
    L = np.column_stack([np.asarray(loss_map[k], dtype=np.float64) for k in names])
    n_s, m0 = L.shape
    rng = np.random.default_rng(seed)
    b_idx = rng.integers(0, n_s, size=(n_boot, n_s))
    active = list(range(m0))
    elim_order: List[str] = []
    mcs_p: Dict[str, float] = {}
    running_max = 0.0
    while len(active) > 1:
        sub = L[:, active]
        k = len(active)
        dbar = sub.mean(axis=0)[:, None] - sub.mean(axis=0)[None, :]
        bm = sub[b_idx].mean(axis=1)
        cent = bm - sub.mean(axis=0)[None, :]
        bdiff = cent[:, :, None] - cent[:, None, :]
        sd_ij = np.sqrt(np.maximum(np.var(bdiff, axis=0, ddof=1), 1e-18))
        np.fill_diagonal(sd_ij, 1.0)
        t_obs = dbar / sd_ij
        np.fill_diagonal(t_obs, 0.0)
        tr_obs = float(np.max(np.abs(t_obs)))
        t_boot = np.abs(bdiff) / sd_ij[None, :, :]
        for j in range(k):
            t_boot[:, j, j] = 0.0
        tr_boot = np.max(t_boot, axis=(1, 2))
        p_raw = float((np.sum(tr_boot >= tr_obs - 1e-12) + 1.0) / (n_boot + 1.0))
        running_max = max(running_max, p_raw)
        wpos = int(np.argmax(np.max(t_obs, axis=1)))
        wname = names[active[wpos]]
        mcs_p[wname] = r6(min(1.0, running_max))  # type: ignore[assignment]
        elim_order.append(wname)
        active.pop(wpos)
    mcs_p[names[active[0]]] = 1.0
    inc = sorted(n for n, pv in mcs_p.items() if pv >= alpha)
    return {"alpha": alpha, "included": inc, "p_values": mcs_p, "eliminated_order": elim_order}


def agg_cg_recs(recs: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    ordered = sorted(recs, key=lambda r: int(r["seed"]))
    ok = [r for r in ordered if (r.get("cg_eval") or {}).get("used_server_eq")]
    evs = [r["cg_eval"] for r in ok]
    n_tot = len(ordered)
    n_ok = len(evs)
    if n_ok == 0:
        return {"n_total": n_tot, "n_valid_eq": 0, "valid_seeds": []}

    def _m(vals: Sequence[float]) -> Optional[float]:
        return r6(np.mean(vals)) if vals else None

    def _sd(vals: Sequence[float]) -> Optional[float]:
        return r6(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0

    dir_v = [float(e["inv_dir"]["rmse"]) for e in evs]
    sf_v = [float(e["inv_sf"]["rmse"]) for e in evs]
    iid_v = [float(e["iid"]["rmse"]) for e in evs]
    eq_n = [float(e["eq_sample_count"]) for e in evs if e.get("eq_sample_count") is not None]
    out: Dict[str, Any] = {
        "n_total": n_tot,
        "n_valid_eq": n_ok,
        "valid_seeds": [int(r["seed"]) for r in ok],
        "inv_dir_rmse_mean": _m(dir_v),
        "inv_dir_rmse_sd": _sd(dir_v),
        "inv_sf_rmse_mean": _m(sf_v),
        "inv_sf_rmse_sd": _sd(sf_v),
        "iid_rmse_mean": _m(iid_v),
        "iid_rmse_sd": _sd(iid_v),
        "inv_dir_vec": {int(r["seed"]): float(r["cg_eval"]["inv_dir"]["rmse"]) for r in ok},
        "inv_sf_vec": {int(r["seed"]): float(r["cg_eval"]["inv_sf"]["rmse"]) for r in ok},
        "iid_vec": {int(r["seed"]): float(r["cg_eval"]["iid"]["rmse"]) for r in ok},
        "parent_f1_mean": _m([float(e["dag"]["parent_f1"]) for e in evs]),
        "parent_prec_mean": _m([float(e["dag"]["parent_precision"]) for e in evs]),
        "parent_rec_mean": _m([float(e["dag"]["parent_recall"]) for e in evs]),
        "parent_exact_rate": _m([1.0 if e["dag"]["parent_exact"] else 0.0 for e in evs]),
        "shortcut_fp_mean": _m([float(e["dag"]["shortcut_fp_count"]) for e in evs]),
        "dag_f1_mean": _m([float(e["dag"]["dag_f1"]) for e in evs]),
        "dag_shd_mean": _m([float(e["dag"]["dag_shd"]) for e in evs]),
        "x0_to_x1_rate": _m([1.0 if e["dag"]["x0_to_x1_found"] else 0.0 for e in evs]),
        "eq_sample_count_mean": _m(eq_n),
        "eq_sample_count_min": int(min(eq_n)) if eq_n else None,
        "eq_sample_count_max": int(max(eq_n)) if eq_n else None,
        "term_layouts": sorted({str(e.get("term_layout")) for e in evs if e.get("term_layout")}),
    }
    if evs[0].get("inv_mh") is not None:
        mh_v = [float(e["inv_mh"]["rmse"]) for e in evs]
        mhn_v = [float(e["inv_mh_no_prop"]["rmse"]) for e in evs]
        out["inv_mh_rmse_mean"] = _m(mh_v)
        out["inv_mh_rmse_sd"] = _sd(mh_v)
        out["inv_mh_no_prop_rmse_mean"] = _m(mhn_v)
        out["mh_propagated_rate"] = _m([1.0 if e.get("mh_propagated_x1") else 0.0 for e in evs])
        out["inv_mh_vec"] = {int(r["seed"]): float(r["cg_eval"]["inv_mh"]["rmse"]) for r in ok}
        out["inv_mh_no_prop_vec"] = {int(r["seed"]): float(r["cg_eval"]["inv_mh_no_prop"]["rmse"]) for r in ok}
    return out


__all__ = [
    "agg_cg_recs",
    "apply_holm",
    "assert_finite",
    "compute_mcs",
    "loads_strict_json",
    "paired_wilcoxon_and_ci",
    "r2",
    "r6",
    "rp",
    "write_strict_json_atomic",
]
