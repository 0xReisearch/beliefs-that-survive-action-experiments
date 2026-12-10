#!/usr/bin/env python3
"""Shared causal discovery, invariant prediction, robust regression, and contextual bandit baselines."""

from __future__ import annotations

from itertools import combinations
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

warnings.filterwarnings("ignore")

import numpy as np
from scipy.stats import f as f_dist, kruskal
from sklearn.linear_model import HuberRegressor, RANSACRegressor, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
import torch
import torch.nn as nn

torch.set_num_threads(1)

import scm_domains as S  # noqa: E402

# GES BIC score identifier passed to causallearn.search.ScoreBased.GES.ges
_GES_SCORE_BIC = "local_score_BIC"

PASSIVE_EXTERNAL_ARMS: Tuple[str, ...] = (
    "ICP_Poly2_OLS",
    "ICP_Poly2_Huber",
    "GES_Poly2_Huber",
    "PC_Poly2_Huber",
    "DirectLiNGAM",
    "GroupDRO_MLP",
    "IRM_MLP",
    "V-REx_MLP",
    "RANSAC_Poly2",
    "Huber_Poly2",
    "TabPFN-2.6",
    "CatBoost",
    "XGBoost",
    "LightGBM",
    "PyTorch_MLP",
    "Ridge",
)

MISSPEC_EXTERNAL_ARMS: Tuple[str, ...] = (
    "ICP_Poly2_Huber",
    "GES_Poly2_Huber",
    "PC_Poly2_Huber",
    "DirectLiNGAM",
    "GroupDRO_MLP",
    "IRM_MLP",
    "V-REx_MLP",
    "RANSAC_Poly2",
    "Huber_Poly2",
    "TabPFN_v2_6",
    "CatBoost",
    "XGBoost",
    "PyTorch_MLP",
    "Ridge",
)

ACTIVE_EXTERNAL_ARMS: Tuple[str, ...] = (
    "ICP_Poly2_Huber",
    "GES_Poly2_Huber",
    "GroupDRO_MLP",
    "IRM_MLP",
    "V-REx_MLP",
    "TabPFN_v2_6",
    "CatBoost",
    "XGBoost",
    "PyTorch_MLP",
    "LinUCB",
    "NeuralUCB",
    "Random",
)


def init_tabpfn() -> Tuple[Any, str]:
    """Initialize TabPFNRegressor on CPU using TABPFN_MODEL_PATH or default cached checkpoint."""
    from tabpfn import TabPFNRegressor

    explicit = os.environ.get("TABPFN_MODEL_PATH", "").strip()
    cache_root = os.environ.get("TABPFN_MODEL_CACHE_DIR", "").strip()
    cands: List[str] = []
    if explicit:
        cands.append(explicit)
    if cache_root:
        root_p = Path(cache_root)
        names = (
            "tabpfn-v2.6-regressor-v2.6_default.ckpt",
            "tabpfn-v2.5-regressor-v2.5_default.ckpt",
            "tabpfn-v2-regressor.ckpt",
        )
        for nm in names:
            cand = root_p / nm
            if cand.is_file():
                cands.append(str(cand))

    for cp in cands:
        if os.path.isfile(cp):
            reg = TabPFNRegressor(device="cpu", model_path=cp, n_estimators=4, ignore_pretraining_limits=True)
            rng = np.random.default_rng(0)
            reg.fit(rng.normal(size=(20, 4)), rng.normal(size=20))
            _ = reg.predict(rng.normal(size=(3, 4)))
            return reg, Path(cp).name

    reg = TabPFNRegressor(device="cpu", n_estimators=4, ignore_pretraining_limits=True)
    rng = np.random.default_rng(0)
    reg.fit(rng.normal(size=(20, 4)), rng.normal(size=20))
    _ = reg.predict(rng.normal(size=(3, 4)))
    return reg, "tabpfn_default"


def verify_causal_orientations() -> None:
    from causallearn.search.ConstraintBased.PC import pc as cl_pc
    from causallearn.search.FCMBased.lingam import DirectLiNGAM
    from causallearn.search.ScoreBased.GES import ges as cl_ges

    rng = np.random.default_rng(17)
    a = rng.exponential(1.0, size=600)
    b = rng.exponential(1.0, size=600)
    c = 2.0 * a - 1.8 * b + rng.exponential(0.3, size=600)
    X = np.column_stack([a, b, c])
    B = DirectLiNGAM(random_state=17).fit(X).adjacency_matrix_
    assert abs(B[2, 0]) > abs(B[0, 2]) and abs(B[2, 1]) > abs(B[1, 2])
    Gp = cl_pc(X, alpha=0.05, indep_test="fisherz", show_progress=False).G.graph
    assert Gp[2, 0] == 1 and Gp[0, 2] == -1 and Gp[2, 1] == 1 and Gp[1, 2] == -1
    Gg = cl_ges(X, score_func=_GES_SCORE_BIC)["G"].graph
    assert Gg[2, 0] == 1 and Gg[0, 2] == -1 and Gg[2, 1] == 1 and Gg[1, 2] == -1


def _general_graph_to_adj(G: np.ndarray) -> np.ndarray:
    d = G.shape[0]
    A = np.zeros((d, d), dtype=int)
    for i in range(d):
        for j in range(d):
            if i != j and G[j, i] == 1 and G[i, j] == -1:
                A[i, j] = 1
    return A


def impute_mat(X: np.ndarray, mask: Optional[np.ndarray], col_med: np.ndarray) -> np.ndarray:
    if mask is None or not np.any(mask):
        return X.copy()
    out = X.copy()
    rr, cc = np.where(mask)
    out[rr, cc] = col_med[cc]
    return out


def nan_mat(X: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    if mask is None or not np.any(mask):
        return X.copy()
    out = X.astype(np.float64, copy=True)
    out[mask] = np.nan
    return out


def fast_irls_huber(Phi: np.ndarray, y: np.ndarray, *, ridge: float = 0.08, n_iter: int = 8) -> np.ndarray:
    p = Phi.shape[1]
    reg = np.eye(p, dtype=np.float64) * ridge
    reg[0, 0] = 1e-8
    coef = np.linalg.solve(Phi.T @ Phi + reg, Phi.T @ y)
    for _ in range(n_iter):
        res = y - Phi @ coef
        med = float(np.median(res))
        mad = float(np.median(np.abs(res - med)))
        scale = max(1.4826 * mad, 1e-3)
        delta = 1.35 * scale
        ares = np.abs(res)
        w = np.where(ares <= delta, 1.0, delta / np.maximum(ares, 1e-12))
        Pw = Phi * w[:, None]
        coef = np.linalg.solve(Pw.T @ Phi + reg, Pw.T @ y)
    return coef


def safe_huber_fit(Z: np.ndarray, y: np.ndarray, *, alpha: float = 0.5) -> Callable[[np.ndarray], np.ndarray]:
    if Z.shape[1] == 0:
        med = float(np.median(y))
        return lambda M: np.full(len(M), med, dtype=np.float64)
    sc = StandardScaler()
    Zs = sc.fit_transform(Z)
    try:
        hb = HuberRegressor(epsilon=1.35, alpha=alpha, max_iter=600).fit(Zs, y)
        if np.all(np.isfinite(hb.coef_)) and np.isfinite(hb.intercept_):
            return lambda M: np.clip(hb.predict(sc.transform(M)), -18.0, 18.0)
    except Exception:
        pass
    Phi = np.column_stack([np.ones(len(Zs)), Zs])
    coef = fast_irls_huber(Phi, y, ridge=max(alpha, 0.2), n_iter=20)
    return lambda M: np.clip(np.column_stack([np.ones(len(M)), sc.transform(M)]) @ coef, -18.0, 18.0)


def _bf_levene_pval(res: np.ndarray, env_groups: Sequence[np.ndarray]) -> float:
    k = len(env_groups)
    n = len(res)
    if k < 2 or n <= k + 1:
        return 1.0
    z_parts = [np.abs(res[g] - float(np.median(res[g]))) for g in env_groups]
    z_all = np.concatenate(z_parts)
    z_grand = float(np.mean(z_all))
    z_ss_b = 0.0
    z_ss_w = 0.0
    for zp in z_parts:
        ng = len(zp)
        mg = float(np.mean(zp))
        z_ss_b += ng * (mg - z_grand) ** 2
        d = zp - mg
        z_ss_w += float(np.dot(d, d))
    if z_ss_w <= 1e-18:
        return 1.0 if z_ss_b <= 1e-18 else 0.0
    f_v = (z_ss_b / (k - 1)) / (z_ss_w / (n - k))
    return float(f_dist.sf(f_v, k - 1, n - k))


def _anova_and_bf_levene_pval(res: np.ndarray, env_groups: Sequence[np.ndarray]) -> float:
    k = len(env_groups)
    n = len(res)
    if k < 2 or n <= k + 1:
        return 1.0
    grand = float(np.mean(res))
    ss_b = 0.0
    ss_w = 0.0
    for g in env_groups:
        vals = res[g]
        mg = float(np.mean(vals))
        ss_b += len(vals) * (mg - grand) ** 2
        d = vals - mg
        ss_w += float(np.dot(d, d))
    if ss_w <= 1e-18:
        p_mean = 1.0 if ss_b <= 1e-18 else 0.0
    else:
        p_mean = float(f_dist.sf((ss_b / (k - 1)) / (ss_w / (n - k)), k - 1, n - k))
    return min(1.0, 2.0 * min(p_mean, _bf_levene_pval(res, env_groups)))


def _robust_kw_and_bf_pval(res: np.ndarray, env_groups: Sequence[np.ndarray]) -> float:
    groups = [res[g] for g in env_groups]
    if len(groups) < 2:
        return 1.0
    try:
        p_loc = float(kruskal(*groups).pvalue)
        if not np.isfinite(p_loc):
            p_loc = 1.0
    except ValueError:
        p_loc = 1.0
    return min(1.0, 2.0 * min(p_loc, _bf_levene_pval(res, env_groups)))


def _additive_poly2_basis(X: np.ndarray, subset: Sequence[int]) -> np.ndarray:
    n = X.shape[0]
    if not subset:
        return np.ones((n, 1), dtype=np.float64)
    P = X[:, list(subset)]
    return np.column_stack([np.ones(n), P, P * P])


def _full_poly2_basis(X: np.ndarray, subset: Sequence[int]) -> np.ndarray:
    n = X.shape[0]
    k = len(subset)
    if k == 0:
        return np.ones((n, 1), dtype=np.float64)
    P = X[:, list(subset)]
    cols = [np.ones((n, 1), dtype=np.float64), P]
    for a in range(k):
        for b in range(a, k):
            cols.append((P[:, a] * P[:, b])[:, None])
    return np.hstack(cols)


def fit_predict_icp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    env_ids: np.ndarray,
    splits_X: Mapping[str, np.ndarray],
    pred_indices: Sequence[int],
    ds: Mapping[str, Any],
    *,
    robust_huber: bool,
    full_poly2: bool = False,
    max_k: int = 4,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    d = X_tr.shape[1]
    uniq_e = sorted(int(e) for e in np.unique(env_ids))
    env_groups = [np.where(env_ids == e)[0] for e in uniq_e if np.sum(env_ids == e) >= 3]

    accepted: List[Tuple[int, ...]] = []
    best_p = -1.0
    best_s: Tuple[int, ...] = ()
    best_loss = float("inf")
    basis_fn = _full_poly2_basis if full_poly2 else _additive_poly2_basis

    for k in range(0, min(max_k, d) + 1):
        for sub in combinations(range(d), k):
            Phi = basis_fn(X_tr, sub)
            if robust_huber:
                coef = fast_irls_huber(Phi, y_tr, ridge=(0.10 if full_poly2 else 0.05), n_iter=(7 if full_poly2 else 8))
                res = y_tr - Phi @ coef
                p_val = _robust_kw_and_bf_pval(res, env_groups)
                loss = float(np.median(np.abs(res)))
            else:
                coef, _, _, _ = np.linalg.lstsq(Phi, y_tr, rcond=None)
                res = y_tr - Phi @ coef
                p_val = _anova_and_bf_levene_pval(res, env_groups)
                loss = float(np.mean(res * res))
            if p_val >= alpha:
                accepted.append(sub)
            if (p_val > best_p + 1e-12) or (abs(p_val - best_p) <= 1e-12 and loss < best_loss):
                best_p = p_val
                best_s = sub
                best_loss = loss

    fallback_used = False
    if accepted:
        inter = set(accepted[0])
        for s in accepted[1:]:
            inter &= set(s)
        sel = tuple(sorted(inter))
    else:
        sel = best_s
        fallback_used = True

    if robust_huber:
        if not sel:
            med_y = float(np.median(y_tr))
            pred_fn: Callable[[np.ndarray], np.ndarray] = lambda M: np.full(len(M), med_y, dtype=np.float64)
        elif full_poly2:
            pf = PolynomialFeatures(degree=2, include_bias=False)
            Ztr = pf.fit_transform(X_tr[:, list(sel)])
            fn_z = safe_huber_fit(Ztr, y_tr, alpha=0.6)
            pred_fn = lambda M: fn_z(pf.transform(M[:, list(sel)]))
        else:
            P_tr = X_tr[:, list(sel)]
            fn_z = safe_huber_fit(np.column_stack([P_tr, P_tr * P_tr]), y_tr, alpha=0.5)
            pred_fn = lambda M: fn_z(np.column_stack([M[:, list(sel)], M[:, list(sel)] ** 2]))
    else:
        Phi_tr = basis_fn(X_tr, sel)
        reg = Ridge(alpha=0.1, fit_intercept=False).fit(Phi_tr, y_tr)
        pred_fn = lambda M: np.clip(reg.predict(basis_fn(M, sel)), -18.0, 18.0)

    preds = {k: pred_fn(Xm) for k, Xm in splits_X.items()}
    dv = len(ds["vnames"])
    A_hat = np.zeros((dv, dv), dtype=int)
    tidx = int(ds["target_idx"])
    for pj in sel:
        A_hat[int(pred_indices[pj]), tidx] = 1
    d_met = S.dag_and_parent_metrics(ds["adj"], A_hat, ds["vnames"], tidx, ds["shortcut_vars"])
    d_met["icp_n_accepted"] = int(len(accepted))
    d_met["icp_max_pval"] = round(float(best_p), 6)
    d_met["icp_fallback_max_p"] = bool(fallback_used)
    return {"preds": preds, "pred_fn": pred_fn, "dag": d_met}


def _make_mlp(in_dim: int, hidden: int = 64) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.GELU(),
        nn.Dropout(0.10),
        nn.Linear(hidden, hidden),
        nn.GELU(),
        nn.Linear(hidden, 1),
    )


def fit_neural_regressor(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    env_ids: np.ndarray,
    seed: int,
    *,
    mode: str,
    seed_base: int = 16000,
) -> Callable[[np.ndarray], np.ndarray]:
    offset_map = {
        "erm": seed_base,
        "irm": seed_base + 10000,
        "vrex": seed_base + 20000,
        "groupdro": seed_base + 30000,
    }
    torch.manual_seed(offset_map[mode] + int(seed))
    sc = StandardScaler()
    Xtr = sc.fit_transform(X_tr)
    ym, ys = float(np.mean(y_tr)), max(float(np.std(y_tr)), 1e-6)
    ytr = (y_tr - ym) / ys

    xt = torch.tensor(Xtr, dtype=torch.float32)
    yt = torch.tensor(ytr[:, None], dtype=torch.float32)
    uniq_e = sorted(int(e) for e in np.unique(env_ids))
    env_idx = [torch.tensor(np.where(env_ids == e)[0], dtype=torch.long) for e in uniq_e if np.sum(env_ids == e) >= 3]
    n_g = len(env_idx)
    q_weights = torch.full((n_g,), 1.0 / max(n_g, 1), dtype=torch.float32)

    model = _make_mlp(Xtr.shape[1], hidden=64)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2.5e-2)
    model.train()
    n_epochs = 220
    warmup = 50
    huber_loss_fn = nn.SmoothL1Loss(beta=1.0, reduction="mean")

    for ep in range(n_epochs):
        opt.zero_grad()
        if mode == "erm":
            loss = torch.mean((model(xt) - yt) ** 2)
        elif mode == "irm":
            scale = torch.tensor(1.0, requires_grad=True)
            risks, pens = [], []
            for idx_e in env_idx:
                pe = model(xt[idx_e]) * scale
                ye = yt[idx_e]
                re = torch.mean((pe - ye) ** 2)
                risks.append(re)
                if len(idx_e) >= 4:
                    r1 = torch.mean((pe[0::2] - ye[0::2]) ** 2)
                    r2 = torch.mean((pe[1::2] - ye[1::2]) ** 2)
                    g1 = torch.autograd.grad(r1, [scale], create_graph=True)[0]
                    g2 = torch.autograd.grad(r2, [scale], create_graph=True)[0]
                    pens.append(torch.clamp(g1 * g2, min=0.0))
                else:
                    g = torch.autograd.grad(re, [scale], create_graph=True)[0]
                    pens.append(g * g)
            w_pen = 12.0 if ep >= warmup else 0.0
            loss = (torch.stack(risks).mean() + w_pen * torch.stack(pens).mean()) / (1.0 + w_pen)
        elif mode == "vrex":
            rt = torch.stack([torch.mean((model(xt[idx_e]) - yt[idx_e]) ** 2) for idx_e in env_idx])
            beta = 12.0 if ep >= warmup else 0.0
            loss = (rt.mean() + beta * rt.var(unbiased=False)) / (1.0 + beta)
        elif mode == "groupdro":
            g_losses = torch.stack([huber_loss_fn(model(xt[idx_e]), yt[idx_e]) for idx_e in env_idx])
            with torch.no_grad():
                adj = torch.clamp(g_losses.detach(), max=10.0)
                q_weights = q_weights * torch.exp(0.08 * adj)
                q_weights = q_weights / torch.clamp(q_weights.sum(), min=1e-12)
            loss = torch.sum(q_weights * g_losses)
        else:
            raise ValueError(mode)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    model.eval()

    def _pred(Xm: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            pm = model(torch.tensor(sc.transform(Xm), dtype=torch.float32)).numpy().ravel() * ys + ym
        return np.clip(pm, -18.0, 18.0)

    return _pred


def fit_dag_model(
    name: str,
    X_full_tr: np.ndarray,
    ds: Mapping[str, Any],
    seed: int,
    *,
    seed_offset: int = 1600,
) -> Tuple[Callable[[np.ndarray], np.ndarray], Optional[Callable[[np.ndarray], np.ndarray]], Dict[str, int], Dict[str, Any]]:
    from causallearn.search.ConstraintBased.PC import pc as cl_pc
    from causallearn.search.FCMBased.lingam import DirectLiNGAM
    from causallearn.search.ScoreBased.GES import ges as cl_ges

    d = X_full_tr.shape[1]
    A_hat = np.zeros((d, d), dtype=int)
    err_note = None
    try:
        if name == "DirectLiNGAM":
            m = DirectLiNGAM(random_state=seed_offset + int(seed)).fit(X_full_tr)
            W_from_to = np.asarray(m.adjacency_matrix_, dtype=np.float64).T
            A_hat = (np.abs(W_from_to) >= 0.08).astype(int)
        elif name == "PC_Poly2_Huber":
            cg = cl_pc(X_full_tr, alpha=0.05, indep_test="fisherz", show_progress=False)
            A_hat = _general_graph_to_adj(np.asarray(cg.G.graph))
        elif name == "GES_Poly2_Huber":
            gg = cl_ges(X_full_tr, score_func=_GES_SCORE_BIC)
            A_hat = _general_graph_to_adj(np.asarray(gg["G"].graph))
        else:
            raise ValueError(name)
    except Exception as exc:
        err_note = f"{type(exc).__name__}:{str(exc)[:80]}"
    np.fill_diagonal(A_hat, 0)

    vnames = list(ds["vnames"])
    vmap = {v: i for i, v in enumerate(vnames)}
    tidx = int(ds["target_idx"])
    pars = [i for i in range(len(vnames)) if i != tidx and A_hat[i, tidx] == 1]
    use_poly_huber = name != "DirectLiNGAM"

    def _fit_node(col_idx: int, parent_cols: List[int], use_poly: bool, use_huber: bool) -> Callable[[np.ndarray], np.ndarray]:
        yt = X_full_tr[:, col_idx]
        if not parent_cols:
            c_val = float(np.median(yt) if use_huber else np.mean(yt))
            return lambda M: np.full(len(M), c_val, dtype=np.float64)
        Ptr = X_full_tr[:, parent_cols]
        if use_poly:
            if len(parent_cols) <= 4 and len(X_full_tr) >= 50:
                pf = PolynomialFeatures(degree=2, include_bias=False)
                Ztr = pf.fit_transform(Ptr)
                fn_z = safe_huber_fit(Ztr, yt, alpha=0.8)
                return lambda M: fn_z(pf.transform(M[:, parent_cols]))
            Ztr = np.column_stack([Ptr, Ptr * Ptr])
            fn_z = safe_huber_fit(Ztr, yt, alpha=1.0)
            return lambda M: fn_z(np.column_stack([M[:, parent_cols], M[:, parent_cols] ** 2]))
        if use_huber:
            fn_z = safe_huber_fit(Ptr, yt, alpha=0.5)
            return lambda M: fn_z(M[:, parent_cols])
        sc = StandardScaler()
        rg = Ridge(alpha=0.25).fit(sc.fit_transform(Ptr), yt)
        return lambda M: np.clip(rg.predict(sc.transform(M[:, parent_cols])), -18.0, 18.0)

    fn_y = _fit_node(tidx, pars, use_poly=use_poly_huber, use_huber=use_poly_huber)
    fn_x1 = None
    if "x0" in vmap and "x1" in vmap and A_hat[vmap["x0"], vmap["x1"]] == 1:
        x1_ix = vmap["x1"]
        p_x1 = [i for i in range(len(vnames)) if i != x1_ix and i != tidx and A_hat[i, x1_ix] == 1]
        fn_x1 = _fit_node(x1_ix, p_x1, use_poly=False, use_huber=use_poly_huber)

    d_met = S.dag_and_parent_metrics(ds["adj"], A_hat, vnames, tidx, ds["shortcut_vars"])
    if err_note:
        d_met["discovery_error"] = err_note
    return fn_y, fn_x1, vmap, d_met


def fit_ransac_poly2(Xp_tr: np.ndarray, y_tr: np.ndarray, seed: int, *, seed_offset: int = 16000) -> Callable[[np.ndarray], np.ndarray]:
    Ztr_raw = np.column_stack([Xp_tr, Xp_tr * Xp_tr])
    sc = StandardScaler()
    Ztr = sc.fit_transform(Ztr_raw)
    n_s, p_f = Ztr.shape
    min_s = min(max(int(0.55 * n_s), p_f + 2), n_s - 1) if n_s > p_f + 2 else max(int(0.60 * n_s), 5)
    mad_y = max(1.4826 * float(np.median(np.abs(y_tr - np.median(y_tr)))), 0.25)
    try:
        ran = RANSACRegressor(
            estimator=Ridge(alpha=2.0),
            min_samples=min_s,
            residual_threshold=1.5 * mad_y,
            max_trials=120,
            random_state=seed_offset + int(seed),
        ).fit(Ztr, y_tr)
        return lambda M: np.clip(ran.predict(sc.transform(np.column_stack([M, M * M]))), -18.0, 18.0)
    except Exception:
        fn = safe_huber_fit(Ztr_raw, y_tr, alpha=1.5)
        return lambda M: fn(np.column_stack([M, M * M]))


def fit_huber_poly2(Xp_tr: np.ndarray, y_tr: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    Ztr_raw = np.column_stack([Xp_tr, Xp_tr * Xp_tr])
    fn = safe_huber_fit(Ztr_raw, y_tr, alpha=1.2)
    return lambda M: fn(np.column_stack([M, M * M]))


def _bandit_feature(x_before_pred: np.ndarray, v_act: float, x_cur_val: float) -> np.ndarray:
    dv = v_act - x_cur_val
    return np.concatenate([
        np.array([1.0], dtype=np.float64),
        x_before_pred,
        np.array([v_act, v_act * v_act, dv, dv * dv], dtype=np.float64),
    ])


def score_active_linucb(ds: Mapping[str, Any], *, lam: float = 2.0, alpha_ucb: float = 0.35) -> np.ndarray:
    Xb = ds["X_before"]
    Xa = ds["X_after"]
    ivs = ds["interventions"]
    pidx = list(ds["pred_indices"])
    tidx = int(ds["target_idx"])
    ix = {v: i for i, v in enumerate(ds["vnames"])}
    cand_vars = list(ds["candidate_vars"])
    arm_map = {v: k for k, v in enumerate(cand_vars)}

    Xb_p = Xb[:, pidx]
    mu_b = Xb_p.mean(axis=0)
    sd_b = np.maximum(Xb_p.std(axis=0, ddof=0), 1e-6)
    Xb_ps = (Xb_p - mu_b) / sd_b

    d_phi = 1 + len(pidx) + 4
    A_list = [np.eye(d_phi, dtype=np.float64) * lam for _ in range(S.PART_B_K_ARMS)]
    b_list = [np.zeros(d_phi, dtype=np.float64) for _ in range(S.PART_B_K_ARMS)]

    for r, iv in enumerate(ivs):
        if iv in arm_map:
            a = arm_map[iv]
            col_i = ix[iv]
            phi = _bandit_feature(Xb_ps[r], float(Xa[r, col_i]), float(Xb[r, col_i]))
            rew = float(Xa[r, tidx] - Xb[r, tidx])
            A_list[a] += np.outer(phi, phi)
            b_list[a] += phi * rew

    Ainv = [np.linalg.inv(A) for A in A_list]
    thetas = [Ainv[a] @ b_list[a] for a in range(S.PART_B_K_ARMS)]

    T, K = S.PART_B_T_INCIDENTS, S.PART_B_K_ARMS
    scores = np.zeros((T, K), dtype=np.float64)
    Xbase_p = (ds["X_base_full"][:, pidx] - mu_b) / sd_b
    for t in range(T):
        for k in range(K):
            vn = cand_vars[k]
            v_act = float(ds["cand_values"][t, k])
            x_cur = float(ds["X_base_full"][t, ix[vn]])
            phi = _bandit_feature(Xbase_p[t], v_act, x_cur)
            mean_est = float(phi @ thetas[k])
            ucb = float(np.sqrt(max(float(phi @ Ainv[k] @ phi), 0.0)))
            scores[t, k] = mean_est + alpha_ucb * ucb
    return scores


def score_active_neuralucb(ds: Mapping[str, Any], seed: int, *, lam: float = 2.0, alpha_ucb: float = 0.25) -> np.ndarray:
    torch.manual_seed(77000 + int(seed))
    Xb = ds["X_before"]
    Xa = ds["X_after"]
    ivs = ds["interventions"]
    pidx = list(ds["pred_indices"])
    tidx = int(ds["target_idx"])
    ix = {v: i for i, v in enumerate(ds["vnames"])}
    cand_vars = list(ds["candidate_vars"])
    arm_map = {v: k for k, v in enumerate(cand_vars)}
    K = S.PART_B_K_ARMS

    Xb_p = Xb[:, pidx]
    mu_b = Xb_p.mean(axis=0)
    sd_b = np.maximum(Xb_p.std(axis=0, ddof=0), 1e-6)
    Xb_ps = (Xb_p - mu_b) / sd_b

    X_rows: List[np.ndarray] = []
    y_rows: List[float] = []
    for r, iv in enumerate(ivs):
        if iv in arm_map:
            a = arm_map[iv]
            oh = np.zeros(K, dtype=np.float64)
            oh[a] = 1.0
            col_i = ix[iv]
            v_act = float(Xa[r, col_i])
            dv = v_act - float(Xb[r, col_i])
            X_rows.append(np.concatenate([Xb_ps[r], oh, np.array([v_act, v_act * v_act, dv, dv * dv])]))
            y_rows.append(float(Xa[r, tidx] - Xb[r, tidx]))

    X_tr = np.asarray(X_rows, dtype=np.float64)
    y_tr = np.asarray(y_rows, dtype=np.float64)
    ym = float(np.mean(y_tr))
    ys = max(float(np.std(y_tr)), 1e-6)
    y_n = (y_tr - ym) / ys

    hid = 48
    enc = nn.Sequential(
        nn.Linear(X_tr.shape[1], hid),
        nn.GELU(),
        nn.Linear(hid, hid),
        nn.GELU(),
    )
    head = nn.Linear(hid, 1)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=3e-3, weight_decay=3e-2)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_n[:, None], dtype=torch.float32)

    enc.train()
    head.train()
    for _ in range(220):
        opt.zero_grad()
        loss = torch.mean((head(enc(xt)) - yt) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(head.parameters()), 5.0)
        opt.step()

    enc.eval()
    head.eval()
    with torch.no_grad():
        H_tr = enc(xt).numpy().astype(np.float64)
    Vinv = np.linalg.inv(np.eye(hid, dtype=np.float64) * lam + H_tr.T @ H_tr)

    T = S.PART_B_T_INCIDENTS
    Xbase_p = (ds["X_base_full"][:, pidx] - mu_b) / sd_b
    cand_feats: List[np.ndarray] = []
    for t in range(T):
        for k in range(K):
            vn = cand_vars[k]
            oh = np.zeros(K, dtype=np.float64)
            oh[k] = 1.0
            v_act = float(ds["cand_values"][t, k])
            dv = v_act - float(ds["X_base_full"][t, ix[vn]])
            cand_feats.append(np.concatenate([Xbase_p[t], oh, np.array([v_act, v_act * v_act, dv, dv * dv])]))
    Xc_t = torch.tensor(np.asarray(cand_feats, dtype=np.float64), dtype=torch.float32)
    with torch.no_grad():
        Hc = enc(Xc_t).numpy().astype(np.float64)
        mu_pred = head(torch.tensor(Hc, dtype=torch.float32)).numpy().ravel() * ys + ym
    quad = np.einsum("ij,jk,ik->i", Hc, Vinv, Hc)
    ucb = alpha_ucb * ys * np.sqrt(np.maximum(quad, 0.0))
    return (mu_pred + ucb).reshape(T, K)


def pack_passive_metrics(ds: Mapping[str, Any], preds: Mapping[str, np.ndarray], dag: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    m_dir = S.reg_metrics(ds["y_inv_dir"], preds["inv_dir"])
    m_sf = S.reg_metrics(ds["y_inv_sf"], preds["inv_sf"])
    m_iid = S.reg_metrics(ds["y_iid"], preds["iid"])
    rec: Dict[str, Any] = {
        "inv_dir": m_dir,
        "inv_sf": m_sf,
        "iid": m_iid,
        "shortcut_gap_dir": round(m_dir["rmse"] - m_iid["rmse"], 6),
        "shortcut_gap_sf": round(m_sf["rmse"] - m_iid["rmse"], 6),
    }
    if "inv_mh" in preds and "y_inv_mh" in ds:
        rec["inv_mh"] = S.reg_metrics(ds["y_inv_mh"], preds["inv_mh"])
    if dag is not None:
        rec["dag"] = dag
    return rec
