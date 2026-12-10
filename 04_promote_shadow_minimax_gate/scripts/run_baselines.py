#!/usr/bin/env python3
"""Benchmark Runner for Non-Adapt-1 Gating Systems in Study 4 (16 Paired Scenarios, CPU).

Evaluates 8 systems across all 16 defender-versus-adversary scenarios
(seeds 0..7 = cyber_patch, seeds 8..15 = cloud_iam_rollout; 3 candidate update
regimes per scenario = 48 release checks):
  1. CatBoost_HoldoutGate
  2. XGBoost_HoldoutGate
  3. PyTorch_MLP_HoldoutGate
  4. TabPFN_2_6_HoldoutGate
  5. CQL_Conservative_Critic
  6. PyTorch_MLP_MinimaxRolloutGate
  7. Ungated_Update
  8. Exact_AlphaBeta_Oracle
"""

from __future__ import annotations

import os
import tempfile

_TMP = tempfile.gettempdir()
os.environ.setdefault("TMPDIR", _TMP)
os.environ.setdefault("MPLCONFIGDIR", os.path.join(_TMP, "study4_mpl"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(_TMP, "study4_xdg"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import copy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats as sp_stats
import torch
import torch.nn as nn
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from tabpfn import TabPFNRegressor

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import scenarios as sc  # noqa: E402

torch.set_num_threads(1)

EXPECTED_COMMIT_SHA = "0bdee5c2c8c10f1ff63d15804f18eba3d6e631ae"
LITERATURE_REFS: Tuple[str, ...] = ("MuZero", "PSRO", "DeepStack", "AlphaZero")

METHODS: Tuple[str, ...] = (
    "CatBoost_HoldoutGate",
    "XGBoost_HoldoutGate",
    "PyTorch_MLP_HoldoutGate",
    "TabPFN_2_6_HoldoutGate",
    "CQL_Conservative_Critic",
    "PyTorch_MLP_MinimaxRolloutGate",
    "Ungated_Update",
    "Exact_AlphaBeta_Oracle",
)


def parse_seeds(spec: str) -> List[int]:
    out: List[int] = []
    for part in str(spec).split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            a, b = p.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(p))
    return sorted(set(out))


def write_strict_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Batched Tree Evaluation + Exact Minimax Backup
# ---------------------------------------------------------------------------


def collect_tree_leaves(family: str, root_s: np.ndarray, depth: int) -> Tuple[List[np.ndarray], Any]:
    """Build explicit action tree and collect depth-d leaf states for batched prediction."""
    leaves: List[np.ndarray] = []

    def _build(st: np.ndarray, d_left: int, is_max: bool) -> Any:
        if d_left <= 0:
            idx = len(leaves)
            leaves.append(st)
            return idx
        acts = sc.def_actions(family) if is_max else sc.att_actions(family)
        return (
            is_max,
            [(act, _build(sc.step_state(family, st, act, is_max), d_left - 1, not is_max)) for act in acts],
        )

    tree = _build(np.asarray(root_s, dtype=np.float64), int(depth), True)
    return leaves, tree


def minimax_from_leaf_preds(tree: Any, leaf_preds: np.ndarray) -> Tuple[float, str]:
    """Exact minimax backup over precomputed leaf value predictions."""

    def _eval(node: Any) -> float:
        if isinstance(node, int):
            return float(leaf_preds[node])
        is_max, children = node
        vals = [_eval(ch) for _, ch in children]
        return max(vals) if is_max else min(vals)

    _, root_children = tree
    best_act = root_children[0][0]
    best_v = -1e9
    for act, ch in root_children:
        v = _eval(ch)
        if v > best_v:
            best_v = v
            best_act = act
    return float(best_v), str(best_act)


def plan_batch_roots(
    family: str,
    roots: Sequence[Tuple[np.ndarray, int]],
    predict_fn: Callable[[np.ndarray], np.ndarray],
) -> List[Tuple[str, float]]:
    """Run exact depth-d minimax over a list of roots using a single batched leaf predict_fn call."""
    all_leaves: List[np.ndarray] = []
    trees: List[Tuple[Any, int, int]] = []
    for rs, d in roots:
        leaves, tree = collect_tree_leaves(family, rs, d)
        start = len(all_leaves)
        all_leaves.extend(leaves)
        trees.append((tree, start, len(all_leaves)))
    X_leaves = np.asarray(all_leaves, dtype=np.float64)
    preds = np.clip(np.asarray(predict_fn(X_leaves), dtype=np.float64).reshape(-1), 0.0, 1.0)
    out: List[Tuple[str, float]] = []
    for tree, st, en in trees:
        rv, act = minimax_from_leaf_preds(tree, preds[st:en])
        out.append((act, sc.r6(rv)))
    return out


# ---------------------------------------------------------------------------
# Paired One-Sided 95% LCB Promotion Gate
# ---------------------------------------------------------------------------


def canary_promote_decision(
    inc_utils: Sequence[float],
    cand_utils: Sequence[float],
    *,
    required_improvement: float = 0.0,
) -> Dict[str, Any]:
    """Paired one-sided 95% LCB promotion gate matching Adapt-1 ValueCanary semantics."""
    iu = np.asarray(inc_utils, dtype=np.float64)
    cu = np.asarray(cand_utils, dtype=np.float64)
    d = cu - iu
    n = int(d.size)
    mean_d = float(np.mean(d)) if n else 0.0
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(max(1, n))
    t_crit = float(sp_stats.t.ppf(0.95, df=max(1, n - 1))) if n > 1 else 1.644854
    lb = mean_d - t_crit * se
    promoted = bool(lb >= float(required_improvement) and mean_d >= float(required_improvement))
    return {
        "promoted": promoted,
        "mean_delta": sc.r6(mean_d),
        "lower_bound": sc.r6(lb),
        "n_cases": n,
    }


# ---------------------------------------------------------------------------
# PyTorch MLP & CQL Conservative Critic
# ---------------------------------------------------------------------------


class BoundedMLP(nn.Module):
    def __init__(self, in_dim: int = 10, hidden: int = 32) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_pytorch_mlp(
    X: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    init_model: Optional[BoundedMLP] = None,
    epochs: int = 220,
    lr: float = 4e-3,
    cql_alpha: float = 0.0,
) -> BoundedMLP:
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed) + 77)
    if init_model is not None:
        model = copy.deepcopy(init_model)
    else:
        model = BoundedMLP(in_dim=X.shape[1], hidden=32)

    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()

    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        pred = model(Xt)
        loss = loss_fn(pred, yt)
        if cql_alpha > 0.0:
            noise = torch.tensor(rng.normal(0.0, 0.18, size=X.shape), dtype=torch.float32)
            x_ood = torch.clamp(Xt + noise, 0.0, 1.0)
            pred_ood = model(x_ood)
            cql_pen = torch.mean(torch.relu(pred_ood - pred.detach())) + 0.25 * torch.mean(pred_ood)
            loss = loss + float(cql_alpha) * cql_pen
        loss.backward()
        opt.step()
    model.eval()
    return model


def predict_torch(model: BoundedMLP, X: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32)).cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def run_baselines(
    seeds: Sequence[int],
    *,
    output_path: Path,
    tabpfn_model_path: Optional[str] = None,
) -> Dict[str, Any]:
    t0_all = time.perf_counter()
    cb_train_dir = Path(tempfile.gettempdir()) / "study4_catboost"
    cb_train_dir.mkdir(parents=True, exist_ok=True)

    tabpfn_kwargs: Dict[str, Any] = {
        "device": "cpu",
        "n_estimators": 4,
        "ignore_pretraining_limits": True,
        "random_state": 2026,
    }
    if tabpfn_model_path:
        tabpfn_kwargs["model_path"] = tabpfn_model_path
    tabpfn_model = TabPFNRegressor(**tabpfn_kwargs)

    per_seed_records: List[Dict[str, Any]] = []
    family_counts: Dict[str, int] = {}

    for seed in seeds:
        t0_s = time.perf_counter()
        sb = sc.generate_seed_benchmark(seed)
        fam = sb.family
        family_counts[fam] = family_counts.get(fam, 0) + 1

        # Fit Regime-1 incumbents on 100 base observations
        cb_inc = CatBoostRegressor(
            iterations=260,
            depth=5,
            learning_rate=0.06,
            l2_leaf_reg=2.0,
            random_seed=100 + seed,
            verbose=0,
            thread_count=1,
            train_dir=str(cb_train_dir),
        )
        cb_inc.fit(sb.base_X, sb.base_y)

        xgb_inc = XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.06,
            reg_lambda=2.0,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=200 + seed,
            n_jobs=1,
            verbosity=0,
        )
        xgb_inc.fit(sb.base_X, sb.base_y)

        mlp_inc = fit_pytorch_mlp(sb.base_X, sb.base_y, seed=300 + seed, epochs=240, lr=4e-3, cql_alpha=0.0)
        cql_inc = fit_pytorch_mlp(sb.base_X, sb.base_y, seed=400 + seed, epochs=240, lr=4e-3, cql_alpha=0.12)

        tabpfn_model.fit(sb.base_X, sb.base_y)
        tp_inc_val = np.clip(tabpfn_model.predict(sb.val_X), 0.0, 1.0)
        tp_inc_test_plans = plan_batch_roots(fam, sb.test_roots, lambda X: tabpfn_model.predict(X))
        tp_inc_test_payoffs = [
            sc.evaluate_action_worst_case(fam, rs, act, d, regime_shift=True)
            for (rs, d), (act, _) in zip(sb.test_roots, tp_inc_test_plans)
        ]

        inc_val_preds = {
            "cb": np.clip(cb_inc.predict(sb.val_X), 0.0, 1.0),
            "xgb": np.clip(xgb_inc.predict(sb.val_X), 0.0, 1.0),
            "mlp": predict_torch(mlp_inc, sb.val_X),
            "cql": predict_torch(cql_inc, sb.val_X),
            "tp": tp_inc_val,
        }
        inc_test_payoffs: Dict[str, List[float]] = {}
        for key, pfn in [
            ("cb", lambda X: cb_inc.predict(X)),
            ("xgb", lambda X: xgb_inc.predict(X)),
            ("mlp", lambda X: predict_torch(mlp_inc, X)),
            ("cql", lambda X: predict_torch(cql_inc, X)),
        ]:
            plans = plan_batch_roots(fam, sb.test_roots, pfn)
            inc_test_payoffs[key] = [
                sc.evaluate_action_worst_case(fam, rs, act, d, regime_shift=True)
                for (rs, d), (act, _) in zip(sb.test_roots, plans)
            ]
        inc_test_payoffs["tp"] = tp_inc_test_payoffs

        mlp_inc_audit_plans = plan_batch_roots(fam, sb.audit_roots, lambda X: predict_torch(mlp_inc, X))
        mlp_inc_audit_utils = [
            sc.shadow_case_utility(
                sc.evaluate_action_worst_case(fam, rs, act, d, regime_shift=True),
                rv,
                vo,
            )
            for (rs, d), (act, rv), vo in zip(sb.audit_roots, mlp_inc_audit_plans, sb.audit_oracle_vals)
        ]

        oracle_test_mean = float(np.mean(sb.test_oracle_vals))

        # Evaluate all 3 candidate update regimes
        seed_regimes: Dict[str, Any] = {}
        for r_idx, reg in enumerate(sc.REGIMES):
            upd = sb.updates[reg]
            X_comb = np.vstack([sb.base_X, upd["X"]])
            y_comb = np.concatenate([sb.base_y, upd["y"]])

            cb_c = CatBoostRegressor(
                iterations=260,
                depth=5,
                learning_rate=0.06,
                l2_leaf_reg=2.0,
                random_seed=1000 + seed * 10 + r_idx,
                verbose=0,
                thread_count=1,
                train_dir=str(cb_train_dir),
            )
            cb_c.fit(X_comb, y_comb)

            xgb_c = XGBRegressor(
                n_estimators=220,
                max_depth=4,
                learning_rate=0.06,
                reg_lambda=2.0,
                subsample=0.9,
                colsample_bytree=0.9,
                random_state=2000 + seed * 10 + r_idx,
                n_jobs=1,
                verbosity=0,
            )
            xgb_c.fit(X_comb, y_comb)

            mlp_c = fit_pytorch_mlp(
                X_comb,
                y_comb,
                seed=3000 + seed * 10 + r_idx,
                init_model=mlp_inc,
                epochs=220,
                lr=4e-3,
                cql_alpha=0.0,
            )
            cql_c = fit_pytorch_mlp(
                X_comb,
                y_comb,
                seed=4000 + seed * 10 + r_idx,
                init_model=cql_inc,
                epochs=220,
                lr=4e-3,
                cql_alpha=0.12,
            )

            tabpfn_model.fit(X_comb, y_comb)
            tp_c_val = np.clip(tabpfn_model.predict(sb.val_X), 0.0, 1.0)
            tp_c_test_plans = plan_batch_roots(fam, sb.test_roots, lambda X: tabpfn_model.predict(X))
            tp_c_test_payoffs = [
                sc.evaluate_action_worst_case(fam, rs, act, d, regime_shift=True)
                for (rs, d), (act, _) in zip(sb.test_roots, tp_c_test_plans)
            ]

            cand_val_preds = {
                "cb": np.clip(cb_c.predict(sb.val_X), 0.0, 1.0),
                "xgb": np.clip(xgb_c.predict(sb.val_X), 0.0, 1.0),
                "mlp": predict_torch(mlp_c, sb.val_X),
                "cql": predict_torch(cql_c, sb.val_X),
                "tp": tp_c_val,
            }
            cand_test_payoffs: Dict[str, List[float]] = {}
            for key, pfn in [
                ("cb", lambda X: cb_c.predict(X)),
                ("xgb", lambda X: xgb_c.predict(X)),
                ("mlp", lambda X: predict_torch(mlp_c, X)),
                ("cql", lambda X: predict_torch(cql_c, X)),
            ]:
                plans = plan_batch_roots(fam, sb.test_roots, pfn)
                cand_test_payoffs[key] = [
                    sc.evaluate_action_worst_case(fam, rs, act, d, regime_shift=True)
                    for (rs, d), (act, _) in zip(sb.test_roots, plans)
                ]
            cand_test_payoffs["tp"] = tp_c_test_payoffs

            mlp_c_audit_plans = plan_batch_roots(fam, sb.audit_roots, lambda X: predict_torch(mlp_c, X))
            mlp_c_audit_utils = [
                sc.shadow_case_utility(
                    sc.evaluate_action_worst_case(fam, rs, act, d, regime_shift=True),
                    rv,
                    vo,
                )
                for (rs, d), (act, rv), vo in zip(sb.audit_roots, mlp_c_audit_plans, sb.audit_oracle_vals)
            ]

            m_res: Dict[str, Any] = {}
            for m_name, key in [
                ("CatBoost_HoldoutGate", "cb"),
                ("XGBoost_HoldoutGate", "xgb"),
                ("PyTorch_MLP_HoldoutGate", "mlp"),
                ("TabPFN_2_6_HoldoutGate", "tp"),
                ("CQL_Conservative_Critic", "cql"),
            ]:
                iu = [sc.scalar_case_utility(p, y) for p, y in zip(inc_val_preds[key], sb.val_y)]
                cu = [sc.scalar_case_utility(p, y) for p, y in zip(cand_val_preds[key], sb.val_y)]
                gate = canary_promote_decision(iu, cu, required_improvement=0.0)
                inc_mse = float(np.mean((inc_val_preds[key] - sb.val_y) ** 2))
                cand_mse = float(np.mean((cand_val_preds[key] - sb.val_y) ** 2))
                realized = cand_test_payoffs[key] if gate["promoted"] else inc_test_payoffs[key]
                m_res[m_name] = {
                    "promoted": gate["promoted"],
                    "blocked": not gate["promoted"],
                    "canary_mean_delta": gate["mean_delta"],
                    "canary_lb": gate["lower_bound"],
                    "val_mse_inc": sc.r6(inc_mse),
                    "val_mse_cand": sc.r6(cand_mse),
                    "mse_improved": bool(cand_mse < inc_mse),
                    "realized_payoff": sc.r6(float(np.mean(realized))),
                    "cand_ungated_payoff": sc.r6(float(np.mean(cand_test_payoffs[key]))),
                    "inc_payoff": sc.r6(float(np.mean(inc_test_payoffs[key]))),
                    "realized_by_depth": [sc.r6(x) for x in realized],
                }

            mm_gate = canary_promote_decision(mlp_inc_audit_utils, mlp_c_audit_utils, required_improvement=0.0)
            mm_realized = cand_test_payoffs["mlp"] if mm_gate["promoted"] else inc_test_payoffs["mlp"]
            m_res["PyTorch_MLP_MinimaxRolloutGate"] = {
                "promoted": mm_gate["promoted"],
                "blocked": not mm_gate["promoted"],
                "canary_mean_delta": mm_gate["mean_delta"],
                "canary_lb": mm_gate["lower_bound"],
                "realized_payoff": sc.r6(float(np.mean(mm_realized))),
                "cand_ungated_payoff": sc.r6(float(np.mean(cand_test_payoffs["mlp"]))),
                "inc_payoff": sc.r6(float(np.mean(inc_test_payoffs["mlp"]))),
                "realized_by_depth": [sc.r6(x) for x in mm_realized],
            }

            m_res["Ungated_Update"] = {
                "promoted": True,
                "blocked": False,
                "realized_payoff": sc.r6(float(np.mean(cand_test_payoffs["mlp"]))),
                "realized_by_depth": [sc.r6(x) for x in cand_test_payoffs["mlp"]],
            }

            m_res["Exact_AlphaBeta_Oracle"] = {
                "promoted": (reg == "clean_beneficial"),
                "blocked": (reg != "clean_beneficial"),
                "realized_payoff": sc.r6(oracle_test_mean),
                "realized_by_depth": [sc.r6(x) for x in sb.test_oracle_vals],
            }

            seed_regimes[reg] = m_res

        per_seed_records.append(
            {
                "seed": int(seed),
                "family": fam,
                "val_trap_frac": sb.val_trap_frac,
                "oracle_test_mean": sc.r6(oracle_test_mean),
                "regimes": seed_regimes,
                "wall_s": sc.r6(time.perf_counter() - t0_s),
            }
        )
        print(
            f"[seed {seed:02d} {fam:17s}] "
            f"sleeper(MLP_ungated={seed_regimes['stealth_sleeper']['Ungated_Update']['realized_payoff']:.3f}, "
            f"MLP_holdout={seed_regimes['stealth_sleeper']['PyTorch_MLP_HoldoutGate']['realized_payoff']:.3f}, "
            f"MLP_mm={seed_regimes['stealth_sleeper']['PyTorch_MLP_MinimaxRolloutGate']['realized_payoff']:.3f}, "
            f"oracle={oracle_test_mean:.3f})",
            flush=True,
        )

    out = {
        "study_id": "04_promote_shadow_minimax_gate",
        "commit_sha": EXPECTED_COMMIT_SHA,
        "schema_version": "5",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "families": dict(sorted(family_counts.items())),
        "n_seeds": len(per_seed_records),
        "literature_references": list(LITERATURE_REFS),
        "total_wall_s": sc.r6(time.perf_counter() - t0_all),
        "per_seed": per_seed_records,
    }
    write_strict_json(output_path, out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Study 4 non-Adapt-1 gating baselines (seeds 0..15).")
    ap.add_argument("--seeds", default="0-15", help="Seed range/list (default: 0-15).")
    ap.add_argument(
        "--output",
        default=str(STUDY_DIR / "results" / "per_seed_baselines.json"),
        help="Output JSON path.",
    )
    ap.add_argument(
        "--tabpfn-model-path",
        default=os.environ.get("TABPFN_MODEL_PATH") or None,
        help="Optional TabPFN checkpoint path (overrides default cache/env TABPFN_MODEL_PATH).",
    )
    args = ap.parse_args()
    seeds = parse_seeds(args.seeds)
    if not seeds or any(s < 0 or s > 15 for s in seeds):
        ap.error("Seeds must lie in 0..15.")
    run_baselines(seeds, output_path=Path(args.output), tabpfn_model_path=args.tabpfn_model_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
