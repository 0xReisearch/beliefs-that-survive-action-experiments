"""Statistical evaluation and numeric validation helpers for experiment scorecards.

Uses Python standard library primitives with optional numpy/scipy acceleration.
"""

from __future__ import annotations

import math
import random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

try:
    from scipy import stats as _scipy_stats  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _scipy_stats = None


def assert_finite(obj: Any, path: str = "$") -> None:
    """Recursively verify that every floating-point value is finite (RFC-8259)."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float at {path}: {obj!r}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_finite(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_finite(item, f"{path}[{idx}]")


def round_finite(val: Any, digits: int = 6) -> Optional[float]:
    """Round a finite number to `digits` decimal places, normalizing -0.0 to 0.0."""
    if val is None:
        return None
    if isinstance(val, bool):
        raise ValueError(f"Expected real number, got bool {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite number encountered: {val!r}")
    out = round(fv, digits)
    return 0.0 if out == 0.0 else out


def mean_sd(values: Sequence[float]) -> Tuple[float, float]:
    """Return (mean, sample_sd) over a non-empty sequence of finite floats."""
    xs = [float(v) for v in values]
    n = len(xs)
    if n == 0:
        raise ValueError("mean_sd requires a non-empty sequence.")
    for x in xs:
        if not math.isfinite(x):
            raise ValueError(f"Non-finite value in mean_sd: {x!r}")
    mu = sum(xs) / float(n)
    if n == 1:
        return mu, 0.0
    var = sum((x - mu) ** 2 for x in xs) / float(n - 1)
    return mu, math.sqrt(max(0.0, var))


def tail_cvar(
    values: Sequence[float],
    alpha: float = 0.10,
    *,
    tail: str = "lower",
) -> float:
    """Compute empirical Conditional Value-at-Risk (tail mean) at level `alpha`.

    Parameters
    ----------
    values:
        Non-empty sequence of finite observations.
    alpha:
        Tail probability in (0, 1], e.g. 0.10 for CVaR10.
    tail:
        'lower' for lower-tail mean (utility/payoff) or 'upper' for upper-tail mean (loss/cost).
    """
    xs = [float(v) for v in values]
    if not xs:
        raise ValueError("tail_cvar requires a non-empty sequence.")
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"alpha must lie in (0, 1], got {alpha!r}")
    if tail not in {"lower", "upper"}:
        raise ValueError(f"tail must be 'lower' or 'upper', got {tail!r}")
    xs.sort(reverse=(tail == "upper"))
    k = max(1, int(math.ceil(float(alpha) * len(xs))))
    return sum(xs[:k]) / float(k)


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """Return (mean_delta, ci_low, ci_high) for paired differences `a[i] - b[i]`."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("paired_bootstrap_ci requires equal-length non-empty sequences.")
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    n = len(diffs)
    mean_delta = sum(diffs) / float(n)
    rng = random.Random(int(seed))
    boot_means: List[float] = []
    for _ in range(int(n_boot)):
        acc = 0.0
        for _ in range(n):
            acc += diffs[rng.randrange(n)]
        boot_means.append(acc / float(n))
    boot_means.sort()
    lo_idx = max(0, min(len(boot_means) - 1, int(math.floor((alpha / 2.0) * (len(boot_means) - 1)))))
    hi_idx = max(0, min(len(boot_means) - 1, int(math.ceil((1.0 - alpha / 2.0) * (len(boot_means) - 1)))))
    return mean_delta, boot_means[lo_idx], boot_means[hi_idx]


def wilcoxon_signed_rank_pvalue(
    a: Sequence[float],
    b: Sequence[float],
    *,
    alternative: str = "two-sided",
) -> float:
    """Compute paired Wilcoxon signed-rank p-value (exact when supported)."""
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("wilcoxon_signed_rank_pvalue requires equal-length non-empty sequences.")
    diffs = [float(x) - float(y) for x, y in zip(a, b)]
    nz = [d for d in diffs if abs(d) > 1e-15]
    if not nz:
        return 1.0
    if _scipy_stats is not None:
        method = "exact" if len(nz) <= 25 and len(set(abs(d) for d in nz)) == len(nz) else "auto"
        res = _scipy_stats.wilcoxon(nz, alternative=alternative, method=method)
        p = float(res.pvalue)
        return min(1.0, max(0.0, p)) if math.isfinite(p) else 1.0

    # Pure-stdlib normal approximation fallback when scipy is absent
    n = len(nz)
    abs_sorted = sorted((abs(d), 1 if d > 0 else -1) for d in nz)
    ranks: List[Tuple[float, int]] = []
    idx = 0
    while idx < n:
        j = idx
        while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[idx][0]) <= 1e-15:
            j += 1
        avg_rank = 0.5 * (idx + 1 + j + 1)
        for k in range(idx, j + 1):
            ranks.append((avg_rank, abs_sorted[k][1]))
        idx = j + 1
    w_plus = sum(r for r, s in ranks if s > 0)
    mu = n * (n + 1) / 4.0
    sigma = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma <= 0.0:
        return 1.0
    z = (w_plus - mu) / sigma
    if alternative == "greater":
        p = 0.5 * math.erfc(z / math.sqrt(2.0))
    elif alternative == "less":
        p = 0.5 * math.erfc(-z / math.sqrt(2.0))
    else:
        p = math.erfc(abs(z) / math.sqrt(2.0))
    return min(1.0, max(0.0, p))


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Apply step-down Holm-Bonferroni family-wise error adjustment."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_raw) in enumerate(indexed):
        factor = m - rank_idx
        val = min(1.0, max(running_max, p_raw * factor))
        running_max = val
        adjusted[orig_idx] = val
    return adjusted


def model_confidence_set(
    losses_by_arm: Mapping[str, Sequence[float]],
    *,
    alpha: float = 0.10,
    n_boot: int = 2000,
    seed: int = 0,
) -> List[str]:
    """Compute the Hansen-Lunde-Nason Model Confidence Set (lower loss is better)."""
    arms = list(losses_by_arm.keys())
    if len(arms) <= 1:
        return arms
    n = len(losses_by_arm[arms[0]])
    if n < 2:
        return arms
    loss_map: Dict[str, List[float]] = {a: [float(x) for x in losses_by_arm[a]] for a in arms}
    for a, vals in loss_map.items():
        if len(vals) != n:
            raise ValueError(f"Mismatched sample count for arm {a!r}: {len(vals)} != {n}")

    rng = random.Random(int(seed))
    boot_indices = [[rng.randrange(n) for _ in range(n)] for _ in range(int(n_boot))]
    active = list(arms)

    while len(active) > 1:
        k = len(active)
        mean_loss = {a: sum(loss_map[a]) / float(n) for a in active}
        mean_all = sum(mean_loss.values()) / float(k)
        rel_loss = {a: mean_loss[a] - mean_all for a in active}

        # Pairwise difference variance estimate via bootstrap
        boot_rel: Dict[str, List[float]] = {a: [] for a in active}
        for idxs in boot_indices:
            b_means = {a: sum(loss_map[a][i] for i in idxs) / float(n) for a in active}
            b_all = sum(b_means.values()) / float(k)
            for a in active:
                boot_rel[a].append((b_means[a] - b_all) - rel_loss[a])

        t_stats: Dict[str, float] = {}
        se_map: Dict[str, float] = {}
        for a in active:
            bvals = boot_rel[a]
            var_b = sum(v * v for v in bvals) / float(max(1, len(bvals)))
            se = math.sqrt(var_b)
            se_map[a] = se
            t_stats[a] = (rel_loss[a] / se) if se > 1e-12 else (float("inf") if rel_loss[a] > 1e-12 else 0.0)

        t_max = max(t_stats.values())
        boot_tmax: List[float] = []
        for b_idx in range(len(boot_indices)):
            b_best = float("-inf")
            for a in active:
                se = se_map[a]
                if se > 1e-12:
                    t_b = boot_rel[a][b_idx] / se
                    if t_b > b_best:
                        b_best = t_b
            boot_tmax.append(b_best if math.isfinite(b_best) else 0.0)

        p_val = sum(1 for tb in boot_tmax if tb >= t_max) / float(len(boot_tmax))
        if p_val >= alpha:
            break
        worst = max(active, key=lambda a: (t_stats[a], mean_loss[a]))
        active.remove(worst)

    return sorted(active, key=lambda a: sum(loss_map[a]) / float(n))
