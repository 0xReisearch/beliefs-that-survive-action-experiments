"""Shared runtime, statistical, and Adapt-1 harness helpers for Study 2A and Study 2B."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
REPO_ROOT = STUDY_DIR.parent
DATA_DIR = STUDY_DIR / "data"
RESULTS_DIR = STUDY_DIR / "results"

for _path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from common.adapt1_client import (  # noqa: E402
    Adapt1Client,
    assert_lowercase_actions,
    sanitize_json,
)
from common.adapt1_harness import (  # noqa: E402
    APIStatusError,
    Adapt1HarnessError,
    Adapt1LiveHarness,
    AtomicResumeCache,
    BudgetExceededError,
    MonotonicUTCClock,
    loads_strict_json,
    omit_missing_query_values,
    round6,
    write_strict_json_atomic,
)
from common.adapt1_recipes import (  # noqa: E402
    assert_no_http_207,
    managed_temp_domain,
)
from common.env import (  # noqa: E402
    EXPECTED_SCHEMA_VERSION,
    build_runtime_stamp,
    get_cache_dir,
    resolve_api_config,
    utc_now_iso,
)
from common.stats import (  # noqa: E402
    assert_finite,
    holm_bonferroni as common_holm_bonferroni,
    paired_bootstrap_ci as common_paired_bootstrap_ci,
    tail_cvar,
    wilcoxon_signed_rank_pvalue,
)

import numpy as np  # noqa: E402
from scipy import stats as sp_stats  # noqa: E402

def configure_runtime_env(cache_subdir: str) -> Path:
    """Configure deterministic single-thread BLAS and portable cache directories."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    cache_root = get_cache_dir(cache_subdir)
    mpl_dir = cache_root / "mpl"
    tmp_dir = cache_root / "tmp"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("TMPDIR", str(tmp_dir))
    return cache_root


def _load_reference_build_fields(reference_receipt: Optional[Path]) -> Dict[str, Optional[str]]:
    if reference_receipt is None or not Path(reference_receipt).is_file():
        return {
            "commit_sha": None,
            "schema_version": str(EXPECTED_SCHEMA_VERSION),
            "source_fingerprint": None,
        }
    doc = loads_strict_json(Path(reference_receipt).read_text(encoding="utf-8"))
    return {
        "commit_sha": str(doc.get("commit_sha") or "").strip() or None,
        "schema_version": str(doc.get("schema_version") or EXPECTED_SCHEMA_VERSION).strip(),
        "source_fingerprint": str(doc.get("source_fingerprint") or "").strip() or None,
    }


def runtime_build_stamp(
    h: Adapt1LiveHarness,
    *,
    reference_receipt: Optional[Path] = None,
) -> Dict[str, Any]:
    """Stamp runtime build metadata via common.env.build_runtime_stamp."""
    ref = _load_reference_build_fields(reference_receipt)
    return build_runtime_stamp(
        h.version_payload,
        expected_commit_sha=ref["commit_sha"],
        expected_schema_version=str(ref["schema_version"] or EXPECTED_SCHEMA_VERSION),
        expected_source_fingerprint=ref["source_fingerprint"],
        dry_run=h.dry_run,
    )


def receipt_build_stamp(receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """Propagate recorded build metadata from a live episode receipt into a scorecard."""
    commit_sha = str(receipt.get("commit_sha") or "").strip()
    commit_sha_short = str(receipt.get("commit_sha_short") or (commit_sha[:12] if commit_sha else "")).strip()
    schema_version = str(receipt.get("schema_version") or EXPECTED_SCHEMA_VERSION).strip()
    stamp: Dict[str, Any] = {
        "commit_sha": commit_sha,
        "commit_sha_short": commit_sha_short,
        "schema_version": schema_version,
    }
    if receipt.get("expected_commit_sha"):
        exp_sha = str(receipt["expected_commit_sha"]).strip()
        stamp["expected_commit_sha"] = exp_sha
        stamp["expected_commit_sha_short"] = exp_sha[:12]
    sfp = str(receipt.get("source_fingerprint") or "").strip()
    if sfp:
        stamp["source_fingerprint"] = sfp
    return stamp


def make_live_harness(
    *,
    domain_prefix: str,
    hard_call_cap: int,
    cache_subdir: str,
    dry_run: bool,
    timeout_s: float = 75.0,
    seed: int = 20261209,
    quiet: bool = False,
) -> Adapt1LiveHarness:
    """Instantiate Adapt1LiveHarness using unified ADAPT1_API_KEY / ADAPT1_BASE_URL."""
    out_dir = get_cache_dir(cache_subdir) / ("dry_run" if dry_run else "live")
    out_dir.mkdir(parents=True, exist_ok=True)
    api_key: Optional[str] = None
    api_base: Optional[str] = None
    if not dry_run:
        api_key, api_base = resolve_api_config()
    return Adapt1LiveHarness(
        domain_prefix=domain_prefix,
        hard_call_cap=int(hard_call_cap),
        output_dir=out_dir,
        dry_run=bool(dry_run),
        api_key=api_key,
        api_base=api_base,
        timeout_s=float(timeout_s),
        seed=int(seed),
        quiet=bool(quiet),
    )


def verify_build_pin(
    h: Adapt1LiveHarness,
    *,
    reference_receipt: Optional[Path] = None,
) -> None:
    """Warn if connected server build differs from recorded reference build; enforce schema_version."""
    if h.dry_run:
        return
    ref = _load_reference_build_fields(reference_receipt)
    exp_sha = ref["commit_sha"]
    if h.commit_sha and exp_sha and not str(h.commit_sha).lower().startswith(exp_sha[:12].lower()):
        warnings.warn(
            f"Server commit_sha {h.commit_sha!r} differs from recorded reference {exp_sha[:12]!r}; "
            "recording server commit_sha and expected_commit_sha separately.",
            UserWarning,
            stacklevel=2,
        )
    if h.schema_version and str(h.schema_version) != EXPECTED_SCHEMA_VERSION:
        raise Adapt1HarnessError(
            f"Unexpected schema_version {h.schema_version!r}; expected {EXPECTED_SCHEMA_VERSION!r}."
        )


def r6(val: float) -> float:
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float encountered: {val!r}")
    out = round(fv, 6)
    return 0.0 if out == 0.0 else out


def clip01(val: float) -> float:
    return 0.0 if val < 0.0 else (1.0 if val > 1.0 else float(val))


def det_rng(*tokens: Any) -> np.random.Generator:
    raw = "|".join(str(t) for t in tokens).encode("utf-8")
    digest = hashlib.sha256(raw).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "little"))


def find_nested_dict(obj: Any, keys: Sequence[str]) -> Optional[Mapping[str, Any]]:
    if isinstance(obj, Mapping):
        for k in keys:
            v = obj.get(k)
            if isinstance(v, Mapping):
                return v
        for v in obj.values():
            found = find_nested_dict(v, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_nested_dict(item, keys)
            if found is not None:
                return found
    return None


def compute_cvar_10(values: Sequence[float]) -> float:
    """Lower-tail CVaR at alpha=0.10 (higher is safer for net USD payoffs)."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    if arr.size == 0:
        return 0.0
    return round(float(tail_cvar(arr.tolist(), alpha=0.10, tail="lower")), 2)


def paired_bootstrap_ci(
    diffs: Sequence[float],
    *,
    n_boot: int = 4000,
    alpha: float = 0.05,
    seed: int = 20261209,
    digits: int = 6,
) -> Tuple[float, float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    m = float(np.mean(arr))
    if arr.size == 1 or float(np.std(arr)) < 1e-12:
        rv = round(m, digits)
        return rv, rv, rv
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return round(m, digits), round(lo, digits), round(hi, digits)


def wilcoxon_two_sided(a: Sequence[float], b: Sequence[float]) -> float:
    da = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    nz = da[np.abs(da) > 1e-12]
    if nz.size == 0:
        return 1.0
    if nz.size < 3:
        return r6(min(1.0, 2.0 * (0.5 ** nz.size)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = sp_stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox")
    pv = float(res.pvalue)
    return 1.0 if not math.isfinite(pv) else r6(max(0.0, min(1.0, pv)))


def holm_bonferroni(pvals: Sequence[float]) -> List[float]:
    return [r6(p) for p in common_holm_bonferroni(pvals)]


def compute_mcs_90(
    scores_by_arm: Mapping[str, Sequence[float]],
    *,
    higher_is_better: bool = True,
    alpha: float = 0.10,
    n_boot: int = 2000,
    seed: int = 20261209,
) -> Dict[str, Any]:
    """Hansen-Lunde-Nason (2011) Model Confidence Set (T_max, paired bootstrap, alpha=0.10)."""
    arms = sorted(scores_by_arm.keys())
    if not arms:
        return {"alpha": alpha, "survivors": [], "p_values": {}}
    mat = np.vstack([np.asarray(scores_by_arm[a], dtype=np.float64) for a in arms])
    losses = -mat if higher_is_better else mat
    n = losses.shape[1]
    if len(arms) == 1 or n < 2:
        return {"alpha": alpha, "survivors": list(arms), "p_values": {a: 1.0 for a in arms}}

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    active = list(range(len(arms)))
    p_mcs: Dict[str, float] = {}
    run_p = 0.0

    while len(active) > 1:
        sub = losses[active, :]
        avg = np.mean(sub, axis=0, keepdims=True)
        d = sub - avg
        d_bar = np.mean(d, axis=1)
        d_cent = d - d_bar[:, None]
        d_boot = np.mean(d_cent[:, boot_idx], axis=2)
        se = np.std(d_boot, axis=1, ddof=1)
        safe_se = np.where(se > 1e-12, se, 1e-12)
        t_obs = np.where(se > 1e-12, d_bar / safe_se, np.where(d_bar > 1e-12, 1e6, 0.0))
        t_boot = np.where(se[:, None] > 1e-12, d_boot / safe_se[:, None], 0.0)
        tmax_obs = float(np.max(t_obs))
        tmax_boot = np.max(t_boot, axis=0)
        pval = float(np.mean(tmax_boot >= tmax_obs - 1e-12))
        run_p = max(run_p, pval)
        worst = int(np.argmax(t_obs))
        p_mcs[arms[active[worst]]] = r6(min(1.0, run_p))
        active.pop(worst)

    p_mcs[arms[active[0]]] = 1.0
    survivors = sorted(a for a in arms if p_mcs[a] >= alpha)
    return {"alpha": alpha, "survivors": survivors, "p_values": p_mcs}


def compute_sample_efficiency_crossover(
    ckpt_pairs: Sequence[Tuple[int, float]],
    target_score: float,
) -> Dict[str, Any]:
    """Interpolate episode budget N_ep* where RL checkpoint curve reaches target_score."""
    pts = sorted((int(ep), float(sc)) for ep, sc in ckpt_pairs)
    if not pts:
        return {"crossed": False, "n_ep_star": None, "label": "N/A"}
    if pts[0][1] >= target_score:
        return {"crossed": True, "n_ep_star": pts[0][0], "label": f"<= {pts[0][0]}"}
    for (e0, s0), (e1, s1) in zip(pts[:-1], pts[1:]):
        if s1 >= target_score:
            if abs(s1 - s0) < 1e-9:
                ep_star = e1
            else:
                frac = (target_score - s0) / (s1 - s0)
                ep_star = int(round(e0 + frac * (e1 - e0)))
            return {"crossed": True, "n_ep_star": ep_star, "label": f"{ep_star:,}"}
    return {"crossed": False, "n_ep_star": None, "label": f"> {pts[-1][0]:,} (never)"}


__all__ = [
    "APIStatusError",
    "Adapt1Client",
    "Adapt1HarnessError",
    "Adapt1LiveHarness",
    "AtomicResumeCache",
    "BudgetExceededError",
    "DATA_DIR",
    "EXPECTED_SCHEMA_VERSION",
    "MonotonicUTCClock",
    "REPO_ROOT",
    "RESULTS_DIR",
    "SCRIPTS_DIR",
    "STUDY_DIR",
    "assert_finite",
    "assert_lowercase_actions",
    "assert_no_http_207",
    "build_runtime_stamp",
    "clip01",
    "common_paired_bootstrap_ci",
    "compute_cvar_10",
    "compute_mcs_90",
    "compute_sample_efficiency_crossover",
    "configure_runtime_env",
    "det_rng",
    "find_nested_dict",
    "get_cache_dir",
    "holm_bonferroni",
    "loads_strict_json",
    "make_live_harness",
    "managed_temp_domain",
    "omit_missing_query_values",
    "paired_bootstrap_ci",
    "r6",
    "receipt_build_stamp",
    "round6",
    "runtime_build_stamp",
    "sanitize_json",
    "utc_now_iso",
    "verify_build_pin",
    "wilcoxon_signed_rank_pvalue",
    "wilcoxon_two_sided",
    "write_strict_json_atomic",
]
