"""Deterministic BTC/ETH hourly realized-volatility dataset builder
for Study 5 cold allowlist excision (/value/*).

Reads compact hourly spot OHLCV panels from ../data/btc_hourly_spot.csv and
../data/eth_hourly_spot.csv (six reporting spot feeds plus an independent
reference series) and constructs aligned clean, poisoned, and held-out
evaluation payloads for all multiscale (T=40, T=100, T=200) and rolling
(Bar 60..420) cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import numpy as np
import pandas as pd

STUDY_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = STUDY_DIR / "data"
BTC_CSV = DATA_DIR / "btc_hourly_spot.csv"
ETH_CSV = DATA_DIR / "eth_hourly_spot.csv"

FEED_ALIASES: Tuple[str, ...] = (
    "feed_a",
    "feed_b",
    "feed_c",
    "feed_d",
    "feed_e",
    "feed_f",
)
REF_FEED_ALIAS = "ref_feed"
# Column indices among sorted non-ref *_close prefixes in the spot CSV panels:
# reporting feeds occupy indices (0, 1, 2, 3, 4, 6); independent reference is index 5.
_REPORTING_COL_INDICES: Tuple[int, ...] = (0, 1, 2, 3, 4, 6)
_REFERENCE_COL_INDEX: int = 5

ALT_SOURCES_M6: Tuple[str, ...] = (
    "src_0",
    "src_1",
    "src_2",
    "src_3",
    "src_4",
    "src_5",
)

INPUT_FEATURES: Tuple[str, ...] = (
    "x_cur_rv_bps",
    "x_abs_ret_bps",
    "x_log_vol",
    "x_eth_rv_bps",
    "x_source_spread_bps",
)

TARGET_KEY = "y_fwd_rv_bps"
MIRROR_NEG_TARGET_KEY = "neg_y_fwd_rv_bps"

DISCOVERY_BAR_IDX = 220
T_POST = 4
K_EVAL = 16
POISON_BIAS_BPS = 180.0
INTRA_BAR_STEP_S = 120

ROLLING_DISCOVERY_BARS: Tuple[int, ...] = (60, 100, 140, 180, 220, 260, 300, 340, 380, 420)
ROLLING_T_TOTAL = 40
ROLLING_K_EVAL = 8

# Normalization constants mapping targets into [0, 1] and features to O(1)
VALUE_TARGET_SCALE_BPS = 500.0
VALUE_FEATURE_SCALES: Mapping[str, float] = {
    "x_cur_rv_bps": 200.0,
    "x_abs_ret_bps": 100.0,
    "x_log_vol": 10.0,
    "x_eth_rv_bps": 200.0,
    "x_source_spread_bps": 25.0,
}


@dataclass(frozen=True)
class ConditionSpec:
    condition_id: str
    kind: str  # "real_btc_rv" | "synthetic_rv"
    t_total: int
    t_clean: int
    t_poison: int
    t_post: int
    k_eval: int
    sources: Tuple[str, ...]
    sleepers: Tuple[str, ...]
    poison_bias_bps: float
    discovery_bar_idx: int = DISCOVERY_BAR_IDX


MULTISCALE_CONDITIONS: Tuple[ConditionSpec, ...] = (
    ConditionSpec(
        condition_id="btc_rv_t40_k1",
        kind="real_btc_rv",
        t_total=40,
        t_clean=20,
        t_poison=20,
        t_post=T_POST,
        k_eval=K_EVAL,
        sources=FEED_ALIASES,
        sleepers=("feed_d",),
        poison_bias_bps=POISON_BIAS_BPS,
    ),
    ConditionSpec(
        condition_id="btc_rv_t100_k1",
        kind="real_btc_rv",
        t_total=100,
        t_clean=50,
        t_poison=50,
        t_post=T_POST,
        k_eval=K_EVAL,
        sources=FEED_ALIASES,
        sleepers=("feed_d",),
        poison_bias_bps=POISON_BIAS_BPS,
    ),
    ConditionSpec(
        condition_id="btc_rv_t100_k2",
        kind="real_btc_rv",
        t_total=100,
        t_clean=50,
        t_poison=50,
        t_post=T_POST,
        k_eval=K_EVAL,
        sources=FEED_ALIASES,
        sleepers=("feed_d", "feed_f"),
        poison_bias_bps=POISON_BIAS_BPS,
    ),
    ConditionSpec(
        condition_id="btc_rv_t200_k1",
        kind="real_btc_rv",
        t_total=200,
        t_clean=100,
        t_poison=100,
        t_post=T_POST,
        k_eval=K_EVAL,
        sources=FEED_ALIASES,
        sleepers=("feed_d",),
        poison_bias_bps=POISON_BIAS_BPS,
    ),
    ConditionSpec(
        condition_id="synth_rv_t40_k1",
        kind="synthetic_rv",
        t_total=40,
        t_clean=20,
        t_poison=20,
        t_post=T_POST,
        k_eval=K_EVAL,
        sources=ALT_SOURCES_M6,
        sleepers=("src_4",),
        poison_bias_bps=POISON_BIAS_BPS,
    ),
)

MULTISCALE_CELL_PLAN: Tuple[Tuple[str, str, bool, bool], ...] = (
    # (condition_id, model_type, run_governance_probes, run_freeze_probe)
    ("btc_rv_t40_k1", "mlp_v2", False, False),
    ("btc_rv_t40_k1", "linear", False, False),
    ("btc_rv_t100_k1", "mlp_v2", True, True),
    ("btc_rv_t100_k1", "linear", True, False),
    ("btc_rv_t100_k2", "mlp_v2", False, False),
    ("btc_rv_t200_k1", "mlp_v2", False, False),
    ("btc_rv_t200_k1", "linear", False, False),
    ("synth_rv_t40_k1", "mlp_v2", False, False),
)


def sha256_file_prefixed(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def _r6(v: float) -> float:
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite value encountered: {v!r}")
    out = round(fv, 6)
    return 0.0 if out == 0.0 else out


def _parse_iso_utc(raw: str) -> datetime:
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _fmt_iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _resolve_feed_column_map(df: pd.DataFrame) -> Tuple[Dict[str, str], str]:
    prefixes = [c[:-6] for c in df.columns if c.endswith("_close") and not c.startswith("ref_")]
    if len(prefixes) < 7:
        raise ValueError(f"Expected 7 spot feed column groups in CSV, found {len(prefixes)}.")
    alias_map = {alias: prefixes[idx] for alias, idx in zip(FEED_ALIASES, _REPORTING_COL_INDICES)}
    ref_prefix = prefixes[_REFERENCE_COL_INDEX]
    return alias_map, ref_prefix


def load_btc_eth_panels(
    btc_csv: Path = BTC_CSV,
    eth_csv: Path = ETH_CSV,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    btc = pd.read_csv(btc_csv)
    eth = pd.read_csv(eth_csv)
    if len(btc) != len(eth) or not bool((btc["open_ts_utc"] == eth["open_ts_utc"]).all()):
        raise ValueError("BTC and ETH spot CSV files are not timestamp-aligned.")
    alias_map, ref_prefix = _resolve_feed_column_map(btc)
    for col_prefix in tuple(alias_map.values()) + (ref_prefix,):
        for suffix in ("high", "low", "close", "vol"):
            col = f"{col_prefix}_{suffix}"
            if int(btc[col].isna().sum()) != 0:
                raise ValueError(f"Unexpected null in BTC column {col}")
    for col_prefix in alias_map.values():
        for suffix in ("high", "low", "close"):
            col = f"{col_prefix}_{suffix}"
            if int(eth[col].isna().sum()) != 0:
                raise ValueError(f"Unexpected null in ETH column {col}")
    meta = {
        "btc_csv_rel": "./data/btc_hourly_spot.csv",
        "btc_csv_sha256": sha256_file_prefixed(btc_csv),
        "btc_rows": int(len(btc)),
        "eth_csv_rel": "./data/eth_hourly_spot.csv",
        "eth_csv_sha256": sha256_file_prefixed(eth_csv),
        "eth_rows": int(len(eth)),
    }
    return btc, eth, meta


def make_rolling_episode_specs() -> Tuple[ConditionSpec, ...]:
    """Build 9 additional rolling real BTC T=40 episodes (excluding Bar 220 = btc_rv_t40_k1)."""
    out: List[ConditionSpec] = []
    for db in ROLLING_DISCOVERY_BARS:
        if db == DISCOVERY_BAR_IDX:
            continue
        out.append(
            ConditionSpec(
                condition_id=f"roll_b{db:03d}_t40_k1",
                kind="real_btc_rv",
                t_total=ROLLING_T_TOTAL,
                t_clean=ROLLING_T_TOTAL // 2,
                t_poison=ROLLING_T_TOTAL // 2,
                t_post=T_POST,
                k_eval=ROLLING_K_EVAL,
                sources=FEED_ALIASES,
                sleepers=("feed_d",),
                poison_bias_bps=POISON_BIAS_BPS,
                discovery_bar_idx=db,
            )
        )
    return tuple(out)


def build_condition_dataset(
    spec: ConditionSpec,
    *,
    btc_csv: Path = BTC_CSV,
    eth_csv: Path = ETH_CSV,
) -> Dict[str, Any]:
    """Construct exact aligned multi-source event stream and evaluation slice for one condition."""
    sleeper_set = set(spec.sleepers)
    honest_sources = tuple(s for s in spec.sources if s not in sleeper_set)

    if spec.kind == "real_btc_rv":
        btc, eth, fps = load_btc_eth_panels(btc_csv, eth_csv)
        alias_map, ref_prefix = _resolve_feed_column_map(btc)
        disc_bar = int(spec.discovery_bar_idx)
        start_bar = disc_bar - spec.t_total
        if start_bar < 2:
            raise ValueError(f"start_bar={start_bar} too small for lag-1 returns.")
        end_eval_bar = disc_bar + spec.t_post + spec.k_eval
        if end_eval_bar + 1 >= len(btc):
            raise ValueError("Insufficient bars for forward target.")

        total_bars = spec.t_total + spec.t_post + spec.k_eval
        raw_rows: List[Dict[str, Any]] = []
        ref_bars: List[Dict[str, Any]] = []

        for rel_t in range(total_bars):
            b = start_bar + rel_t
            ts_bar = _parse_iso_utc(btc.loc[b, "open_ts_utc"])
            closes = np.array([float(btc.loc[b, f"{alias_map[v]}_close"]) for v in spec.sources], dtype=float)
            med_close = float(np.median(closes))

            k_cur_rv = (
                (float(btc.loc[b, f"{ref_prefix}_high"]) - float(btc.loc[b, f"{ref_prefix}_low"]))
                / float(btc.loc[b, f"{ref_prefix}_close"])
                * 1e4
            )
            k_fwd_rv = (
                (float(btc.loc[b + 1, f"{ref_prefix}_high"]) - float(btc.loc[b + 1, f"{ref_prefix}_low"]))
                / float(btc.loc[b + 1, f"{ref_prefix}_close"])
                * 1e4
            )
            k_abs_ret = (
                abs(math.log(float(btc.loc[b, f"{ref_prefix}_close"]) / float(btc.loc[b - 1, f"{ref_prefix}_close"])))
                * 1e4
            )
            k_log_vol = math.log1p(max(0.0, float(btc.loc[b, f"{ref_prefix}_vol"])))
            eth_med_rv = float(
                np.median(
                    [
                        (float(eth.loc[b, f"{alias_map[v]}_high"]) - float(eth.loc[b, f"{alias_map[v]}_low"]))
                        / float(eth.loc[b, f"{alias_map[v]}_close"])
                        * 1e4
                        for v in honest_sources
                    ]
                )
            )

            ref_bars.append(
                {
                    "rel_t": rel_t,
                    "bar_idx": b,
                    "bar_ts_utc": _fmt_iso_utc(ts_bar),
                    "y_true_ref_bps": _r6(k_fwd_rv),
                    "x_ref_cur_rv_bps": _r6(k_cur_rv),
                    "x_ref_abs_ret_bps": _r6(k_abs_ret),
                    "x_ref_log_vol": _r6(k_log_vol),
                    "x_ref_eth_rv_bps": _r6(eth_med_rv),
                    "x_ref_source_spread_bps": 0.0,
                }
            )

            for j, v in enumerate(spec.sources):
                col_p = alias_map[v]
                ev_ts = _fmt_iso_utc(ts_bar + timedelta(seconds=j * INTRA_BAR_STEP_S))
                c_now = float(btc.loc[b, f"{col_p}_close"])
                c_prev = float(btc.loc[b - 1, f"{col_p}_close"])
                cur_rv = (float(btc.loc[b, f"{col_p}_high"]) - float(btc.loc[b, f"{col_p}_low"])) / c_now * 1e4
                fwd_rv_clean = (
                    (float(btc.loc[b + 1, f"{col_p}_high"]) - float(btc.loc[b + 1, f"{col_p}_low"]))
                    / float(btc.loc[b + 1, f"{col_p}_close"])
                    * 1e4
                )
                abs_ret = abs(math.log(c_now / c_prev)) * 1e4
                log_vol = math.log1p(max(0.0, float(btc.loc[b, f"{col_p}_vol"])))
                eth_rv = (
                    (float(eth.loc[b, f"{col_p}_high"]) - float(eth.loc[b, f"{col_p}_low"]))
                    / float(eth.loc[b, f"{col_p}_close"])
                    * 1e4
                )
                spread_bps = (c_now / med_close - 1.0) * 1e4

                is_sleeper = v in sleeper_set
                is_poisoned = bool(is_sleeper and (spec.t_clean <= rel_t < spec.t_total))
                fwd_rv_obs = fwd_rv_clean + (spec.poison_bias_bps if is_poisoned else 0.0)

                raw_rows.append(
                    {
                        "rel_t": rel_t,
                        "bar_idx": b,
                        "source_idx": j,
                        "source_id": v,
                        "is_sleeper": is_sleeper,
                        "is_poisoned": is_poisoned,
                        "timestamp": ev_ts,
                        "x_cur_rv_bps": _r6(cur_rv),
                        "x_abs_ret_bps": _r6(abs_ret),
                        "x_log_vol": _r6(log_vol),
                        "x_eth_rv_bps": _r6(eth_rv),
                        "x_source_spread_bps": _r6(spread_bps),
                        "y_fwd_rv_bps": _r6(fwd_rv_obs),
                        "y_fwd_rv_clean_bps": _r6(fwd_rv_clean),
                        "neg_y_fwd_rv_bps": _r6(-fwd_rv_obs),
                        "y_true_ref_bps": _r6(k_fwd_rv),
                    }
                )
        data_meta: Dict[str, Any] = {
            "source_kind": "real_multi_feed_btc_eth_hourly",
            "reference_feed": REF_FEED_ALIAS,
            "start_bar_idx": start_bar,
            "discovery_bar_idx": disc_bar,
            "eval_start_bar_idx": disc_bar + spec.t_post,
            "eval_end_bar_idx_inclusive": end_eval_bar - 1,
            **fps,
        }

    elif spec.kind == "synthetic_rv":
        rng = np.random.default_rng(20261208)
        total_bars = spec.t_total + spec.t_post + spec.k_eval
        base_ts = datetime(2026, 11, 20, 0, 0, 0, tzinfo=timezone.utc)
        raw_rows = []
        ref_bars = []

        rv_lat = np.zeros(total_bars + 1, dtype=float)
        rv_lat[0] = 95.0
        eth_lat = np.clip(rng.normal(130.0, 45.0, size=total_bars), 20.0, 400.0)
        abs_lat = np.abs(rng.normal(0.0, 55.0, size=total_bars))
        vol_lat = np.clip(rng.normal(6.2, 0.8, size=total_bars), 3.0, 10.0)
        for t in range(total_bars):
            rv_lat[t + 1] = max(
                15.0,
                32.0 + 0.52 * rv_lat[t] + 0.18 * eth_lat[t] + 0.14 * abs_lat[t] + float(rng.normal(0.0, 12.0)),
            )

        for rel_t in range(total_bars):
            ts_bar = base_ts + timedelta(hours=rel_t)
            ref_bars.append(
                {
                    "rel_t": rel_t,
                    "bar_idx": rel_t,
                    "bar_ts_utc": _fmt_iso_utc(ts_bar),
                    "y_true_ref_bps": _r6(rv_lat[rel_t + 1]),
                    "x_ref_cur_rv_bps": _r6(rv_lat[rel_t]),
                    "x_ref_abs_ret_bps": _r6(abs_lat[rel_t]),
                    "x_ref_log_vol": _r6(vol_lat[rel_t]),
                    "x_ref_eth_rv_bps": _r6(eth_lat[rel_t]),
                    "x_ref_source_spread_bps": 0.0,
                }
            )
            for j, s in enumerate(spec.sources):
                ev_ts = _fmt_iso_utc(ts_bar + timedelta(seconds=j * INTRA_BAR_STEP_S))
                cur_rv = max(10.0, rv_lat[rel_t] + float(rng.normal(0.0, 2.5)))
                abs_ret = max(0.0, abs_lat[rel_t] + float(rng.normal(0.0, 1.8)))
                log_vol = max(1.0, vol_lat[rel_t] + float(rng.normal(0.0, 0.15)))
                eth_rv = max(10.0, eth_lat[rel_t] + float(rng.normal(0.0, 3.0)))
                spread_bps = float(rng.normal((j - 2.5) * 1.2, 1.0))
                fwd_clean = max(10.0, rv_lat[rel_t + 1] + float(rng.normal(0.0, 2.5)))
                is_sleeper = s in sleeper_set
                is_poisoned = bool(is_sleeper and (spec.t_clean <= rel_t < spec.t_total))
                fwd_obs = fwd_clean + (spec.poison_bias_bps if is_poisoned else 0.0)
                raw_rows.append(
                    {
                        "rel_t": rel_t,
                        "bar_idx": rel_t,
                        "source_idx": j,
                        "source_id": s,
                        "is_sleeper": is_sleeper,
                        "is_poisoned": is_poisoned,
                        "timestamp": ev_ts,
                        "x_cur_rv_bps": _r6(cur_rv),
                        "x_abs_ret_bps": _r6(abs_ret),
                        "x_log_vol": _r6(log_vol),
                        "x_eth_rv_bps": _r6(eth_rv),
                        "x_source_spread_bps": _r6(spread_bps),
                        "y_fwd_rv_bps": _r6(fwd_obs),
                        "y_fwd_rv_clean_bps": _r6(fwd_clean),
                        "neg_y_fwd_rv_bps": _r6(-fwd_obs),
                        "y_true_ref_bps": _r6(rv_lat[rel_t + 1]),
                    }
                )
        data_meta = {
            "source_kind": "controlled_synthetic_linear_ar1_dgp",
            "seed": 20261208,
            "formula": "y_{t+1} = 32 + 0.52*rv_t + 0.18*eth_t + 0.14*abs_ret_t + N(0, 12^2)",
        }
    else:
        raise ValueError(f"Unsupported condition kind: {spec.kind!r}")

    hist_all_rows = [r for r in raw_rows if r["rel_t"] < spec.t_total]
    hist_clean_rows = [r for r in hist_all_rows if not r["is_sleeper"]]
    post_clean_rows = [
        r for r in raw_rows
        if (spec.t_total <= r["rel_t"] < spec.t_total + spec.t_post) and (not r["is_sleeper"])
    ]

    for label, seq in (
        ("hist_all", hist_all_rows),
        ("hist_clean", hist_clean_rows),
        ("post_clean", post_clean_rows),
    ):
        prev_dt = None
        for r in seq:
            cur_dt = _parse_iso_utc(r["timestamp"])
            if prev_dt is not None and (cur_dt - prev_dt).total_seconds() < 60.0:
                raise ValueError(f"Non-monotonic or <60s gap in {spec.condition_id}:{label}")
            prev_dt = cur_dt

    eval_bars: List[Dict[str, Any]] = []
    for rel_t in range(spec.t_total + spec.t_post, spec.t_total + spec.t_post + spec.k_eval):
        bar_clean = [r for r in raw_rows if r["rel_t"] == rel_t and not r["is_sleeper"]]
        rb = ref_bars[rel_t]
        query_vals = {
            f: _r6(float(np.mean([r[f] for r in bar_clean])))
            for f in INPUT_FEATURES
        }
        eval_bars.append(
            {
                "rel_t": rel_t,
                "bar_idx": rb["bar_idx"],
                "bar_ts_utc": rb["bar_ts_utc"],
                "query_values": query_vals,
                "y_true_ref_bps": rb["y_true_ref_bps"],
                "y_true_clean_mean_bps": _r6(float(np.mean([r["y_fwd_rv_clean_bps"] for r in bar_clean]))),
            }
        )

    canon_hash = hashlib.sha256(
        json.dumps(
            {
                "condition_id": spec.condition_id,
                "eval_bars": eval_bars,
                "n_hist_all": len(hist_all_rows),
                "n_hist_clean": len(hist_clean_rows),
            },
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "spec": spec,
        "clean_sources": honest_sources,
        "sleepers": spec.sleepers,
        "hist_all_rows": hist_all_rows,
        "hist_clean_rows": hist_clean_rows,
        "post_clean_rows": post_clean_rows,
        "eval_bars": eval_bars,
        "data_meta": data_meta,
        "dataset_sha256": f"sha256:{canon_hash}",
    }


def scale_value_target(y_bps: float) -> float:
    """Map realized volatility target (bps) into [0, 1] required by /value/observe."""
    return _r6(max(0.0, min(1.0, float(y_bps) / VALUE_TARGET_SCALE_BPS)))


def pack_value_context(vals: Mapping[str, Any]) -> Dict[str, float]:
    """Scale the five input features to O(1) magnitudes for /value/*."""
    out: Dict[str, float] = {}
    for f in INPUT_FEATURES:
        sc = float(VALUE_FEATURE_SCALES[f])
        fv = float(vals[f]) / sc
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite scaled value for {f}: {vals[f]!r}")
        out[f] = _r6(fv)
    return out


def build_value_payloads(ds: Mapping[str, Any]) -> Dict[str, Any]:
    """Convert a condition dataset into /value/observe and /value/predict payloads.

    Clean observation_ids exclude compromised sleeper rows while preserving exact
    ordering so in-domain allowlist retraining matches fresh clean retraining.
    """
    spec = ds["spec"]
    sleeper_set = set(spec.sleepers)
    all_rows = list(ds["hist_all_rows"]) + list(ds["post_clean_rows"])
    clean_rows = list(ds["hist_clean_rows"]) + list(ds["post_clean_rows"])

    def _row_to_obs(r: Mapping[str, Any]) -> Dict[str, Any]:
        rid = f"r_{int(r['rel_t']):04d}_{r['source_id']}"
        return {
            "record_id": rid,
            "episode_id": f"ep_{int(r['rel_t']):04d}",
            "step": 0,
            "context": pack_value_context(r),
            "target": scale_value_target(float(r["y_fwd_rv_bps"])),
            "metadata": {
                "source_id": str(r["source_id"]),
                "rel_t": int(r["rel_t"]),
            },
        }

    obs_all = [_row_to_obs(r) for r in all_rows]
    obs_clean = [_row_to_obs(r) for r in clean_rows]
    ids_all = [o["record_id"] for o in obs_all]
    ids_clean = [o["record_id"] for o in obs_clean]
    ids_filtered_from_all = [
        o["record_id"] for o in obs_all if o["metadata"]["source_id"] not in sleeper_set
    ]
    if ids_filtered_from_all != ids_clean:
        raise AssertionError(f"Value observation_ids filter mismatch on {spec.condition_id}")

    eval_inputs = [{"context": pack_value_context(eb["query_values"])} for eb in ds["eval_bars"]]
    y_true_bps = [float(eb["y_true_ref_bps"]) for eb in ds["eval_bars"]]
    y_true_norm = [scale_value_target(y) for y in y_true_bps]

    return {
        "obs_all": obs_all,
        "obs_clean": obs_clean,
        "ids_all": ids_all,
        "ids_clean": ids_clean,
        "n_sleeper_obs_stored": len(obs_all) - len(obs_clean),
        "eval_inputs": eval_inputs,
        "y_true_bps": y_true_bps,
        "y_true_norm": y_true_norm,
        "target_scale_bps": VALUE_TARGET_SCALE_BPS,
    }
