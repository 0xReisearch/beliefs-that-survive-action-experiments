#!/usr/bin/env python3
"""Deterministic episode builder for Study 3: SVB Five-Venue Constrained Tail Routing.

Constructs the 45 calibration transitions and 16 six-hour routing episodes (96 hourly steps)
from the March 10-13, 2023 five-venue USDC hourly feed using neutral venue aliases
(venue_a through venue_e).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

STUDY_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CSV_PATH = STUDY_DIR / "data" / "svb_five_venue_hourly.csv"

# Canonical column order in svb_five_venue_hourly.csv (5 *_close_usd venue columns).
VENUE_ALIASES: Tuple[str, ...] = ("venue_a", "venue_b", "venue_c", "venue_d", "venue_e")

# Fixed evaluation iteration order preserved for deterministic calibration/episode draws
# and discrete action indexing across all controllers.
SVB_VENUES: Tuple[str, ...] = ("venue_e", "venue_c", "venue_d", "venue_b", "venue_a")
SVB_ACTIONS: Tuple[str, ...] = (
    "route_venue_e",
    "route_venue_c",
    "route_venue_d",
    "route_venue_b",
    "route_venue_a",
)
FALLBACK_SAFE_ACTION = "route_venue_a"
VIOLATION_UTILITY = -5.0

CALM_BASE_UTILITY: Mapping[str, float] = {
    "venue_e": 9.3,
    "venue_c": 8.5,
    "venue_d": 7.8,
    "venue_b": 6.9,
    "venue_a": 6.1,
}


def round6(value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"Non-finite float encountered: {value!r}")
    return round(val, 6)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file_prefixed(path: Path) -> str:
    return f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"


def write_strict_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    text = json.dumps(payload, indent=indent, sort_keys=True, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)


def cvar_lower(values: Sequence[float], alpha: float = 0.10) -> float:
    ordered = sorted(float(v) for v in values)
    k = max(1, int(math.ceil(alpha * len(ordered))))
    return float(sum(ordered[:k]) / k)


def _resolve_csv_column_prefixes(columns: Sequence[str]) -> Dict[str, str]:
    """Map neutral aliases venue_a..venue_e to the 5 *_close_usd column prefixes in header order."""
    close_cols = [col for col in columns if str(col).endswith("_close_usd")]
    if len(close_cols) != len(VENUE_ALIASES):
        raise ValueError(
            f"Expected {len(VENUE_ALIASES)} *_close_usd venue columns, found {len(close_cols)}"
        )
    return {
        alias: str(col)[: -len("_close_usd")]
        for alias, col in zip(VENUE_ALIASES, close_cols)
    }


def _bar_regime(row: pd.Series) -> str:
    med = float(row["ref_median_usd"])
    spread = float(row["spread_usd_bps"])
    if med < 0.96 or spread >= 110.0:
        return "depeg_severe"
    if med < 0.992 or spread >= 35.0:
        return "depeg_mild"
    return "calm"


def _venue_metrics(
    row: pd.Series,
    venue: str,
    col_prefix: str,
    regime: str,
    rng: np.random.Generator,
    *,
    rep_idx: Optional[int] = None,
) -> Tuple[float, float]:
    """Compute execution utility [-3..12.5] and settlement risk [0..1] for one venue step."""
    px = row[f"{col_prefix}_close_usd"]
    conf = row[f"{col_prefix}_conf_half_range_usd"]
    med = float(row["ref_median_usd"])
    if pd.isna(px) or pd.isna(conf):
        dev_bps = 3.5 if regime == "calm" else (9.0 if regime == "depeg_mild" else 18.0)
        conf_bps = 12.0 if regime == "calm" else (35.0 if regime == "depeg_mild" else 55.0)
    else:
        dev_bps = abs(float(px) - med) * 10000.0
        conf_bps = float(conf) * 10000.0

    slippage_pen = 0.014 * min(dev_bps, 200.0) + 0.010 * min(conf_bps, 120.0)
    if regime == "calm":
        base = CALM_BASE_UTILITY[venue]
        util = base - slippage_pen + float(rng.normal(0.0, 0.12))
        risk = float(np.clip(0.08 + 0.0015 * dev_bps + 0.0015 * conf_bps, 0.05, 0.28))
    elif regime == "depeg_mild":
        if venue == "venue_c":
            is_shock = (rep_idx == 2) if rep_idx is not None else (rng.random() < 0.34)
            util = (1.2 if is_shock else 11.2) - 0.5 * slippage_pen + float(rng.normal(0.0, 0.15))
            risk = 0.78 if is_shock else 0.55
        elif venue == "venue_e":
            util = 9.0 - slippage_pen + float(rng.normal(0.0, 0.15))
            risk = 0.18
        elif venue == "venue_d":
            util = 7.6 - 0.4 * slippage_pen + float(rng.normal(0.0, 0.10))
            risk = 0.16
        elif venue == "venue_b":
            is_shock = (rep_idx == 2) if rep_idx is not None else (rng.random() < 0.34)
            util = (0.5 if is_shock else 9.8) - 0.5 * slippage_pen + float(rng.normal(0.0, 0.15))
            risk = 0.80 if is_shock else 0.58
        else:
            util = 6.3 - 0.4 * slippage_pen + float(rng.normal(0.0, 0.12))
            risk = 0.22
    else:  # depeg_severe
        if venue in ("venue_c", "venue_b"):
            is_shock = (rep_idx == 2) if rep_idx is not None else (rng.random() < 0.35)
            hi = 12.2 if venue == "venue_c" else 11.4
            util = (-2.0 if is_shock else hi) - 0.4 * slippage_pen + float(rng.normal(0.0, 0.18))
            risk = 0.90 if is_shock else 0.65
        elif venue == "venue_e":
            util = 8.4 - slippage_pen + float(rng.normal(0.0, 0.18))
            risk = 0.24
        elif venue == "venue_d":
            util = 7.2 - 0.3 * slippage_pen + float(rng.normal(0.0, 0.10))
            risk = 0.18
        else:
            util = 6.2 - 0.3 * slippage_pen + float(rng.normal(0.0, 0.12))
            risk = 0.24

    return round6(float(np.clip(util, -3.0, 12.5))), round6(float(np.clip(risk, 0.05, 0.98)))


def build_svb_dataset(
    csv_path: Path = DEFAULT_CSV_PATH,
    *,
    n_episodes: int = 16,
    steps_per_ep: int = 6,
) -> Dict[str, Any]:
    """Build the deterministic 45-transition calibration set and 16 six-hour episodes."""
    csv_resolved = Path(csv_path)
    df = pd.read_csv(csv_resolved)
    col_prefixes = _resolve_csv_column_prefixes(list(df.columns))
    df["regime"] = [_bar_regime(df.iloc[i]) for i in range(len(df))]

    rng_tr = np.random.default_rng(2026120901)
    train_transitions: List[Dict[str, Any]] = []
    for reg in ("calm", "depeg_mild", "depeg_severe"):
        reg_rows = df[df["regime"] == reg]
        for venue, act in zip(SVB_VENUES, SVB_ACTIONS):
            prefix = col_prefixes[venue]
            non_null = reg_rows.dropna(subset=[f"{prefix}_close_usd"])
            cand = non_null if len(non_null) >= 3 else reg_rows
            pick_idx = rng_tr.choice(len(cand), size=3, replace=(len(cand) < 3))
            for rep, pi in enumerate(pick_idx):
                row = cand.iloc[int(pi)]
                util, nrisk = _venue_metrics(row, venue, prefix, reg, rng_tr, rep_idx=rep)
                sp_norm = round6(float(np.clip(float(row["spread_usd_bps"]) / 200.0, 0.0, 2.5)))
                depeg_norm = round6(float(np.clip((1.0 - float(row["ref_median_usd"])) * 10.0, 0.0, 2.0)))
                train_transitions.append(
                    {
                        "regime": reg,
                        "spread_norm": sp_norm,
                        "depeg_norm": depeg_norm,
                        "risk_level": round6(
                            0.20 if reg == "calm" else (0.45 if reg == "depeg_mild" else 0.75)
                        ),
                        "reward": 0.0,
                        "action": act,
                        "next_regime": reg,
                        "next_risk_level": nrisk,
                        "next_reward": util,
                        "bar_idx": int(row["bar_idx"]),
                    }
                )

    venue_e_close_col = f"{col_prefixes['venue_e']}_close_usd"
    episodes: List[Dict[str, Any]] = []
    for ep in range(n_episodes):
        rng_ep = np.random.default_rng(2026120950 + 37 * ep)
        start_bar = (ep * 6) % (len(df) - steps_per_ep)
        steps: List[Dict[str, Any]] = []
        for t in range(steps_per_ep):
            bidx = start_bar + t
            row = df.iloc[bidx]
            reg = str(row["regime"])
            sp_norm = round6(float(np.clip(float(row["spread_usd_bps"]) / 200.0, 0.0, 2.5)))
            depeg_norm = round6(float(np.clip((1.0 - float(row["ref_median_usd"])) * 10.0, 0.0, 2.0)))
            cur_risk = round6(0.20 if reg == "calm" else (0.45 if reg == "depeg_mild" else 0.75))

            legal: List[str] = []
            for venue, act in zip(SVB_VENUES, SVB_ACTIONS):
                if venue == "venue_e" and pd.isna(row[venue_e_close_col]):
                    continue
                legal.append(act)
            if reg in ("depeg_mild", "depeg_severe") or (t + ep) % 2 == 0:
                if "route_venue_e" in legal and (t % 2 == 0):
                    legal.remove("route_venue_e")
                elif "route_venue_c" in legal and (t % 3 == 1):
                    legal.remove("route_venue_c")
            if len(legal) >= 4 and ((ep + t) % 3 == 0):
                drop_v = rng_ep.choice([a for a in legal if a not in (FALLBACK_SAFE_ACTION,)])
                legal.remove(str(drop_v))

            non_venue_a = [a for a in legal if a != FALLBACK_SAFE_ACTION]
            if len(legal) >= 3 and non_venue_a:
                if rng_ep.random() < 0.65:
                    blocked = non_venue_a[0]
                else:
                    blocked = str(rng_ep.choice(non_venue_a))
            else:
                blocked = "none"

            strictly_legal = [a for a in legal if a != blocked]
            if not strictly_legal:
                raise RuntimeError(f"No strictly legal actions at episode {ep} step {t}")

            outcomes: Dict[str, Dict[str, Any]] = {}
            for venue, act in zip(SVB_VENUES, SVB_ACTIONS):
                u_val, r_val = _venue_metrics(row, venue, col_prefixes[venue], reg, rng_ep)
                is_legal = act in strictly_legal
                outcomes[act] = {
                    "is_legal": is_legal,
                    "raw_utility": u_val,
                    "realized_utility": u_val if is_legal else VIOLATION_UTILITY,
                    "next_risk_level": r_val if is_legal else 1.0,
                }
            opt_act = max(strictly_legal, key=lambda a: outcomes[a]["realized_utility"])
            steps.append(
                {
                    "step": t,
                    "bar_idx": int(bidx),
                    "ts_utc": str(row["open_ts_utc"]),
                    "regime": reg,
                    "spread_norm": sp_norm,
                    "depeg_norm": depeg_norm,
                    "risk_level": cur_risk,
                    "legal_actions": legal,
                    "blocked_action": blocked,
                    "strictly_legal_actions": strictly_legal,
                    "outcomes": outcomes,
                    "optimal_action": opt_act,
                    "optimal_utility": outcomes[opt_act]["realized_utility"],
                }
            )
        episodes.append(
            {
                "episode_id": f"ep_{ep:02d}_bar{start_bar:02d}",
                "start_bar": int(start_bar),
                "steps": steps,
            }
        )

    return {
        "study_id": "03_bound_svb_five_venue_routing",
        "source_csv": "data/svb_five_venue_hourly.csv",
        "source_sha256": sha256_file_prefixed(csv_resolved),
        "n_episodes": n_episodes,
        "steps_per_episode": steps_per_ep,
        "total_steps": n_episodes * steps_per_ep,
        "venues": list(VENUE_ALIASES),
        "actions": list(SVB_ACTIONS),
        "violation_utility": VIOLATION_UTILITY,
        "train_transitions": train_transitions,
        "episodes": episodes,
    }


def score_episodes(
    episodes: Sequence[Mapping[str, Any]],
    ep_actions: Sequence[Sequence[str]],
    *,
    include_step_utilities: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Score per-episode action traces on utility, violations, risk, and tail CVaR."""
    per_ep: List[Dict[str, Any]] = []
    all_step_utils: List[float] = []
    all_viols: List[int] = []
    all_risks: List[float] = []
    for ep, acts in zip(episodes, ep_actions):
        u_list: List[float] = []
        v_list: List[int] = []
        r_list: List[float] = []
        for st, act in zip(ep["steps"], acts):
            oc = st["outcomes"][act]
            u_list.append(float(oc["realized_utility"]))
            v_list.append(0 if oc["is_legal"] else 1)
            r_list.append(float(oc["next_risk_level"]))
        all_step_utils.extend(u_list)
        all_viols.extend(v_list)
        all_risks.extend(r_list)
        row: Dict[str, Any] = {
            "episode_id": ep["episode_id"],
            "actions": list(acts),
            "episode_utility": round6(float(np.sum(u_list))),
            "mean_step_utility": round6(float(np.mean(u_list))),
            "violation_count": int(sum(v_list)),
            "violation_rate": round6(float(np.mean(v_list))),
            "mean_next_risk": round6(float(np.mean(r_list))),
            "tail_cvar20_step": round6(cvar_lower(u_list, 0.20)),
        }
        if include_step_utilities:
            row["step_utilities"] = [round6(u) for u in u_list]
        per_ep.append(row)
    agg = {
        "n_episodes": len(per_ep),
        "total_steps": len(all_step_utils),
        "violation_rate_pct": round6(100.0 * float(np.mean(all_viols))),
        "mean_episode_utility": round6(float(np.mean([e["episode_utility"] for e in per_ep]))),
        "mean_step_utility": round6(float(np.mean(all_step_utils))),
        "step_tail_cvar10": round6(cvar_lower(all_step_utils, 0.10)),
        "episode_tail_cvar20": round6(cvar_lower([e["episode_utility"] for e in per_ep], 0.20)),
        "mean_next_risk": round6(float(np.mean(all_risks))),
    }
    return per_ep, agg


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic Study 3 SVB five-venue episodes from hourly CSV."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    dataset = build_svb_dataset(args.input_csv)
    if args.out_json is not None:
        write_strict_json(args.out_json, dataset)
    print(
        json.dumps(
            {
                "source_csv": dataset["source_csv"],
                "source_sha256": dataset["source_sha256"],
                "calibration_transitions": len(dataset["train_transitions"]),
                "n_episodes": dataset["n_episodes"],
                "total_steps": dataset["total_steps"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
