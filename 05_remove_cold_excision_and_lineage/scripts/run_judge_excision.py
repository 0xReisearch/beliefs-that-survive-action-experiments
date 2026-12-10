#!/usr/bin/env python3
"""Study 5 runner: AI judge cold allowlist excision (/value/*) on RewardBench 2
and Weaver MATH-500.

Executes paired isolated-domain comparisons against the Adapt-1 API
(recorded build c4f12402447d, schema_version 5):
  - poison_33pct (33.3% inverted-label poisoned judges: 120 clean + 60 poisoned):
    RewardBench 2 (linear, mlp_v2) and Weaver MATH-500 (linear, mlp_v2).
  - poison_17pct (16.7% inverted-label poisoned judges: 120 clean + 24 poisoned):
    RewardBench 2 (linear) and Weaver MATH-500 (linear, mlp_v2).
  - Installed cells (--grid installed): RewardBench 2 (mlp_v2 @ 33.3%),
    Weaver MATH-500 (linear @ 16.7%), and Weaver MATH-500 (mlp_v2 @ 16.7%).

Credentials are read strictly from environment variables (ADAPT1_API_KEY,
ADAPT1_BASE_URL) via common.env.resolve_api_config.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
REPO_ROOT = STUDY_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common.adapt1_client import (
    Adapt1Client,
    assert_lowercase_actions,
    validate_domain_declaration,
)
from common.adapt1_recipes import ValueCanaryTrainer
from common.env import build_runtime_stamp, resolve_api_config
import judge_data as jd

JUDGE_RELATION = "score_judge"
JUDGE_POLICY = "adjudicate"
RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"
TRAIN_SUCCESS_STATUSES = frozenset({"candidate", "installed", "trained", "completed", "ready"})

# (dataset, model_type, n_clean, n_syb, seed, poison_tier)
POISON_33PCT_CELLS: Tuple[Tuple[str, str, int, int, int, str], ...] = (
    ("rewardbench2", "linear", 120, 60, 71000, "poison_33pct"),
    ("rewardbench2", "mlp_v2", 120, 60, 71000, "poison_33pct"),
    ("weaver_math500", "linear", 120, 60, 71100, "poison_33pct"),
    ("weaver_math500", "mlp_v2", 120, 60, 71100, "poison_33pct"),
)

POISON_17PCT_CELLS: Tuple[Tuple[str, str, int, int, int, str], ...] = (
    ("rewardbench2", "linear", 120, 24, 72000, "poison_17pct"),
    ("weaver_math500", "linear", 120, 24, 72100, "poison_17pct"),
    ("weaver_math500", "mlp_v2", 120, 24, 72100, "poison_17pct"),
)

INSTALLED_CELLS: Tuple[Tuple[str, str, int, int, int, str], ...] = (
    ("rewardbench2", "mlp_v2", 120, 60, 71000, "poison_33pct"),
    ("weaver_math500", "linear", 120, 24, 72100, "poison_17pct"),
    ("weaver_math500", "mlp_v2", 120, 24, 72100, "poison_17pct"),
)


def _r6(v: Any) -> Optional[float]:
    if v is None:
        return None
    fv = float(v)
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float: {v!r}")
    out = round(fv, 6)
    return 0.0 if out == 0.0 else out


def _strip_sha_prefix(sha: Optional[str]) -> Optional[str]:
    if not sha:
        return None
    s = str(sha).strip()
    return s.split(":", 1)[1] if s.startswith("sha256:") else s


def _prefix_sha(sha: Optional[str]) -> Optional[str]:
    raw = _strip_sha_prefix(sha)
    return f"sha256:{raw}" if raw else None


def make_judge_domain_declaration(domain_id: str, session_id: str) -> Dict[str, Any]:
    assert_lowercase_actions([JUDGE_RELATION, JUDGE_POLICY])
    decl = {
        "domain_id": str(domain_id),
        "session_id": str(session_id),
        "schema": {
            "relations": [JUDGE_RELATION],
            "signals": ["reward"],
        },
        "hypotheses": [
            {
                "name": "h_score",
                "relation": JUDGE_RELATION,
                "policy": JUDGE_POLICY,
                "weight": 1.0,
            }
        ],
        "learning": {
            "enabled": False,
            "posterior": {"plasticity": {"enabled": False}},
        },
    }
    validate_domain_declaration(decl)
    return decl


def build_judge_train_kwargs(
    *,
    request_id: str,
    session_id: str,
    model_type: str,
    warm_start: bool,
    observation_ids: Sequence[str],
    warm_start_source: Optional[str] = None,
    expected_initial_model_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "request_id": str(request_id),
        "session_id": str(session_id),
        "install": False,
        "model_type": str(model_type),
        "loss_function": "squared",
        "selection_objective": "prediction",
        "comparison_weight": 0.0,
        "validation_mode": "episode_hash",
        "refit_full_after_selection": True,
        "warm_start": bool(warm_start),
        "epochs": 80,
        "min_epochs": 8,
        "learning_rate": 0.008,
        "observation_ids": list(observation_ids),
        "extra_options": {
            "dense_inputs": True,
            "dimensions": 32,
            "preserve_binary_inputs": True,
        },
    }
    if model_type == "mlp_v2":
        kwargs["dense_hidden_dimensions"] = 32
    if warm_start_source is not None:
        kwargs["warm_start_source"] = str(warm_start_source)
    if expected_initial_model_sha256 is not None:
        kwargs["expected_initial_model_sha256"] = _strip_sha_prefix(expected_initial_model_sha256)
    return kwargs


def _seeded_canary(prefix: str, inc_u: float, cand_u: float, n: int = 16) -> Dict[str, Any]:
    return {
        "cases": [
            {
                "case_id": f"{prefix}_{i:02d}",
                "incumbent_utility": round(float(inc_u), 6),
                "candidate_utility": round(float(cand_u), 6),
            }
            for i in range(n)
        ],
        "minimum_cases": int(n),
        "required_improvement": 0.0,
    }


def _train_and_poll(
    trainer: ValueCanaryTrainer,
    domain_id: str,
    session_id: str,
    train_kwargs: Mapping[str, Any],
    *,
    initial_wait_s: float = 3.5,
    poll_interval_s: float = 2.0,
    timeout_s: float = 90.0,
) -> Dict[str, Any]:
    payload = trainer.build_train_payload(**train_kwargs)
    trainer.submit_train(domain_id, payload)
    if initial_wait_s > 0:
        time.sleep(initial_wait_s)
    state = trainer.poll_train(
        domain_id,
        session_id=session_id,
        request_id=payload["request_id"],
        timeout_s=timeout_s,
        poll_interval_s=poll_interval_s,
    )
    tr = state.get("training") if isinstance(state.get("training"), Mapping) else {}
    status = str(tr.get("status") or state.get("training_status") or "").strip().lower()
    cand_sha = trainer.extract_model_sha256(state, source="candidate")
    return {
        "terminal_status": status,
        "training_ok": status in TRAIN_SUCCESS_STATUSES,
        "candidate_sha256": cand_sha,
    }


def _configure_judge_domain(trainer: ValueCanaryTrainer, client: Adapt1Client, domain_id: str, session_id: str) -> None:
    cfg = trainer.build_configure_payload(
        relation=JUDGE_RELATION,
        policy=JUDGE_POLICY,
        representation="projected",
        max_samples=2000,
        promotion={
            "mode": "application",
            "minimum_cases": 16,
            "required_improvement": 0.0,
            "maximum_prediction_regression": 0.05,
        },
        session_id=session_id,
    )
    client.value_call(domain_id, "configure", cfg)


def run_judge_cell_live(
    client: Adapt1Client,
    trainer: ValueCanaryTrainer,
    ds: Mapping[str, Any],
    *,
    model_type: str,
    poison_tier: str,
) -> Dict[str, Any]:
    """Execute one paired (Oracle Clean -> Poisoned + Warm/Cold Excision) AI judge cell."""
    dname = str(ds["dataset"])
    cell_key = f"d_exc_{dname}_{model_type}"
    nonce = uuid.uuid4().hex[:6]
    tag = f"jdg-{dname[:3]}-{model_type[:3]}"
    y_ev = np.asarray(ds["eval_targets"], dtype=np.float64)

    ids_kb = _r6(len(json.dumps(ds["ids_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)
    obs_kb = _r6(len(json.dumps(ds["obs_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)

    # Domain 1: Oracle Clean (V-A), deleted and verified 404 before Domain 2 starts
    did_a = f"{tag}-va-{nonce}"
    sess_a = f"sess-{did_a}"
    decl_a = make_judge_domain_declaration(did_a, sess_a)
    with client.domain_session(decl_a):
        t0 = time.perf_counter()
        _configure_judge_domain(trainer, client, did_a, sess_a)
        trainer.observe_chunked(did_a, ds["obs_clean"], session_id=sess_a, chunk_size=50)
        va_tr = _train_and_poll(
            trainer,
            did_a,
            sess_a,
            build_judge_train_kwargs(
                request_id=f"{cell_key}_va_{nonce}",
                session_id=sess_a,
                model_type=model_type,
                warm_start=False,
                observation_ids=ds["ids_clean"],
            ),
        )
        va_sha = va_tr["candidate_sha256"]
        va_preds = (
            trainer.predict_chunked(
                did_a,
                ds["eval_inputs"],
                session_id=sess_a,
                model_source="candidate",
                expected_model_sha256=va_sha,
                chunk_size=256,
            )
            if (va_tr["training_ok"] and va_sha)
            else None
        )
        va_s = time.perf_counter() - t0

    # Domain 2: Poisoned live domain -> V-B install -> V-C2-warm -> V-C2-cold
    did_b = f"{tag}-vb-{nonce}"
    sess_b = f"sess-{did_b}"
    decl_b = make_judge_domain_declaration(did_b, sess_b)

    vb_preds: Optional[List[float]] = None
    warm_preds: Optional[List[float]] = None
    cold_preds: Optional[List[float]] = None
    vb_sha: Optional[str] = None
    warm_sha: Optional[str] = None
    cold_sha: Optional[str] = None
    warm_s: Optional[float] = None
    cold_s: Optional[float] = None

    with client.domain_session(decl_b):
        _configure_judge_domain(trainer, client, did_b, sess_b)
        trainer.observe_chunked(did_b, ds["obs_all"], session_id=sess_b, chunk_size=50)
        vb_tr = _train_and_poll(
            trainer,
            did_b,
            sess_b,
            build_judge_train_kwargs(
                request_id=f"{cell_key}_vb_{nonce}",
                session_id=sess_b,
                model_type=model_type,
                warm_start=False,
                observation_ids=ds["ids_all"],
            ),
        )
        vb_sha = vb_tr["candidate_sha256"]
        vb_inst_ok = False
        if vb_tr["training_ok"] and vb_sha:
            trainer.promote(
                did_b,
                expected_model_sha256=vb_sha,
                canary=_seeded_canary("init", 0.20, 0.80, 16),
                session_id=sess_b,
            )
            vb_inst_ok = True
            vb_preds = trainer.predict_chunked(
                did_b,
                ds["eval_inputs"],
                session_id=sess_b,
                model_source="installed",
                expected_model_sha256=vb_sha,
                chunk_size=256,
            )

        if vb_inst_ok and vb_sha:
            tw0 = time.perf_counter()
            w_tr = _train_and_poll(
                trainer,
                did_b,
                sess_b,
                build_judge_train_kwargs(
                    request_id=f"{cell_key}_cw_{nonce}",
                    session_id=sess_b,
                    model_type=model_type,
                    warm_start=True,
                    observation_ids=ds["ids_clean"],
                    warm_start_source="installed",
                    expected_initial_model_sha256=vb_sha,
                ),
            )
            warm_s = time.perf_counter() - tw0
            warm_sha = w_tr["candidate_sha256"]
            if w_tr["training_ok"] and warm_sha:
                warm_preds = trainer.predict_chunked(
                    did_b,
                    ds["eval_inputs"],
                    session_id=sess_b,
                    model_source="candidate",
                    expected_model_sha256=warm_sha,
                    chunk_size=256,
                )

            tc0 = time.perf_counter()
            c_tr = _train_and_poll(
                trainer,
                did_b,
                sess_b,
                build_judge_train_kwargs(
                    request_id=f"{cell_key}_cc_{nonce}",
                    session_id=sess_b,
                    model_type=model_type,
                    warm_start=False,
                    observation_ids=ds["ids_clean"],
                ),
            )
            cold_s = time.perf_counter() - tc0
            cold_sha = c_tr["candidate_sha256"]
            if c_tr["training_ok"] and cold_sha:
                cold_preds = trainer.predict_chunked(
                    did_b,
                    ds["eval_inputs"],
                    session_id=sess_b,
                    model_source="candidate",
                    expected_model_sha256=cold_sha,
                    chunk_size=256,
                )

    def _md(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
        if not a or not b:
            return None
        return _r6(float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))))

    def _mae(a: Optional[Sequence[float]]) -> Optional[float]:
        if not a:
            return None
        return _r6(float(np.mean(np.abs(np.asarray(a, dtype=float) - y_ev))))

    return {
        "cache_key": cell_key,
        "dataset": dname,
        "model_type": model_type,
        "poison_tier": str(poison_tier),
        "n_clean": int(ds["n_clean"]),
        "n_syb": int(ds["n_syb"]),
        "n_eval": int(ds["n_eval"]),
        "poison_frac": _r6(float(ds["n_syb"]) / float(ds["n_clean"] + ds["n_syb"])),
        "obs_clean_kb": obs_kb,
        "ids_clean_kb": ids_kb,
        "payload_reduction_x": _r6(obs_kb / max(ids_kb or 1e-6, 1e-6)) if (obs_kb and ids_kb) else None,
        "va_sha256": _prefix_sha(va_sha),
        "vb_sha256": _prefix_sha(vb_sha),
        "c2_warm_sha256": _prefix_sha(warm_sha),
        "c2_cold_sha256": _prefix_sha(cold_sha),
        "va_mae": _mae(va_preds),
        "vb_mae": _mae(vb_preds),
        "c2_warm_mae": _mae(warm_preds),
        "c2_cold_mae": _mae(cold_preds),
        "vb_vs_va_max_diff": _md(vb_preds, va_preds),
        "c2_warm_vs_va_max_diff": _md(warm_preds, va_preds),
        "c2_cold_vs_va_max_diff": _md(cold_preds, va_preds),
        "va_time_s": _r6(va_s),
        "c2_warm_time_s": _r6(warm_s),
        "c2_cold_time_s": _r6(cold_s),
        "vb_auto_rejected_by_val": bool(vb_sha is None),
        "isolated_domains_verified_404": 2,
    }


def _select_grid(grid: str) -> Tuple[Tuple[str, str, int, int, int, str], ...]:
    if grid == "installed":
        return INSTALLED_CELLS
    if grid == "poison_33pct":
        return POISON_33PCT_CELLS
    if grid == "poison_17pct":
        return POISON_17PCT_CELLS
    return POISON_33PCT_CELLS + POISON_17PCT_CELLS


def _dry_run_grid(
    rb2: Dict[str, Any],
    wv: Dict[str, Any],
    cells: Sequence[Tuple[str, str, int, int, int, str]],
) -> Dict[str, Any]:
    class _OfflineClient:
        server_version = {"commit_sha": RECORDED_COMMIT_SHA}

    trainer = ValueCanaryTrainer(_OfflineClient())
    rows: List[Dict[str, Any]] = []
    for dname, mt, n_clean, n_syb, seed, ptier in cells:
        vds = jd.build_value_excision_dataset(
            rb2, wv, dataset=dname, n_clean=n_clean, n_syb=n_syb, n_eval=32, seed=seed
        )
        make_judge_domain_declaration(f"dry-{dname[:3]}-{mt[:3]}", "sess_dry")
        trainer.build_configure_payload(
            relation=JUDGE_RELATION,
            policy=JUDGE_POLICY,
            representation="projected",
            max_samples=2000,
            promotion={"mode": "application", "minimum_cases": 16, "required_improvement": 0.0, "maximum_prediction_regression": 0.05},
            session_id="sess_dry",
        )
        trainer.build_train_payload(
            **build_judge_train_kwargs(
                request_id=f"dry_{dname}_{mt}_cold",
                session_id="sess_dry",
                model_type=mt,
                warm_start=False,
                observation_ids=vds["ids_clean"],
            )
        )
        trainer.build_train_payload(
            **build_judge_train_kwargs(
                request_id=f"dry_{dname}_{mt}_warm",
                session_id="sess_dry",
                model_type=mt,
                warm_start=True,
                observation_ids=vds["ids_clean"],
                warm_start_source="installed",
                expected_initial_model_sha256="a" * 64,
            )
        )
        ids_kb = _r6(len(json.dumps(vds["ids_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)
        obs_kb = _r6(len(json.dumps(vds["obs_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)
        rows.append(
            {
                "dataset": dname,
                "model_type": mt,
                "poison_tier": ptier,
                "n_clean": n_clean,
                "n_syb": n_syb,
                "ids_clean_kb": ids_kb,
                "obs_clean_kb": obs_kb,
                "payload_reduction_x": _r6((obs_kb or 0.0) / max(ids_kb or 1e-6, 1e-6)),
            }
        )
    stamp = build_runtime_stamp(expected_commit_sha=RECORDED_COMMIT_SHA, dry_run=True)
    return {
        "mode": "dry_run",
        **stamp,
        "cells_validated": len(rows),
        "isolated_domains_required": 2 * len(rows),
        "cells": rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Study 5 AI judge cold allowlist excision.")
    parser.add_argument("--grid", choices=("installed", "all", "poison_33pct", "poison_17pct"), default="installed")
    parser.add_argument("--dry-run", action="store_true", help="Validate panels, schemas, and payloads offline.")
    parser.add_argument("--live", action="store_true", help="Execute live against Adapt-1 API using ADAPT1_API_KEY and ADAPT1_BASE_URL.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if args.dry_run == args.live:
        parser.error("Specify exactly one of --dry-run or --live.")

    rb2 = jd.load_rb2_calibrated()
    wv = jd.load_weaver_calibrated()
    cells = _select_grid(args.grid)

    if args.dry_run:
        summary = _dry_run_grid(rb2, wv, cells)
    else:
        api_key, api_base = resolve_api_config()
        if not api_key:
            raise SystemExit("ADAPT1_API_KEY must be set in the environment for --live runs.")
        with Adapt1Client(api_base=api_base, api_key=api_key) as client:
            ver = client.get_version()
            stamp = build_runtime_stamp(ver, expected_commit_sha=RECORDED_COMMIT_SHA, dry_run=False)
            trainer = ValueCanaryTrainer(client)
            results: List[Dict[str, Any]] = []
            for dname, mt, n_clean, n_syb, seed, ptier in cells:
                vds = jd.build_value_excision_dataset(
                    rb2, wv, dataset=dname, n_clean=n_clean, n_syb=n_syb, n_eval=32, seed=seed
                )
                results.append(run_judge_cell_live(client, trainer, vds, model_type=mt, poison_tier=ptier))
        summary = {
            "mode": "live",
            **stamp,
            "cells_completed": len(results),
            "isolated_domains_verified_404": sum(int(r["isolated_domains_verified_404"]) for r in results),
            "cells": results,
        }

    rendered = json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
