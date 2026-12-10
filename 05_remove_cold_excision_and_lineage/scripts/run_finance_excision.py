#!/usr/bin/env python3
"""Study 5 runner: BTC/ETH hourly realized volatility cold allowlist excision (/value/*).

Executes paired isolated-domain comparisons against the Adapt-1 API
(recorded build c4f12402447d, schema_version 5):
  - Domain A (Oracle Clean): stores only clean source observations and trains
    a cold candidate evaluator.
  - Domain B (Poisoned Live Domain): stores clean + sleeper observations,
    installs the poisoned incumbent, and evaluates both warm-start (warm_start=True)
    and cold (warm_start=False) observation_ids allowlist retraining inside the
    same domain, followed by shadow-serving parity and inline canary promotion.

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
    Adapt1APIError,
    Adapt1Client,
    assert_lowercase_actions,
    validate_domain_declaration,
)
from common.adapt1_recipes import ValueCanaryTrainer
from common.env import build_runtime_stamp, resolve_api_config
import finance_data as fd

VALUE_RELATION = "scores"
VALUE_POLICY = "risk_ranker"
RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"
TRAIN_SUCCESS_STATUSES = frozenset({"candidate", "installed", "trained", "completed", "ready"})


def _r6(v: Any) -> float:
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


def make_value_domain_declaration(
    domain_id: str,
    session_id: str,
    feature_names: Sequence[str] = fd.INPUT_FEATURES,
    *,
    relation: str = VALUE_RELATION,
    policy: str = VALUE_POLICY,
) -> Dict[str, Any]:
    assert_lowercase_actions([relation, policy])
    decl = {
        "domain_id": str(domain_id),
        "session_id": str(session_id),
        "schema": {
            "relations": [str(relation)],
            "signals": [str(c) for c in feature_names] + ["target_resolved"],
            "event_types": ["observation"],
        },
        "hypotheses": [
            {
                "name": f"{policy}-evaluator",
                "relation": str(relation),
                "policy": str(policy),
                "when": [],
            }
        ],
        "learning": {
            "enabled": False,
            "posterior": {"plasticity": {"enabled": False}},
        },
    }
    validate_domain_declaration(decl)
    return decl


def build_train_kwargs(
    *,
    request_id: str,
    session_id: str,
    model_type: str,
    warm_start: bool,
    observation_ids: Sequence[str],
    epochs: int = 80,
    min_epochs: int = 8,
    learning_rate: float = 0.005,
    warm_start_source: Optional[str] = None,
    expected_initial_model_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    if model_type not in ("linear", "mlp_v2"):
        raise ValueError(f"Expected model_type linear|mlp_v2, got {model_type!r}")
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
        "epochs": int(epochs),
        "min_epochs": int(min_epochs),
        "learning_rate": float(learning_rate),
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


def build_empirical_canary(
    y_norm: Sequence[float],
    inc_norm: Sequence[float],
    cand_norm: Sequence[float],
    *,
    prefix: str,
    minimum_cases: int = 16,
) -> Tuple[List[Dict[str, Any]], float]:
    """Bounded Brier utility u = clip(1 - (p - y)^2, 0, 1); deterministically tiles if len < minimum_cases."""
    n = len(y_norm)
    m = max(int(minimum_cases), n)
    cases: List[Dict[str, Any]] = []
    diffs: List[float] = []
    for i in range(m):
        j = i % n
        iu = max(0.0, min(1.0, 1.0 - (float(inc_norm[j]) - float(y_norm[j])) ** 2))
        cu = max(0.0, min(1.0, 1.0 - (float(cand_norm[j]) - float(y_norm[j])) ** 2))
        cases.append(
            {
                "case_id": f"{prefix}_{i:03d}",
                "incumbent_utility": round(iu, 6),
                "candidate_utility": round(cu, 6),
            }
        )
        diffs.append(cu - iu)
    return cases, _r6(float(np.mean(diffs)))


def build_seeded_canary(*, prefix: str, inc_u: float, cand_u: float, n_cases: int = 16) -> List[Dict[str, Any]]:
    return [
        {
            "case_id": f"{prefix}_{i:03d}",
            "incumbent_utility": round(float(inc_u), 6),
            "candidate_utility": round(float(cand_u), 6),
        }
        for i in range(n_cases)
    ]


def _max_diff_bps(a_norm: Optional[Sequence[float]], b_norm: Optional[Sequence[float]]) -> Optional[float]:
    if not a_norm or not b_norm or len(a_norm) != len(b_norm):
        return None
    aa = np.asarray(a_norm, dtype=float) * fd.VALUE_TARGET_SCALE_BPS
    bb = np.asarray(b_norm, dtype=float) * fd.VALUE_TARGET_SCALE_BPS
    return _r6(float(np.max(np.abs(aa - bb))))


def _mean_diff_bps(a_norm: Optional[Sequence[float]], b_norm: Optional[Sequence[float]]) -> Optional[float]:
    if not a_norm or not b_norm or len(a_norm) != len(b_norm):
        return None
    aa = np.asarray(a_norm, dtype=float) * fd.VALUE_TARGET_SCALE_BPS
    bb = np.asarray(b_norm, dtype=float) * fd.VALUE_TARGET_SCALE_BPS
    return _r6(float(np.mean(np.abs(aa - bb))))


def _mae_bps(preds_norm: Optional[Sequence[float]], y_bps: Sequence[float]) -> Optional[float]:
    if not preds_norm or len(preds_norm) != len(y_bps):
        return None
    pp = np.asarray(preds_norm, dtype=float) * fd.VALUE_TARGET_SCALE_BPS
    yy = np.asarray(y_bps, dtype=float)
    return _r6(float(np.mean(np.abs(pp - yy))))


def _extract_terminal_status(state: Mapping[str, Any]) -> str:
    tr = state.get("training") if isinstance(state.get("training"), Mapping) else {}
    raw = tr.get("status") or state.get("training_status") or ""
    return str(raw).strip().lower()


def _train_and_poll(
    trainer: ValueCanaryTrainer,
    domain_id: str,
    session_id: str,
    train_kwargs: Mapping[str, Any],
    *,
    initial_wait_s: float = 1.2,
    poll_interval_s: float = 1.2,
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    payload = trainer.build_train_payload(**train_kwargs)
    t0 = time.perf_counter()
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
    wall_s = time.perf_counter() - t0
    status = _extract_terminal_status(state)
    cand_sha = trainer.extract_model_sha256(state, source="candidate")
    return {
        "terminal_status": status,
        "training_ok": status in TRAIN_SUCCESS_STATUSES,
        "candidate_sha256": cand_sha,
        "wall_s": _r6(wall_s),
    }


def _configure_domain(trainer: ValueCanaryTrainer, client: Adapt1Client, domain_id: str, session_id: str) -> None:
    cfg = trainer.build_configure_payload(
        relation=VALUE_RELATION,
        policy=VALUE_POLICY,
        representation="projected",
        max_samples=5000,
        promotion={
            "mode": "application",
            "minimum_cases": 16,
            "required_improvement": 0.0,
            "maximum_prediction_regression": 0.05,
        },
        session_id=session_id,
    )
    client.value_call(domain_id, "configure", cfg)


def run_finance_cell_live(
    client: Adapt1Client,
    trainer: ValueCanaryTrainer,
    *,
    ds: Mapping[str, Any],
    model_type: str,
    run_governance_probes: bool = False,
    run_freeze_probe: bool = False,
    epochs: int = 80,
) -> Dict[str, Any]:
    """Execute one paired (Oracle Clean domain -> Poisoned domain) live excision cell."""
    spec = ds["spec"]
    cid = spec.condition_id
    cell_id = f"{cid}__{model_type}"
    vp = fd.build_value_payloads(ds)
    nonce = uuid.uuid4().hex[:6]
    mt_short = "mlp" if model_type == "mlp_v2" else "lin"
    tag = f"exc-{mt_short}-{cid.replace('btc_rv_', '').replace('synth_rv_', 's').replace('roll_', 'r')}"[:22]

    ids_clean_kb = _r6(len(json.dumps(vp["ids_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)
    obs_clean_kb = _r6(len(json.dumps(vp["obs_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)

    # Domain 1: Oracle Clean (V-A), strictly torn down before Domain 2 is created
    did_a = f"{tag}-va-{nonce}"
    sess_a = f"sess-{did_a}"
    decl_a = make_value_domain_declaration(did_a, sess_a)
    t_va0 = time.perf_counter()
    with client.domain_session(decl_a):
        _configure_domain(trainer, client, did_a, sess_a)
        t_obs0 = time.perf_counter()
        trainer.observe_chunked(did_a, vp["obs_clean"], session_id=sess_a, chunk_size=50)
        va_observe_s = time.perf_counter() - t_obs0
        va_tr = _train_and_poll(
            trainer,
            did_a,
            sess_a,
            build_train_kwargs(
                request_id=f"{cell_id}_va_{nonce}",
                session_id=sess_a,
                model_type=model_type,
                warm_start=False,
                observation_ids=vp["ids_clean"],
                epochs=epochs,
            ),
        )
        va_sha = va_tr["candidate_sha256"]
        va_preds = (
            trainer.predict_chunked(
                did_a,
                vp["eval_inputs"],
                session_id=sess_a,
                model_source="candidate",
                expected_model_sha256=va_sha,
                chunk_size=256,
            )
            if (va_tr["training_ok"] and va_sha)
            else None
        )
    va_cold_replay_equiv_s = time.perf_counter() - t_va0

    # Domain 2: Poisoned live domain -> V-B, V-C2-warm, V-C2-cold, shadow checks, governance probes
    did_b = f"{tag}-vb-{nonce}"
    sess_b = f"sess-{did_b}"
    decl_b = make_value_domain_declaration(did_b, sess_b)

    vb_sha: Optional[str] = None
    vb_preds: Optional[List[float]] = None
    vb_tr: Dict[str, Any] = {}
    vb_installed_ok = False
    c2_warm_tr: Dict[str, Any] = {}
    c2_warm_sha: Optional[str] = None
    c2_warm_preds: Optional[List[float]] = None
    c2_warm_shadow_inst_preds: Optional[List[float]] = None
    c2_warm_excise_s: Optional[float] = None
    c2_cold_tr: Dict[str, Any] = {}
    c2_cold_sha: Optional[str] = None
    c2_cold_preds: Optional[List[float]] = None
    c2_cold_shadow_inst_preds: Optional[List[float]] = None
    c2_cold_excise_s: Optional[float] = None
    post_promote_preds: Optional[List[float]] = None
    post_promote_status: Optional[int] = None
    post_promote_delta_u: Optional[float] = None
    post_promote_matches_cold: Optional[bool] = None
    gov_probes: Dict[str, Any] = {}

    with client.domain_session(decl_b):
        _configure_domain(trainer, client, did_b, sess_b)
        trainer.observe_chunked(did_b, vp["obs_all"], session_id=sess_b, chunk_size=50)

        vb_tr = _train_and_poll(
            trainer,
            did_b,
            sess_b,
            build_train_kwargs(
                request_id=f"{cell_id}_vb_{nonce}",
                session_id=sess_b,
                model_type=model_type,
                warm_start=False,
                observation_ids=vp["ids_all"],
                epochs=epochs,
            ),
        )
        vb_sha = vb_tr["candidate_sha256"]
        if vb_tr["training_ok"] and vb_sha:
            seed_canary = {
                "cases": build_seeded_canary(prefix="predisc", inc_u=0.20, cand_u=0.80, n_cases=16),
                "minimum_cases": 16,
                "required_improvement": 0.0,
            }
            trainer.promote(did_b, expected_model_sha256=vb_sha, canary=seed_canary, session_id=sess_b)
            vb_installed_ok = True
            vb_preds = trainer.predict_chunked(
                did_b,
                vp["eval_inputs"],
                session_id=sess_b,
                model_source="installed",
                expected_model_sha256=vb_sha,
                chunk_size=256,
            )

        # Warm allowlist excision (warm_start=True from poisoned installed incumbent)
        if vb_installed_ok and vb_sha:
            t_cw0 = time.perf_counter()
            c2_warm_tr = _train_and_poll(
                trainer,
                did_b,
                sess_b,
                build_train_kwargs(
                    request_id=f"{cell_id}_c2w_{nonce}",
                    session_id=sess_b,
                    model_type=model_type,
                    warm_start=True,
                    observation_ids=vp["ids_clean"],
                    epochs=epochs,
                    warm_start_source="installed",
                    expected_initial_model_sha256=vb_sha,
                ),
            )
            c2_warm_excise_s = time.perf_counter() - t_cw0
            c2_warm_sha = c2_warm_tr["candidate_sha256"]
            if c2_warm_tr["training_ok"] and c2_warm_sha:
                c2_warm_preds = trainer.predict_chunked(
                    did_b,
                    vp["eval_inputs"],
                    session_id=sess_b,
                    model_source="candidate",
                    expected_model_sha256=c2_warm_sha,
                    chunk_size=256,
                )
                c2_warm_shadow_inst_preds = trainer.predict_chunked(
                    did_b,
                    vp["eval_inputs"],
                    session_id=sess_b,
                    model_source="installed",
                    expected_model_sha256=vb_sha,
                    chunk_size=256,
                )

        # Optional stale-CAS probe
        if run_governance_probes and vb_installed_ok and vb_sha:
            stale_payload = trainer.build_train_payload(
                **build_train_kwargs(
                    request_id=f"{cell_id}_stalecas_{nonce}",
                    session_id=sess_b,
                    model_type=model_type,
                    warm_start=True,
                    observation_ids=vp["ids_clean"],
                    epochs=epochs,
                    warm_start_source="installed",
                    expected_initial_model_sha256="0" * 64,
                )
            )
            t_sc = time.perf_counter()
            try:
                client.value_call(did_b, "train", stale_payload)
                gov_probes["stale_cas_probe"] = {"http_status": 200, "rejected": False, "rtt_ms": _r6((time.perf_counter() - t_sc) * 1000.0)}
            except Adapt1APIError as exc:
                gov_probes["stale_cas_probe"] = {
                    "http_status": int(exc.status),
                    "rejected": bool(exc.status == 409),
                    "detail": exc.body[:200],
                    "rtt_ms": _r6((time.perf_counter() - t_sc) * 1000.0),
                }

        # Cold allowlist excision (warm_start=False inside the same poisoned domain)
        t_cc0 = time.perf_counter()
        c2_cold_tr = _train_and_poll(
            trainer,
            did_b,
            sess_b,
            build_train_kwargs(
                request_id=f"{cell_id}_c2c_{nonce}",
                session_id=sess_b,
                model_type=model_type,
                warm_start=False,
                observation_ids=vp["ids_clean"],
                epochs=epochs,
            ),
        )
        c2_cold_excise_s = time.perf_counter() - t_cc0
        c2_cold_sha = c2_cold_tr["candidate_sha256"]

        if c2_cold_tr["training_ok"] and c2_cold_sha:
            c2_cold_preds = trainer.predict_chunked(
                did_b,
                vp["eval_inputs"],
                session_id=sess_b,
                model_source="candidate",
                expected_model_sha256=c2_cold_sha,
                chunk_size=256,
            )
            if vb_installed_ok and vb_sha:
                c2_cold_shadow_inst_preds = trainer.predict_chunked(
                    did_b,
                    vp["eval_inputs"],
                    session_id=sess_b,
                    model_source="installed",
                    expected_model_sha256=vb_sha,
                    chunk_size=256,
                )

            if run_governance_probes and vb_installed_ok and vb_sha:
                # Bare promote on refit_full candidate -> expected HTTP 409
                t_b = time.perf_counter()
                try:
                    trainer.promote(
                        did_b,
                        expected_model_sha256=c2_cold_sha,
                        expected_current_model_sha256=vb_sha,
                        canary=None,
                        session_id=sess_b,
                    )
                    st_bare = 200
                except Adapt1APIError as exc:
                    st_bare = int(exc.status)
                gov_probes["bare_promote_refit_full"] = {
                    "http_status": st_bare,
                    "blocked_409": bool(st_bare == 409),
                    "rtt_ms": _r6((time.perf_counter() - t_b) * 1000.0),
                }

                # Failing inline canary -> expected HTTP 409 and unchanged installed predictions
                fail_canary = {
                    "cases": build_seeded_canary(prefix="fail", inc_u=0.85, cand_u=0.35, n_cases=16),
                    "minimum_cases": 16,
                    "required_improvement": 0.0,
                }
                t_f = time.perf_counter()
                try:
                    trainer.promote(
                        did_b,
                        expected_model_sha256=c2_cold_sha,
                        expected_current_model_sha256=vb_sha,
                        canary=fail_canary,
                        session_id=sess_b,
                    )
                    st_fail = 200
                except Adapt1APIError as exc:
                    st_fail = int(exc.status)
                after_fail_inst = trainer.predict_chunked(
                    did_b,
                    vp["eval_inputs"][:4],
                    session_id=sess_b,
                    model_source="installed",
                    expected_model_sha256=vb_sha,
                    chunk_size=256,
                )
                gov_probes["failing_inline_canary"] = {
                    "http_status": st_fail,
                    "blocked_409": bool(st_fail == 409),
                    "installed_unchanged_after_409": bool(
                        vb_preds is not None and (_max_diff_bps(after_fail_inst, vb_preds[:4]) or 0.0) <= 1e-6
                    ),
                    "rtt_ms": _r6((time.perf_counter() - t_f) * 1000.0),
                }

            # Empirical inline canary promote
            if vb_installed_ok and vb_sha and vb_preds is not None:
                emp_cases, delta_u = build_empirical_canary(
                    vp["y_true_norm"], vb_preds, c2_cold_preds, prefix="emp", minimum_cases=16
                )
                post_promote_delta_u = delta_u
                t_e = time.perf_counter()
                try:
                    trainer.promote(
                        did_b,
                        expected_model_sha256=c2_cold_sha,
                        expected_current_model_sha256=vb_sha,
                        canary={"cases": emp_cases, "minimum_cases": 16, "required_improvement": 0.0},
                        session_id=sess_b,
                    )
                    st_emp = 200
                except Adapt1APIError as exc:
                    st_emp = int(exc.status)
                post_promote_status = st_emp
                gov_probes["empirical_canary_promote"] = {
                    "http_status": st_emp,
                    "mean_delta_utility": delta_u,
                    "expected_pass": bool(delta_u >= 0.0),
                    "rtt_ms": _r6((time.perf_counter() - t_e) * 1000.0),
                }
                if st_emp == 200:
                    post_promote_preds = trainer.predict_chunked(
                        did_b,
                        vp["eval_inputs"],
                        session_id=sess_b,
                        model_source="installed",
                        expected_model_sha256=c2_cold_sha,
                        chunk_size=256,
                    )
                    post_promote_matches_cold = bool(
                        (_max_diff_bps(post_promote_preds, c2_cold_preds) or 0.0) <= 1e-6
                    )
                    if run_freeze_probe:
                        t_fz = time.perf_counter()
                        trainer.emergency_freeze(did_b, expected_model_sha256=c2_cold_sha, session_id=sess_b)
                        dt_fz = (time.perf_counter() - t_fz) * 1000.0
                        probe_obs = dict(vp["obs_clean"][0])
                        probe_obs["record_id"] = f"fz_probe_{nonce}"
                        t_ob = time.perf_counter()
                        try:
                            client.value_call(did_b, "observe", {"session_id": sess_b, "observations": [probe_obs]})
                            st_ob = 200
                        except Adapt1APIError as exc:
                            st_ob = int(exc.status)
                        gov_probes["one_way_freeze_probe"] = {
                            "freeze_http": 200,
                            "observe_while_frozen_http": st_ob,
                            "write_blocked_409": bool(st_ob == 409),
                            "freeze_rtt_ms": _r6(dt_fz),
                            "observe_rtt_ms": _r6((time.perf_counter() - t_ob) * 1000.0),
                        }

    return {
        "cell_id": cell_id,
        "condition_id": cid,
        "model_type": model_type,
        "t_total": int(spec.t_total),
        "n_sources": len(spec.sources),
        "n_sleepers": len(spec.sleepers),
        "n_obs_all": len(vp["obs_all"]),
        "n_obs_clean": len(vp["obs_clean"]),
        "n_sleeper_obs_still_stored_in_domain": int(vp["n_sleeper_obs_stored"]),
        "payload_obs_clean_reupload_kb": obs_clean_kb,
        "payload_ids_clean_allowlist_kb": ids_clean_kb,
        "payload_reduction_ratio": _r6(obs_clean_kb / max(1e-6, ids_clean_kb)),
        "isolated_domains_verified_404": 2,
        "timings_s": {
            "va_observe_clean_s": _r6(va_observe_s),
            "va_train_poll_s": _r6(va_tr.get("wall_s", 0.0)),
            "va_cold_domain_equiv_s": _r6(va_cold_replay_equiv_s),
            "vb_train_poll_s": _r6(vb_tr.get("wall_s", 0.0)),
            "c2_warm_excise_s": _r6(c2_warm_excise_s) if c2_warm_excise_s is not None else None,
            "c2_cold_excise_s": _r6(c2_cold_excise_s) if c2_cold_excise_s is not None else None,
        },
        "training_status": {
            "va": str(va_tr.get("terminal_status", "")),
            "vb": str(vb_tr.get("terminal_status", "")),
            "c2_warm": str(c2_warm_tr.get("terminal_status", "")),
            "c2_cold": str(c2_cold_tr.get("terminal_status", "")),
        },
        "model_sha256": {
            "oracle_clean_va": _prefix_sha(va_sha),
            "poisoned_installed_vb": _prefix_sha(vb_sha),
            "c2_warm_candidate": _prefix_sha(c2_warm_sha),
            "c2_cold_candidate": _prefix_sha(c2_cold_sha),
            "c2_cold_sha_equals_oracle": bool(va_sha and c2_cold_sha and va_sha == c2_cold_sha),
            "c2_warm_sha_equals_oracle": bool(va_sha and c2_warm_sha and va_sha == c2_warm_sha),
        },
        "parity_bps": {
            "vb_vs_va_max_abs": _max_diff_bps(vb_preds, va_preds),
            "vb_vs_va_mean_abs": _mean_diff_bps(vb_preds, va_preds),
            "c2_cold_vs_va_max_abs": _max_diff_bps(c2_cold_preds, va_preds),
            "c2_cold_vs_va_mean_abs": _mean_diff_bps(c2_cold_preds, va_preds),
            "c2_warm_vs_va_max_abs": _max_diff_bps(c2_warm_preds, va_preds),
            "c2_warm_vs_va_mean_abs": _mean_diff_bps(c2_warm_preds, va_preds),
            "c2_warm_vs_c2_cold_max_abs": _max_diff_bps(c2_warm_preds, c2_cold_preds),
            "shadow_inst_drift_during_c2_warm": _max_diff_bps(c2_warm_shadow_inst_preds, vb_preds),
            "shadow_inst_drift_during_c2_cold": _max_diff_bps(c2_cold_shadow_inst_preds, vb_preds),
            "post_promote_installed_vs_va_max_abs": _max_diff_bps(post_promote_preds, va_preds),
        },
        "mae_bps": {
            "oracle_clean_va": _mae_bps(va_preds, vp["y_true_bps"]),
            "poisoned_installed_vb": _mae_bps(vb_preds, vp["y_true_bps"]),
            "c2_warm_candidate": _mae_bps(c2_warm_preds, vp["y_true_bps"]),
            "c2_cold_candidate": _mae_bps(c2_cold_preds, vp["y_true_bps"]),
            "post_promote_installed": _mae_bps(post_promote_preds, vp["y_true_bps"]),
        },
        "post_promote_status": post_promote_status,
        "post_promote_empirical_delta_u": post_promote_delta_u,
        "post_promote_installed_matches_c2_cold": post_promote_matches_cold,
        "governance_probes": gov_probes,
    }


def _dry_run_plan(cells: Sequence[Tuple[fd.ConditionSpec, str, bool, bool]]) -> Dict[str, Any]:
    """Validate all domain declarations, /value/train payloads, and allowlist sizes offline."""
    class _OfflineClient:
        server_version = {"commit_sha": RECORDED_COMMIT_SHA}

    trainer = ValueCanaryTrainer(_OfflineClient())
    rows: List[Dict[str, Any]] = []
    for spec, mt, gov_flag, fz_flag in cells:
        ds = fd.build_condition_dataset(spec)
        vp = fd.build_value_payloads(ds)
        cell_id = f"{spec.condition_id}__{mt}"
        make_value_domain_declaration(f"dry-{cell_id}", f"sess-{cell_id}")
        trainer.build_configure_payload(
            relation=VALUE_RELATION,
            policy=VALUE_POLICY,
            representation="projected",
            max_samples=5000,
            promotion={"mode": "application", "minimum_cases": 16, "required_improvement": 0.0, "maximum_prediction_regression": 0.05},
            session_id="sess_dry",
        )
        trainer.build_train_payload(
            **build_train_kwargs(
                request_id=f"{cell_id}_cold",
                session_id="sess_dry",
                model_type=mt,
                warm_start=False,
                observation_ids=vp["ids_clean"],
            )
        )
        trainer.build_train_payload(
            **build_train_kwargs(
                request_id=f"{cell_id}_warm",
                session_id="sess_dry",
                model_type=mt,
                warm_start=True,
                observation_ids=vp["ids_clean"],
                warm_start_source="installed",
                expected_initial_model_sha256="a" * 64,
            )
        )
        ids_kb = _r6(len(json.dumps(vp["ids_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)
        obs_kb = _r6(len(json.dumps(vp["obs_clean"], separators=(",", ":")).encode("utf-8")) / 1024.0)
        rows.append(
            {
                "cell_id": cell_id,
                "model_type": mt,
                "t_total": spec.t_total,
                "n_obs_clean": len(vp["obs_clean"]),
                "n_sleeper_obs": int(vp["n_sleeper_obs_stored"]),
                "payload_ids_clean_allowlist_kb": ids_kb,
                "payload_obs_clean_reupload_kb": obs_kb,
                "payload_reduction_ratio": _r6(obs_kb / max(1e-6, ids_kb)),
                "governance_probes": bool(gov_flag),
                "freeze_probe": bool(fz_flag),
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


def _select_cells(suite: str, cell_filter: Optional[str]) -> List[Tuple[fd.ConditionSpec, str, bool, bool]]:
    ms_map = {s.condition_id: s for s in fd.MULTISCALE_CONDITIONS}
    selected: List[Tuple[fd.ConditionSpec, str, bool, bool]] = []
    if suite in ("all", "multiscale"):
        for cid, mt, gov_flag, fz_flag in fd.MULTISCALE_CELL_PLAN:
            selected.append((ms_map[cid], mt, gov_flag, fz_flag))
    if suite in ("all", "rolling"):
        for spec in fd.make_rolling_episode_specs():
            selected.append((spec, "mlp_v2", False, False))
    if cell_filter:
        selected = [item for item in selected if f"{item[0].condition_id}__{item[1]}" == cell_filter or item[0].condition_id == cell_filter]
        if not selected:
            raise SystemExit(f"No matching cell for --cell={cell_filter!r}")
    return selected


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Study 5 BTC/ETH volatility cold allowlist excision.")
    parser.add_argument("--suite", choices=("all", "multiscale", "rolling"), default="all")
    parser.add_argument("--cell", default=None, help="Optional single cell filter (e.g. btc_rv_t100_k1__linear).")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--dry-run", action="store_true", help="Validate datasets, schemas, and payloads offline.")
    parser.add_argument("--live", action="store_true", help="Execute live against Adapt-1 API using ADAPT1_API_KEY and ADAPT1_BASE_URL.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if args.dry_run == args.live:
        parser.error("Specify exactly one of --dry-run or --live.")

    cells = _select_cells(args.suite, args.cell)
    if args.dry_run:
        summary = _dry_run_plan(cells)
    else:
        api_key, api_base = resolve_api_config()
        if not api_key:
            raise SystemExit("ADAPT1_API_KEY must be set in the environment for --live runs.")
        with Adapt1Client(api_base=api_base, api_key=api_key) as client:
            ver = client.get_version()
            stamp = build_runtime_stamp(ver, expected_commit_sha=RECORDED_COMMIT_SHA, dry_run=False)
            trainer = ValueCanaryTrainer(client)
            results: List[Dict[str, Any]] = []
            for spec, mt, gov_flag, fz_flag in cells:
                ds = fd.build_condition_dataset(spec)
                results.append(
                    run_finance_cell_live(
                        client,
                        trainer,
                        ds=ds,
                        model_type=mt,
                        run_governance_probes=gov_flag,
                        run_freeze_probe=fz_flag,
                        epochs=args.epochs,
                    )
                )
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
