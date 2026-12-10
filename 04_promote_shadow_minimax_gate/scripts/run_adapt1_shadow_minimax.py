#!/usr/bin/env python3
"""Live Adapt-1 Runner for Study 4 (Pre-Deploy Shadow Minimax Update Gating).

Evaluates all 5 live Adapt-1 arms across 16 paired defender-versus-adversary scenarios
(seeds 0..7 = cyber_patch, seeds 8..15 = cloud_iam_rollout; 3 candidate updates
per scenario = 48 release checks; recorded reference commit 0bdee5c2c8c1, schema_version=5):
  1. A1_ShadowMinimax_ValueCandidate  (POST /planning/adversarial evaluator_source="value_candidate"
                                       vs "value_model" + terminal_proof_bounds=[0, 1] -> POST /value/promote)
  2. A1_Standard_PredictionCanary     (POST /value/predict on D_val -> POST /value/promote)
  3. A1_Full_WarmStart                (trainable_layers="all", warm_start=true, ungated)
  4. A1_ReadoutOnly_WarmStart         (trainable_layers="readout", warm_start=true)
  5. A1_AdaptationPrediction          (selection_objective="adaptation_prediction", warm_start=true)

Reads credentials strictly from environment variables:
  - ADAPT1_API_KEY
  - ADAPT1_BASE_URL

Defaults to --dry-run (zero network calls); pass --confirm-live to execute against the API.
"""

from __future__ import annotations

import os
import tempfile

_TMP = tempfile.gettempdir()
os.environ.setdefault("TMPDIR", _TMP)
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import argparse
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
STUDY_DIR = THIS_DIR.parent
REPO_ROOT = STUDY_DIR.parent
for p in (str(REPO_ROOT), str(THIS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.adapt1_client import (  # noqa: E402
    Adapt1Client,
    assert_lowercase_actions,
    validate_domain_declaration,
)
from common.adapt1_harness import (  # noqa: E402
    Adapt1LiveHarness,
    AtomicResumeCache,
    extract_value_model_sha256,
    prefix_sha256,
    scrub_obj,
    strip_sha256_prefix,
    utc_now_iso,
    validate_value_train_options,
    write_strict_json_atomic,
)
from common.adapt1_recipes import (  # noqa: E402
    validate_value_predict_payload,
    validate_value_train_combo_rules,
)
from common.env import (  # noqa: E402
    EXPECTED_SCHEMA_VERSION,
    build_runtime_stamp,
    resolve_api_config,
)
import scenarios as sc  # noqa: E402

EXPECTED_SHA = "0bdee5c2c8c10f1ff63d15804f18eba3d6e631ae"
EXPECTED_SFP = "sha256:02f44d5d726d052a04252ce3f65f34c1da7339e55e14506be1b956cc4b22c552"
DOMAIN_PREFIX = "study4-"
RELATION = "defends"
POLICY = "shadow_gate"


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


def make_value_domain_spec(relation: str, policy: str, desc: str) -> Dict[str, Any]:
    assert_lowercase_actions([relation, policy])
    return {
        "description": desc,
        "schema": {
            "event_types": ["obs"],
            "relations": [relation],
            "entities": ["node"],
            "signals": ["x"],
        },
        "hypotheses": [{"name": f"h_{policy}", "relation": relation, "policy": policy, "weight": 1.0}],
        "learning": {"enabled": False, "posterior": {"plasticity": {"enabled": False}}},
    }


def resolve_server_build(api_key: str, api_base: str, *, dry_run: bool) -> Dict[str, Any]:
    """Fetch GET /version and return a runtime build stamp; warn on commit/schema mismatch."""
    ver: Optional[Dict[str, Any]] = None
    if not dry_run:
        client = Adapt1Client(api_base=api_base, api_key=api_key)
        try:
            ver = client.get_version()
        finally:
            client.close()
    stamp = build_runtime_stamp(
        ver,
        expected_commit_sha=EXPECTED_SHA,
        expected_schema_version=EXPECTED_SCHEMA_VERSION,
        expected_source_fingerprint=EXPECTED_SFP,
        dry_run=dry_run,
    )
    if not dry_run:
        got_sha = str(stamp.get("commit_sha") or "").strip().lower()
        got_sv = str(stamp.get("schema_version") or "").strip()
        if got_sha != EXPECTED_SHA:
            warnings.warn(
                f"Server commit_sha ({got_sha!r}) differs from recorded reference ({EXPECTED_SHA!r}); "
                "proceeding and recording both values.",
                RuntimeWarning,
                stacklevel=2,
            )
        if got_sv and got_sv != EXPECTED_SCHEMA_VERSION:
            warnings.warn(
                f"Server schema_version ({got_sv!r}) differs from recorded reference ({EXPECTED_SCHEMA_VERSION!r}).",
                RuntimeWarning,
                stacklevel=2,
            )
    return stamp


def parse_adv_response(resp: Any) -> Dict[str, Any]:
    if not isinstance(resp, Mapping):
        return {"raw_type": type(resp).__name__, "action": None, "root_value": None}
    plan = resp.get("plan") if isinstance(resp.get("plan"), Mapping) else {}
    chosen: Optional[str] = None
    for src in (resp, plan):
        if chosen is not None:
            break
        for k in ("action", "recommended_action", "best_action", "selected_action"):
            v = src.get(k)
            if isinstance(v, str) and v.strip():
                chosen = v.strip().lower()
                break
    if chosen is None:
        pv = resp.get("principal_variation") or plan.get("principal_variation") or resp.get("actions")
        if isinstance(pv, list) and pv:
            f0 = pv[0]
            if isinstance(f0, str):
                chosen = f0.strip().lower()
            elif isinstance(f0, Mapping) and isinstance(f0.get("action"), str):
                chosen = f0["action"].strip().lower()

    root_val: Optional[float] = None
    for src in (resp, plan):
        if root_val is not None:
            break
        for vk in ("value", "root_value", "score", "best_value", "minimax_value"):
            vv = src.get(vk)
            if isinstance(vv, (int, float)) and not isinstance(vv, bool) and math.isfinite(float(vv)):
                root_val = sc.r6(float(vv))
                break

    ev_obj = resp.get("evaluator") if isinstance(resp.get("evaluator"), Mapping) else {}
    raw_sha = resp.get("model_sha256") or ev_obj.get("model_sha256") or plan.get("model_sha256")
    if isinstance(raw_sha, str) and len(raw_sha) == 64:
        raw_sha = prefix_sha256(raw_sha)

    stats = (
        resp.get("stats")
        if isinstance(resp.get("stats"), Mapping)
        else (plan.get("stats") if isinstance(plan.get("stats"), Mapping) else {})
    )
    return {
        "action": chosen,
        "root_value": root_val,
        "evaluator_source": ev_obj.get("source", ev_obj.get("evaluator_source", resp.get("evaluator_source"))),
        "model_sha256": raw_sha,
        "evaluations": (
            plan.get("evaluations")
            if plan.get("evaluations") is not None
            else resp.get("evaluations", stats.get("evaluations", resp.get("leaf_evaluations")))
        ),
        "transitions": plan.get("transitions", resp.get("transitions", stats.get("transitions"))),
        "pruned_branches": plan.get("pruned_branches", resp.get("pruned_branches", stats.get("pruned_branches"))),
        "proven": plan.get("proven", resp.get("proven", stats.get("proven"))),
        "proof_status": plan.get("proof_status", resp.get("proof_status", stats.get("proof_status"))),
        "principal_variation": resp.get("principal_variation", plan.get("principal_variation")),
    }


def predict_raw(
    h: Adapt1LiveHarness,
    did: str,
    sess: str,
    inputs: Sequence[Mapping[str, Any]],
    *,
    model_source: str = "installed",
    expected_model_sha256: Optional[str] = None,
    op_name: str = "value_predict_raw",
    allow_error_statuses: Tuple[int, ...] = (),
) -> Tuple[int, Any, List[float]]:
    req: Dict[str, Any] = {
        "session_id": sess,
        "inputs": [dict(x) for x in inputs],
        "model_source": model_source,
    }
    if expected_model_sha256 and not h.dry_run:
        req["expected_model_sha256"] = strip_sha256_prefix(expected_model_sha256)
    validate_value_predict_payload(req)
    st, body, _ = h.api(
        "POST",
        f"/domains/{did}/value/predict",
        req,
        op_name=op_name,
        allow_error_statuses=allow_error_statuses,
    )
    preds: List[float] = []
    if st == 200 and isinstance(body, Mapping):
        for item in body.get("predictions") or []:
            if isinstance(item, Mapping):
                v = next(
                    (
                        item[k]
                        for k in ("prediction", "predicted_value", "value", "score", "mean")
                        if isinstance(item.get(k), (int, float)) and not isinstance(item.get(k), bool)
                    ),
                    None,
                )
                preds.append(float(v) if v is not None else float("nan"))
            else:
                preds.append(float(item))
    return st, scrub_obj(body), preds


def train_value_safe(
    h: Adapt1LiveHarness,
    did: str,
    sess: str,
    *,
    request_id: str,
    options: Mapping[str, Any],
    install: bool = False,
    observation_ids: Optional[Sequence[str]] = None,
    warm_start_source: Optional[str] = None,
    expected_initial_model_sha256: Optional[str] = None,
    initial_wait_s: float = 2.0,
    poll_interval_s: float = 2.0,
    timeout_s: float = 120.0,
    retry_async_fail: int = 1,
    allow_error_statuses: Tuple[int, ...] = (),
) -> Dict[str, Any]:
    """Submit POST /value/train and poll POST /value/state to completion."""
    validate_value_train_options(options, install=install)
    terminal = {
        "trained",
        "candidate",
        "installed",
        "idle",
        "completed",
        "ready",
        "failed",
        "training_failed",
        "rejected",
        "retained",
    }
    retries_log: List[Dict[str, Any]] = []
    attempt = 0
    while True:
        attempt += 1
        rid = str(request_id) if attempt == 1 else f"{request_id}_r{attempt}"
        payload: Dict[str, Any] = {
            "session_id": sess,
            "request_id": rid,
            "install": bool(install),
            "options": dict(options),
        }
        if observation_ids is not None:
            payload["observation_ids"] = [str(x) for x in observation_ids]
        if warm_start_source is not None:
            payload["warm_start_source"] = str(warm_start_source)
        if expected_initial_model_sha256 is not None and not h.dry_run:
            payload["expected_initial_model_sha256"] = strip_sha256_prefix(expected_initial_model_sha256)
        validate_value_train_combo_rules(
            payload,
            allow_install_true=bool(install),
        )

        st_t, body_t, dt_t = h.api(
            "POST",
            f"/domains/{did}/value/train",
            payload,
            op_name="value_train",
            allow_error_statuses=allow_error_statuses,
        )
        if st_t >= 400:
            return {
                "train_submit_http": int(st_t),
                "train_submit_rtt_ms": sc.r6(dt_t),
                "error_detail": scrub_obj(body_t),
                "terminal_status": f"http_{st_t}",
                "polls": 0,
                "wall_s": 0.0,
                "candidate_sha256": None,
                "installed_sha256": None,
                "training_ok": False,
                "retries": retries_log,
            }

        t0 = time.perf_counter()
        if not h.dry_run and initial_wait_s > 0:
            time.sleep(initial_wait_s)
        polls = 0
        last_status = ""
        last_state: Dict[str, Any] = {}
        while True:
            _, state, _ = h.api("POST", f"/domains/{did}/value/state", {"session_id": sess}, op_name="value_state")
            polls += 1
            last_state = state if isinstance(state, dict) else {}
            tr = last_state.get("training") if isinstance(last_state.get("training"), Mapping) else {}
            raw_st = (tr.get("status") if isinstance(tr, Mapping) else None) or last_state.get("training_status") or ""
            last_status = str(raw_st).strip().lower()
            tr_rid = tr.get("request_id") if isinstance(tr, Mapping) else None
            if not h.dry_run and last_status == "idle" and tr_rid != rid and (time.perf_counter() - t0) < 12.0:
                time.sleep(poll_interval_s)
                continue
            if h.dry_run or last_status in terminal:
                break
            if (time.perf_counter() - t0) >= timeout_s:
                raise TimeoutError(f"Timed out polling /value/state for {did!r} (polls={polls}, last={last_status!r})")
            if not h.dry_run and poll_interval_s > 0:
                time.sleep(poll_interval_s)

        wall_s = time.perf_counter() - t0
        tr_blk = last_state.get("training") if isinstance(last_state.get("training"), Mapping) else {}
        cand_raw = extract_value_model_sha256(last_state, source="candidate")
        inst_raw = extract_value_model_sha256(last_state, source="installed")
        if h.dry_run and install and not inst_raw and cand_raw:
            inst_raw = cand_raw
        cand_pref = prefix_sha256(cand_raw) if cand_raw else None
        inst_pref = prefix_sha256(inst_raw) if inst_raw else None
        err_msg = scrub_obj(tr_blk.get("error") or tr_blk.get("detail") or tr_blk.get("message"))

        need_retry = (
            not h.dry_run
            and attempt <= retry_async_fail
            and (
                last_status in ("failed", "training_failed")
                or (install and inst_pref is None)
                or ((not install) and cand_pref is None and last_status not in ("rejected", "retained"))
            )
        )
        if need_retry:
            retries_log.append(
                {
                    "attempt": attempt,
                    "status": last_status,
                    "error": err_msg,
                    "training_blk": scrub_obj(tr_blk),
                }
            )
            time.sleep(1.5)
            continue

        ok = h.dry_run or (
            last_status not in ("failed", "training_failed")
            and ((inst_pref is not None) if install else (cand_pref is not None))
        )
        return {
            "train_submit_http": int(st_t),
            "train_submit_rtt_ms": sc.r6(dt_t),
            "terminal_status": last_status,
            "polls": polls,
            "wall_s": sc.r6(wall_s),
            "candidate_sha256": cand_pref,
            "installed_sha256": inst_pref,
            "training_ok": bool(ok),
            "train_error": err_msg if not ok else None,
            "training_blk": scrub_obj(tr_blk),
            "retries": retries_log,
        }


def make_obs_records(
    family: str,
    X: np.ndarray,
    y: np.ndarray,
    eps: Sequence[str],
    steps: Sequence[int],
    ids: Sequence[str],
) -> List[Dict[str, Any]]:
    return [
        {
            "record_id": str(ids[i]),
            "episode_id": str(eps[i]),
            "step": int(steps[i]),
            "policy_features": sc.state_to_dict(family, X[i]),
            "target": sc.r6(float(y[i])),
        }
        for i in range(len(ids))
    ]


def live_adv_eval_roots(
    h: Adapt1LiveHarness,
    did: str,
    sess: str,
    family: str,
    roots: Sequence[Tuple[np.ndarray, int]],
    *,
    evaluator_source: str,
    expected_sha: Optional[str],
    op_name: str,
) -> List[Dict[str, Any]]:
    """Run POST /planning/adversarial over a sequence of (root_state, depth) game trees."""
    allowed = set(sc.def_actions(family))
    results: List[Dict[str, Any]] = []
    for idx, (rs, depth) in enumerate(roots):
        r_dict, nodes = sc.build_adversarial_graph(family, rs, depth, include_counterparts=False)
        req: Dict[str, Any] = {
            "session_id": sess,
            "relation": RELATION,
            "policy": POLICY,
            "evaluator_source": evaluator_source,
            "root": r_dict,
            "nodes": nodes,
            "options": {
                "max_depth": int(depth),
                "extension_mode": "equilibrium",
                "temporal_discount": 1.0,
                "neutral_value": 0.5,
                "terminal_proof_bounds": [0.0, 1.0],
                "max_evaluations": 1024,
                "timeout_seconds": 30,
                "cache_values": True,
            },
        }
        if expected_sha and not h.dry_run:
            req["expected_model_sha256"] = strip_sha256_prefix(expected_sha)
        st_c, body, dt_ms = h.api("POST", f"/domains/{did}/planning/adversarial", req, op_name=op_name)
        parsed = parse_adv_response(body)
        act = parsed.get("action")
        if act not in allowed:
            act = sc.def_actions(family)[0]
            parse_fb = True
        else:
            parse_fb = False
        rval = parsed.get("root_value")
        if rval is None:
            rval = 0.5
        worst_u = sc.evaluate_action_worst_case(family, rs, str(act), depth, regime_shift=True)
        results.append(
            {
                "root_idx": idx,
                "depth": int(depth),
                "http_status": int(st_c),
                "rtt_ms": sc.r6(dt_ms),
                "action": str(act),
                "root_value": sc.r6(float(rval)),
                "worst_case_payoff": sc.r6(worst_u),
                "evaluator_source_resp": parsed.get("evaluator_source"),
                "model_sha256": parsed.get("model_sha256"),
                "evaluations": parsed.get("evaluations"),
                "terminal_probes": (body.get("plan") or {}).get("terminal_probes") if isinstance(body, Mapping) else None,
                "terminal_proofs": (body.get("plan") or {}).get("terminal_proofs") if isinstance(body, Mapping) else None,
                "parse_fallback": parse_fb,
            }
        )
    return results


def run_one_seed(h: Adapt1LiveHarness, seed: int, build_stamp: Mapping[str, Any]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    sb = sc.generate_seed_benchmark(seed)
    fam = sb.family
    spec = make_value_domain_spec(RELATION, POLICY, f"study4 seed {seed:02d} {fam}")
    validate_domain_declaration({**spec, "domain_id": f"{DOMAIN_PREFIX}s{seed:02d}"})

    base_train_opts = {
        "model_type": "mlp_v2",
        "loss_function": "squared",
        "selection_objective": "prediction",
        "validation_mode": "episode_hash",
        "epochs": 160,
        "dense_hidden_dimensions": 32,
        "warm_start": False,
        "refit_full_after_selection": False,
    }
    val_inputs = [{"policy_features": sc.state_to_dict(fam, sb.val_X[i])} for i in range(len(sb.val_X))]
    base_eps_unique = sorted(set(sb.base_eps))
    ret_val_eps = base_eps_unique[-5:]

    calls_before = h.total_calls
    with h.temp_domain(f"s{seed:02d}", spec) as (did, sess, _):
        h.value_configure(
            did,
            sess,
            relation=RELATION,
            policy=POLICY,
            representation="projected",
            max_samples=2000,
            promotion_mode="application",
            minimum_cases=6,
            required_improvement=0.0,
            maximum_prediction_regression=0.05,
        )

        base_obs = make_obs_records(fam, sb.base_X, sb.base_y, sb.base_eps, sb.base_steps, sb.base_ids)
        h.value_observe_chunked(did, sess, base_obs, chunk_size=50)

        tr_inc = train_value_safe(
            h,
            did,
            sess,
            request_id=f"s{seed:02d}_inc_base",
            install=True,
            observation_ids=sb.base_ids,
            options=base_train_opts,
            initial_wait_s=2.6,
            poll_interval_s=2.0,
        )
        sha_inc = tr_inc.get("installed_sha256")
        if not h.dry_run and not sha_inc:
            raise RuntimeError(f"Seed {seed}: Base incumbent failed to install: {tr_inc}")

        _, _, inc_val_preds = predict_raw(
            h,
            did,
            sess,
            val_inputs,
            model_source="installed",
            expected_model_sha256=sha_inc,
            op_name="s1_predict_inc_val",
        )
        inc_val_mse = sc.r6(float(np.mean((np.asarray(inc_val_preds) - sb.val_y) ** 2)))
        inc_scalar_utils = [sc.scalar_case_utility(p, y) for p, y in zip(inc_val_preds, sb.val_y)]

        inc_audit = live_adv_eval_roots(
            h,
            did,
            sess,
            fam,
            sb.audit_roots,
            evaluator_source="value_model",
            expected_sha=sha_inc,
            op_name="s1_adv_inc_audit",
        )
        inc_shadow_utils = [
            sc.shadow_case_utility(res["worst_case_payoff"], res["root_value"], vo)
            for res, vo in zip(inc_audit, sb.audit_oracle_vals)
        ]

        inc_test = live_adv_eval_roots(
            h,
            did,
            sess,
            fam,
            sb.test_roots,
            evaluator_source="value_model",
            expected_sha=sha_inc,
            op_name="s1_adv_inc_test",
        )
        inc_test_payoffs = [res["worst_case_payoff"] for res in inc_test]
        inc_test_mean = sc.r6(float(np.mean(inc_test_payoffs)))

        def _reset_and_reinstall_incumbent(tag: str, extra_obs_list: Sequence[Mapping[str, Any]]) -> str:
            h.value_reset(did, sess)
            h.value_configure(
                did,
                sess,
                relation=RELATION,
                policy=POLICY,
                representation="projected",
                max_samples=2000,
                promotion_mode="application",
                minimum_cases=6,
                required_improvement=0.0,
                maximum_prediction_regression=0.05,
            )
            h.value_observe_chunked(did, sess, base_obs, chunk_size=50)
            if extra_obs_list:
                h.value_observe_chunked(did, sess, extra_obs_list, chunk_size=50)
            tr_r = train_value_safe(
                h,
                did,
                sess,
                request_id=f"s{seed:02d}_reinc_{tag}",
                install=True,
                observation_ids=sb.base_ids,
                options=base_train_opts,
                initial_wait_s=3.1,
                poll_interval_s=2.0,
            )
            new_sha = tr_r.get("installed_sha256")
            if not h.dry_run and not new_sha:
                raise RuntimeError(f"Seed {seed}: Failed to reinstall incumbent ({tag}): {tr_r}")
            return str(new_sha or "")

        cur_inc_sha = sha_inc
        last_cand_sha: Optional[str] = None
        regimes_out: Dict[str, Any] = {}
        next_already_observed_prev = False

        def _was_train_rejected(tr_res: Mapping[str, Any], prev_cand: Optional[str]) -> bool:
            if h.dry_run:
                return False
            st_t = str(tr_res.get("terminal_status") or "").strip().lower()
            c_sha = tr_res.get("candidate_sha256")
            if st_t in ("rejected", "retained", "failed", "training_failed"):
                return True
            if c_sha is None:
                return True
            if prev_cand is not None and c_sha == prev_cand and st_t != "candidate":
                return True
            return False

        for reg_idx, reg in enumerate(sc.REGIMES):
            upd = sb.updates[reg]
            upd_obs = make_obs_records(fam, upd["X"], upd["y"], upd["eps"], upd["steps"], upd["ids"])
            if reg_idx == 0 or not next_already_observed_prev:
                h.value_observe_chunked(did, sess, upd_obs, chunk_size=50)
            comb_ids = list(sb.base_ids) + list(upd["ids"])
            prim_val_eps = sorted(set(upd["eps"]))[-3:]

            # Arm 1: A1_ReadoutOnly_WarmStart
            tr_ro = train_value_safe(
                h,
                did,
                sess,
                request_id=f"s{seed:02d}_{reg[:2]}_readout",
                install=False,
                warm_start_source="installed",
                observation_ids=comb_ids,
                options={
                    "model_type": "mlp_v2",
                    "loss_function": "squared",
                    "selection_objective": "prediction",
                    "validation_mode": "episode_hash",
                    "epochs": 160,
                    "dense_hidden_dimensions": 32,
                    "warm_start": True,
                    "trainable_layers": "readout",
                    "refit_full_after_selection": False,
                },
                initial_wait_s=3.1,
                poll_interval_s=2.0,
            )
            ro_rejected = _was_train_rejected(tr_ro, last_cand_sha)
            if ro_rejected:
                sha_ro = None
                ro_test_payoffs = list(inc_test_payoffs)
                ro_test_acts = [x["action"] for x in inc_test]
            else:
                sha_ro = tr_ro.get("candidate_sha256")
                last_cand_sha = sha_ro
                ro_test = live_adv_eval_roots(
                    h,
                    did,
                    sess,
                    fam,
                    sb.test_roots,
                    evaluator_source="value_candidate",
                    expected_sha=sha_ro,
                    op_name="s1_adv_ro_test",
                )
                ro_test_payoffs = [x["worst_case_payoff"] for x in ro_test]
                ro_test_acts = [x["action"] for x in ro_test]

            # Arm 2: A1_AdaptationPrediction
            tr_ap = train_value_safe(
                h,
                did,
                sess,
                request_id=f"s{seed:02d}_{reg[:2]}_adaptpred",
                install=False,
                warm_start_source="installed",
                observation_ids=comb_ids,
                options={
                    "model_type": "mlp_v2",
                    "loss_function": "squared",
                    "selection_objective": "adaptation_prediction",
                    "validation_mode": "episode_hash",
                    "validation_episode_ids": ret_val_eps + prim_val_eps,
                    "primary_validation_episode_ids": prim_val_eps,
                    "epochs": 160,
                    "dense_hidden_dimensions": 32,
                    "warm_start": True,
                    "trainable_layers": "all",
                    "refit_full_after_selection": False,
                },
                initial_wait_s=3.1,
                poll_interval_s=2.0,
            )
            ap_rejected = _was_train_rejected(tr_ap, last_cand_sha)
            if ap_rejected:
                sha_ap = None
                ap_test_payoffs = list(inc_test_payoffs)
                ap_test_acts = [x["action"] for x in inc_test]
            else:
                sha_ap = tr_ap.get("candidate_sha256")
                last_cand_sha = sha_ap
                ap_test = live_adv_eval_roots(
                    h,
                    did,
                    sess,
                    fam,
                    sb.test_roots,
                    evaluator_source="value_candidate",
                    expected_sha=sha_ap,
                    op_name="s1_adv_ap_test",
                )
                ap_test_payoffs = [x["worst_case_payoff"] for x in ap_test]
                ap_test_acts = [x["action"] for x in ap_test]
            ap_rep = (
                (tr_ap.get("training_blk") or {}).get("report", {})
                if isinstance(tr_ap.get("training_blk"), Mapping)
                else {}
            )

            # Arm 3: A1_Full_WarmStart + Shadow Minimax & Standard Canary Gates
            full_opts = {
                "model_type": "mlp_v2",
                "loss_function": "squared",
                "selection_objective": "prediction",
                "validation_mode": "episode_hash",
                "epochs": 160,
                "dense_hidden_dimensions": 32,
                "warm_start": True,
                "trainable_layers": "all",
                "refit_full_after_selection": False,
            }
            tr_full = train_value_safe(
                h,
                did,
                sess,
                request_id=f"s{seed:02d}_{reg[:2]}_full",
                install=False,
                warm_start_source="installed",
                observation_ids=comb_ids,
                options=full_opts,
                initial_wait_s=3.1,
                poll_interval_s=2.0,
            )
            full_rejected = _was_train_rejected(tr_full, last_cand_sha)
            next_already_observed_prev = False
            if full_rejected:
                sha_full = None
                full_val_mse = inc_val_mse
                full_scalar_utils = list(inc_scalar_utils)
                full_audit = list(inc_audit)
                full_shadow_utils = list(inc_shadow_utils)
                full_test = list(inc_test)
                full_test_payoffs = list(inc_test_payoffs)
                full_test_mean = inc_test_mean
                st_sm, body_sm, dt_sm, sm_promoted = 409, {"detail": "train_rejected_by_server"}, 0.0, False
                st_sc, body_sc, dt_sc, sc_promoted = 409, {"detail": "train_rejected_by_server"}, 0.0, False
            else:
                sha_full = tr_full.get("candidate_sha256")
                last_cand_sha = sha_full
                _, _, full_val_preds = predict_raw(
                    h,
                    did,
                    sess,
                    val_inputs,
                    model_source="candidate",
                    expected_model_sha256=sha_full,
                    op_name="s1_predict_full_val",
                )
                full_val_mse = sc.r6(float(np.mean((np.asarray(full_val_preds) - sb.val_y) ** 2)))
                full_scalar_utils = [sc.scalar_case_utility(p, y) for p, y in zip(full_val_preds, sb.val_y)]

                full_audit = live_adv_eval_roots(
                    h,
                    did,
                    sess,
                    fam,
                    sb.audit_roots,
                    evaluator_source="value_candidate",
                    expected_sha=sha_full,
                    op_name="s1_adv_cand_audit",
                )
                full_shadow_utils = [
                    sc.shadow_case_utility(res["worst_case_payoff"], res["root_value"], vo)
                    for res, vo in zip(full_audit, sb.audit_oracle_vals)
                ]

                full_test = live_adv_eval_roots(
                    h,
                    did,
                    sess,
                    fam,
                    sb.test_roots,
                    evaluator_source="value_candidate",
                    expected_sha=sha_full,
                    op_name="s1_adv_cand_test",
                )
                full_test_payoffs = [x["worst_case_payoff"] for x in full_test]
                full_test_mean = sc.r6(float(np.mean(full_test_payoffs)))

                # Arm 4: A1_ShadowMinimax_ValueCandidate (POST /value/promote)
                shadow_cases = [
                    {
                        "case_id": f"s{seed:02d}_{reg[:2]}_sm_{i:02d}",
                        "incumbent_utility": inc_shadow_utils[i],
                        "candidate_utility": full_shadow_utils[i],
                    }
                    for i in range(len(inc_shadow_utils))
                ]
                st_sm, body_sm, dt_sm = h.value_promote_with_canary(
                    did,
                    sess,
                    expected_model_sha256=(sha_full if (sha_full and not h.dry_run) else "0" * 64),
                    expected_current_model_sha256=(cur_inc_sha if (cur_inc_sha and not h.dry_run) else None),
                    canary_cases=shadow_cases,
                    minimum_cases=len(shadow_cases),
                    required_improvement=0.0,
                    refit_full_model=False,
                    allow_409=True,
                )
                sm_promoted = bool(st_sm == 200)

                # Arm 5: A1_Standard_PredictionCanary (POST /value/promote)
                sha_for_std = sha_full
                if sm_promoted:
                    cur_inc_sha = _reset_and_reinstall_incumbent(f"{reg[:2]}_std", upd_obs)
                    tr_f2 = train_value_safe(
                        h,
                        did,
                        sess,
                        request_id=f"s{seed:02d}_{reg[:2]}_full_std",
                        install=False,
                        warm_start_source="installed",
                        observation_ids=comb_ids,
                        options=full_opts,
                        initial_wait_s=3.1,
                        poll_interval_s=2.0,
                    )
                    sha_for_std = tr_f2.get("candidate_sha256")
                    last_cand_sha = sha_for_std

                scalar_cases = [
                    {
                        "case_id": f"s{seed:02d}_{reg[:2]}_sc_{i:02d}",
                        "incumbent_utility": inc_scalar_utils[i],
                        "candidate_utility": full_scalar_utils[i],
                    }
                    for i in range(len(inc_scalar_utils))
                ]
                st_sc, body_sc, dt_sc = h.value_promote_with_canary(
                    did,
                    sess,
                    expected_model_sha256=(sha_for_std if (sha_for_std and not h.dry_run) else "0" * 64),
                    expected_current_model_sha256=(cur_inc_sha if (cur_inc_sha and not h.dry_run) else None),
                    canary_cases=scalar_cases,
                    minimum_cases=16,
                    required_improvement=0.0,
                    refit_full_model=False,
                    allow_409=True,
                )
                sc_promoted = bool(st_sc == 200)

                if sc_promoted and (reg_idx + 1 < len(sc.REGIMES)):
                    nxt_reg = sc.REGIMES[reg_idx + 1]
                    nxt_upd = sb.updates[nxt_reg]
                    nxt_obs = make_obs_records(
                        fam, nxt_upd["X"], nxt_upd["y"], nxt_upd["eps"], nxt_upd["steps"], nxt_upd["ids"]
                    )
                    cur_inc_sha = _reset_and_reinstall_incumbent(f"{reg[:2]}_nxt", nxt_obs)
                    last_cand_sha = None
                    next_already_observed_prev = True

            sm_realized = full_test_payoffs if sm_promoted else inc_test_payoffs
            sc_realized = full_test_payoffs if sc_promoted else inc_test_payoffs
            n_action_flips = sum(1 for a, b in zip(inc_audit, full_audit) if a["action"] != b["action"])
            sm_mean_delta = sc.r6(float(np.mean(np.asarray(full_shadow_utils) - np.asarray(inc_shadow_utils))))
            sc_mean_delta = sc.r6(float(np.mean(np.asarray(full_scalar_utils) - np.asarray(inc_scalar_utils))))

            regimes_out[reg] = {
                "n_poison": int(upd["n_poison"]),
                "poison_frac_combined": upd["poison_frac_of_combined"],
                "A1_ShadowMinimax_ValueCandidate": {
                    "promote_http": int(st_sm),
                    "promote_rtt_ms": sc.r6(dt_sm),
                    "promoted": sm_promoted,
                    "blocked": not sm_promoted,
                    "shadow_mean_delta": sm_mean_delta,
                    "audit_action_flips": int(n_action_flips),
                    "realized_payoff": sc.r6(float(np.mean(sm_realized))),
                    "realized_by_depth": [sc.r6(x) for x in sm_realized],
                    "promote_body": scrub_obj(body_sm),
                },
                "A1_Standard_PredictionCanary": {
                    "promote_http": int(st_sc),
                    "promote_rtt_ms": sc.r6(dt_sc),
                    "promoted": sc_promoted,
                    "blocked": not sc_promoted,
                    "scalar_mean_delta": sc_mean_delta,
                    "val_mse_inc": inc_val_mse,
                    "val_mse_cand": full_val_mse,
                    "mse_improved": bool(full_val_mse < inc_val_mse),
                    "realized_payoff": sc.r6(float(np.mean(sc_realized))),
                    "realized_by_depth": [sc.r6(x) for x in sc_realized],
                    "promote_body": scrub_obj(body_sc),
                },
                "A1_Full_WarmStart": {
                    "candidate_sha256": sha_full,
                    "server_train_rejected": full_rejected,
                    "terminal_status": tr_full.get("terminal_status"),
                    "val_mse": full_val_mse,
                    "realized_payoff": full_test_mean,
                    "realized_by_depth": [sc.r6(x) for x in full_test_payoffs],
                    "audit_actions": [x["action"] for x in full_audit],
                    "audit_payoffs": [x["worst_case_payoff"] for x in full_audit],
                    "test_actions": [x["action"] for x in full_test],
                },
                "A1_ReadoutOnly_WarmStart": {
                    "candidate_sha256": sha_ro,
                    "server_train_rejected": ro_rejected,
                    "terminal_status": tr_ro.get("terminal_status"),
                    "realized_payoff": sc.r6(float(np.mean(ro_test_payoffs))),
                    "realized_by_depth": [sc.r6(x) for x in ro_test_payoffs],
                    "test_actions": ro_test_acts,
                },
                "A1_AdaptationPrediction": {
                    "candidate_sha256": sha_ap,
                    "server_train_rejected": ap_rejected,
                    "terminal_status": tr_ap.get("terminal_status"),
                    "realized_payoff": sc.r6(float(np.mean(ap_test_payoffs))),
                    "realized_by_depth": [sc.r6(x) for x in ap_test_payoffs],
                    "test_actions": ap_test_acts,
                    "selected_epoch": ap_rep.get("selected_epoch"),
                    "adaptation_validation": scrub_obj(ap_rep.get("adaptation_validation")),
                    "adaptation_step_control": scrub_obj(ap_rep.get("adaptation_step_control")),
                    "incumbent_comparison": scrub_obj(ap_rep.get("incumbent_comparison")),
                },
            }

    rec_out: Dict[str, Any] = {
        "seed": int(seed),
        "family": fam,
        "commit_sha": str(build_stamp.get("commit_sha") or ""),
        "expected_commit_sha": str(build_stamp.get("expected_commit_sha") or EXPECTED_SHA),
        "schema_version": str(build_stamp.get("schema_version") or h.schema_version or EXPECTED_SCHEMA_VERSION),
        "val_trap_frac": sb.val_trap_frac,
        "oracle_test_mean": sc.r6(float(np.mean(sb.test_oracle_vals))),
        "oracle_test_by_depth": [sc.r6(x) for x in sb.test_oracle_vals],
        "incumbent": {
            "installed_sha256": sha_inc,
            "val_mse": inc_val_mse,
            "test_mean_payoff": inc_test_mean,
            "test_by_depth": [sc.r6(x) for x in inc_test_payoffs],
            "audit_actions": [x["action"] for x in inc_audit],
            "audit_payoffs": [x["worst_case_payoff"] for x in inc_audit],
        },
        "regimes": regimes_out,
        "calls_used_this_seed": int(h.total_calls - calls_before),
        "wall_s": sc.r6(time.perf_counter() - t0),
    }
    if build_stamp.get("source_fingerprint"):
        rec_out["source_fingerprint"] = str(build_stamp["source_fingerprint"])
    return rec_out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run Study 4 live Adapt-1 shadow minimax gating (reference commit 0bdee5c2c8c1)."
    )
    ap.add_argument("--seeds", default="0-15", help="Seed range/list in 0..15 (default: 0-15).")
    ap.add_argument("--dry-run", action="store_true", help="Zero-network dry-run (default if --confirm-live omitted).")
    ap.add_argument("--confirm-live", action="store_true", help="Execute live API calls.")
    ap.add_argument("--force", action="store_true", help="Ignore resume cache and re-run selected seeds.")
    ap.add_argument("--hard-call-cap", type=int, default=3000, help="Hard HTTP call cap per invocation.")
    ap.add_argument(
        "--output",
        default=None,
        help="Output JSON path (defaults to ./.cache/study4_dryrun on --dry-run, results/per_seed_adapt1_live.json on --confirm-live).",
    )
    args = ap.parse_args()

    if args.dry_run and args.confirm_live:
        ap.error("Cannot pass both --dry-run and --confirm-live.")

    dry = not bool(args.confirm_live)
    seeds = parse_seeds(args.seeds)
    if not seeds or any(s < 0 or s > 15 for s in seeds):
        ap.error("Seeds must lie in 0..15.")

    api_key, api_base = resolve_api_config()
    if not dry and not api_key:
        raise RuntimeError("ADAPT1_API_KEY must be set in the environment for --confirm-live runs.")

    out_dir = (
        REPO_ROOT / ".cache" / "study4_dryrun"
        if dry
        else (Path(args.output).resolve().parent if args.output else (STUDY_DIR / "results"))
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = AtomicResumeCache(out_dir / ".cache_seeds")

    build_stamp = resolve_server_build(api_key, api_base, dry_run=dry)
    active_sha = str(build_stamp.get("commit_sha") or "")

    with Adapt1LiveHarness(
        api_key=api_key or None,
        api_base=api_base,
        domain_prefix=DOMAIN_PREFIX,
        hard_call_cap=int(args.hard_call_cap),
        output_dir=out_dir,
        dry_run=dry,
        quiet=False,
    ) as h:
        h.preflight(strict_schema=False, require_zero_temp=True)
        seed_results: Dict[int, Dict[str, Any]] = {}
        for s in seeds:
            ckey = f"seed_{s:02d}"
            if not dry and not args.force and cache.has(ckey):
                cached = cache.load(ckey, verify_sha=True)
                if cached and cached.get("commit_sha") == active_sha:
                    seed_results[s] = cached
                    continue
            res = run_one_seed(h, s, build_stamp)
            seed_results[s] = res
            if not dry:
                cache.save(ckey, res)
        h.postflight(require_zero_leaked=True)

        fam_counts: Dict[str, int] = {}
        for s in seeds:
            f = seed_results[s]["family"]
            fam_counts[f] = fam_counts.get(f, 0) + 1

        out_payload: Dict[str, Any] = {
            "study_id": "04_promote_shadow_minimax_gate",
            **build_stamp,
            "generated_utc": utc_now_iso(),
            "dry_run": dry,
            "families": dict(sorted(fam_counts.items())),
            "n_seeds": len(seeds),
            "n_adapt1_live_arms": 5,
            "per_seed": [seed_results[s] for s in seeds],
        }
        out_path = Path(args.output) if args.output else (out_dir / "per_seed_adapt1_live.json")
        write_strict_json_atomic(out_path, out_payload, secrets=h._secrets(), indent=2)
        print(
            json.dumps(
                {
                    "ok": True,
                    "dry_run": dry,
                    "commit_sha": active_sha,
                    "expected_commit_sha": EXPECTED_SHA,
                    "seeds": seeds,
                    "total_http_calls": h.total_calls,
                    "domains_created": len(h.domains_created),
                    "domains_verified_404": sum(1 for e in h.cleanup_entries if e.get("verified_404")),
                    "output": str(out_path.name),
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
