#!/usr/bin/env python3
"""Study 1B Live Runner: Active-Decision Downstream SLA Actuation.

Recorded commit: c4f12402447d (schema_version=5).
Domains: t1_binance, t2_cloud_autoscale, t3_llm_serving across {0, 20, 35}% forged logs (9 slices).
Arms:
  - Adapt1_CG_deg2_Robust  (n=10 seeds, mcf=0.65, cp=0.015; 90 isolated domains)
  - Adapt1_CG_deg2_Default (n=6 seeds,  mcf=0.40, cp=0.002; 54 isolated domains)
  - Adapt1_Value_MLPv2     (n=4 seeds, shared /value/* host via observation_ids allowlists; 1 domain)

Reads ADAPT1_API_KEY and ADAPT1_BASE_URL from environment variables (not required in --dry-run mode).
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
for _p in (str(REPO_ROOT), str(THIS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.adapt1_client import validate_domain_declaration  # noqa: E402
from common.adapt1_harness import (  # noqa: E402
    Adapt1LiveHarness,
    AtomicResumeCache,
    MonotonicUTCClock,
    loads_strict_json,
    round6,
    utc_now_iso,
    write_strict_json_atomic,
)
from common.adapt1_recipes import assert_no_http_207, validate_value_train_combo_rules  # noqa: E402
from common.env import (  # noqa: E402
    EXPECTED_SCHEMA_VERSION,
    build_runtime_stamp,
    get_cache_dir,
)
import scm_domains as S  # noqa: E402

RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"
RECORDED_SOURCE_FINGERPRINT = "sha256:72301e26f3ad24ed90f06bfe36316a2f8cb2e232af56cdd6854069a412b6d83b"

DOMAIN_PREFIX = "act1b"
HARD_CAP = 1100

MLPV2_OPTIONS: Dict[str, Any] = {
    "model_type": "mlp_v2",
    "dense_inputs": True,
    "loss_function": "squared",
    "selection_objective": "prediction",
    "validation_mode": "episode_hash",
    "refit_full_after_selection": False,
    "dense_hidden_dimensions": 48,
    "epochs": 140,
    "learning_rate": 0.004,
    "warm_start": False,
}

DOM_CODE = {"t1_binance": "bn", "t2_cloud_autoscale": "cl", "t3_llm_serving": "lm"}


def _rows_to_pf(X: np.ndarray, pnames: Sequence[str]) -> List[Dict[str, float]]:
    return [{pnames[j]: round(float(X[i, j]), 5) for j in range(len(pnames))} for i in range(len(X))]


def _ingest_step_events(h: Adapt1LiveHarness, did: str, sess: str, ds: Mapping[str, Any]) -> Dict[str, Any]:
    """Ingest step events, including neg_y_after (negated target for upper-tail scoring)."""
    Xb = ds["X_before"]
    Xa = ds["X_after"]
    ivs = ds["interventions"]
    vnames = ds["vnames"]
    tidx = int(ds["target_idx"])
    neg_k = f"neg_{S.TARGET_NAME}_after"
    clk = MonotonicUTCClock("2026-06-01T00:00:00Z", 120)
    events: List[Dict[str, Any]] = []
    for i in range(len(Xa)):
        vals: Dict[str, Any] = {"intervention": str(ivs[i]).lower()}
        for j, vn in enumerate(vnames):
            vals[f"{vn}_before"] = round(float(Xb[i, j]), 5)
            vals[f"{vn}_after"] = round(float(Xa[i, j]), 5)
        vals[neg_k] = round(-float(Xa[i, tidx]), 5)
        events.append({
            "ref": f"ev_{i:04d}",
            "event_type": "step",
            "timestamp": clk.next_iso(),
            "values": vals,
            "metadata": {"intervention": str(ivs[i]).lower()},
        })
    req_in = [f"{v}_after" for v in ds["pred_names"]]
    tgts = [f"{S.TARGET_NAME}_after", neg_k]
    res = h.post_events_batch_safe(
        did,
        sess,
        events,
        event_type="step",
        required_input_keys=req_in,
        target_keys=tgts,
        chunk_size=50,
    )
    for st, _ in res:
        assert_no_http_207(st, {})
    return {"n_events": len(events), "n_batches": len(res)}


def _explain_cg(h: Adapt1LiveHarness, did: str, sess: str, ds: Mapping[str, Any], op_name: str) -> Tuple[Dict[str, Any], float]:
    ex_vals: Dict[str, Any] = {f"{v}_before": 0.0 for v in ds["vnames"]}
    for pn in ds["pred_names"]:
        ex_vals[f"{pn}_after"] = 0.25
    ex_vals["intervention"] = "none"
    st_code, ex_b, dt_e = h.api(
        "POST",
        f"/domains/{did}/explain",
        {
            "session_id": sess,
            "relation": "dynamics",
            "question": "explain_cg",
            "update_memory_state": False,
            "context": {"values": ex_vals},
        },
        op_name=op_name,
    )
    assert_no_http_207(st_code, ex_b if isinstance(ex_b, Mapping) else {})
    st = (((ex_b or {}).get("learning_state") or {}).get("subsystems") or {}).get("structured_transition") or {}
    return st.get("causal_graph") or {}, float(dt_e)


def _run_mlpv2_shared(h: Adapt1LiveHarness, domains: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    validate_value_train_combo_rules({"session_id": "s", "request_id": "r", "install": False, "options": MLPV2_OPTIONS})
    pending: List[Tuple[str, int, int, str]] = []
    cached: Dict[str, Dict[str, Any]] = {}
    for dom in domains:
        for p in S.ACTIVE_POISONS:
            for s in seeds:
                ck = f"active_Adapt1_Value_MLPv2_{dom}_p{p:02d}_s{s}"
                if not h.dry_run and h.cache.has(ck):
                    cached[ck] = h.cache.load(ck)  # type: ignore[assignment]
                else:
                    pending.append((dom, p, s, ck))

    if not pending:
        return [cached[f"active_Adapt1_Value_MLPv2_{dom}_p{p:02d}_s{s}"] for dom in domains for p in S.ACTIVE_POISONS for s in seeds]

    pnames = list(S.PRED_NAMES_12)
    all_obs: List[Dict[str, Any]] = []
    obs_ids_by_cell: Dict[str, List[str]] = {}
    ds_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}

    for dom, s in sorted({(dom, s) for dom, _, s, _ in pending}):
        ds0 = S.build_active_instance(dom, s, poison_pct=0)
        ds_cache[(dom, 0, s)] = ds0
        pfs0 = _rows_to_pf(ds0["X_tr_pred"], pnames)
        t0 = S.scale_y_to_01(ds0["y_tr"])
        c_ids: List[str] = []
        for i in range(len(pfs0)):
            rid = f"b_{DOM_CODE[dom]}_s{s}_c_{i:02d}"
            c_ids.append(rid)
            all_obs.append({
                "record_id": rid,
                "episode_id": f"eb_{DOM_CODE[dom]}_s{s}_{i:02d}",
                "step": 0,
                "policy_features": pfs0[i],
                "target": round(float(t0[i]), 6),
            })
        obs_ids_by_cell[f"active_Adapt1_Value_MLPv2_{dom}_p00_s{s}"] = list(c_ids)

        for pv in (20, 35):
            if any(p == pv for d2, p, s2, _ in pending if d2 == dom and s2 == s):
                dsp = S.build_active_instance(dom, s, poison_pct=pv)
                ds_cache[(dom, pv, s)] = dsp
                pois_rows = sorted(
                    set(dsp["poison_meta"]["poisoned_parent_idx"])
                    | set(dsp["poison_meta"]["poisoned_shortcut_idx"])
                )
                pfsp = _rows_to_pf(dsp["X_tr_pred"], pnames)
                tp = S.scale_y_to_01(dsp["y_tr"])
                idsp = list(c_ids)
                for i in pois_rows:
                    rid = f"b_{DOM_CODE[dom]}_s{s}_p{pv}_{i:02d}"
                    idsp[i] = rid
                    all_obs.append({
                        "record_id": rid,
                        "episode_id": f"eb_{DOM_CODE[dom]}_s{s}_{i:02d}",
                        "step": 0,
                        "policy_features": pfsp[i],
                        "target": round(float(tp[i]), 6),
                    })
                obs_ids_by_cell[f"active_Adapt1_Value_MLPv2_{dom}_p{pv:02d}_s{s}"] = idsp

    assert len(all_obs) <= 2000
    spec_v = S.make_value_host_spec("Study 1B Active SLA Value_MLPv2 shared host.")
    validate_domain_declaration({"domain_id": f"{DOMAIN_PREFIX}-valhost", **spec_v})
    with h.temp_domain("b-val-host", spec_v) as (did, sess, _):
        h.value_configure(
            did, sess, relation="score", policy="reg", representation="projected",
            max_samples=2000, promotion_mode="prediction", minimum_cases=16,
            required_improvement=0.0, maximum_prediction_regression=0.90,
        )
        h.value_observe_chunked(did, sess, all_obs, chunk_size=50)

        for dom, p, s, ck in pending:
            ds = ds_cache[(dom, p, s)]
            tr = h.value_train_and_poll(
                did, sess,
                request_id=f"act1b_{DOM_CODE[dom]}_p{p}_s{s}",
                options=MLPV2_OPTIONS,
                install=False,
                observation_ids=obs_ids_by_cell[ck],
                initial_wait_s=6.5,
                poll_interval_s=3.0,
                timeout_s=100.0,
            )
            if not h.dry_run and not tr.get("training_ok"):
                rec = {
                    "cache_key": ck, "part": "part_b", "arm": "Adapt1_Value_MLPv2",
                    "domain": dom, "poison_pct": int(p), "seed": int(s),
                    "train": tr, "training_ok": False, "decision": None,
                    "dry_run": False,
                }
            else:
                X_flat = ds["X_cand_pred"].reshape(S.PART_B_T_INCIDENTS * S.PART_B_K_ARMS, len(pnames))
                inps = [{"policy_features": pf} for pf in _rows_to_pf(X_flat, pnames)]
                p01 = h.value_predict_chunked(
                    did, sess, inps, model_source="candidate",
                    expected_model_sha256=(tr.get("candidate_sha256") if not h.dry_run else None),
                    chunk_size=256,
                )
                if h.dry_run:
                    dec = None
                else:
                    yh = S.invert_y_from_01(np.asarray(p01, dtype=np.float64)).reshape(
                        S.PART_B_T_INCIDENTS, S.PART_B_K_ARMS
                    )
                    dec = S.eval_part_b_decisions(yh, ds)
                rec = {
                    "cache_key": ck, "part": "part_b", "arm": "Adapt1_Value_MLPv2",
                    "domain": dom, "poison_pct": int(p), "seed": int(s),
                    "train": tr, "training_ok": True, "decision": dec,
                    "dry_run": bool(h.dry_run),
                }
            if not h.dry_run:
                h.cache.save(ck, rec)
            cached[ck] = rec

    return [cached[f"active_Adapt1_Value_MLPv2_{dom}_p{p:02d}_s{s}"] for dom in domains for p in S.ACTIVE_POISONS for s in seeds]


def run_active(*, domains: Sequence[str], output_dir: Path, dry_run: bool) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    arm_specs = (
        ("Adapt1_CG_deg2_Robust", "r", S.ROBUST_MCF, S.ROBUST_CP, S.SEEDS_10),
        ("Adapt1_CG_deg2_Default", "d", S.DEFAULT_MCF, S.DEFAULT_CP, S.SEEDS_6),
    )

    with Adapt1LiveHarness(
        domain_prefix=DOMAIN_PREFIX,
        hard_call_cap=HARD_CAP,
        output_dir=output_dir,
        dry_run=dry_run,
        timeout_s=75.0,
        seed=20261229,
        quiet=True,
    ) as h:
        h.cache = AtomicResumeCache(output_dir / "cache")
        h.teardown_log_path = output_dir / "teardown_active_sla.jsonl"
        pref = h.preflight()
        server_version = pref.get("version") or getattr(h, "version_payload", None)

        cg_records: List[Dict[str, Any]] = []
        for dom in domains:
            dc = DOM_CODE[dom]
            for p in S.ACTIVE_POISONS:
                for arm_name, short_a, mcf, cp, seeds in arm_specs:
                    for s in seeds:
                        ck = f"active_{arm_name}_{dom}_p{p:02d}_s{s}"
                        if not dry_run and h.cache.has(ck):
                            cg_records.append(h.cache.load(ck))  # type: ignore[arg-type]
                            continue
                        ds = S.build_active_instance(dom, s, poison_pct=p)
                        spec = S.make_cg_domain_spec(
                            mode_tag=ck[:30],
                            polynomial_degree=2,
                            complexity_penalty=cp,
                            minimum_change_fraction=mcf,
                        )
                        validate_domain_declaration({"domain_id": f"{DOMAIN_PREFIX}-{dc}", **spec})
                        tag = f"b-{short_a}-{dc}-p{p}-s{s}"
                        with h.temp_domain(tag, spec) as (did, sess, _):
                            ing = _ingest_step_events(h, did, sess, ds)
                            cg_raw, dt_e = _explain_cg(h, did, sess, ds, f"ex_b_{dc}")
                            cg_eval = S.eval_exact_server_cg_part_b(cg_raw, ds, 2, dry_run=dry_run)
                        rec = {
                            "cache_key": ck,
                            "part": "part_b",
                            "arm": arm_name,
                            "domain": dom,
                            "poison_pct": int(p),
                            "k_poison": int(ds["k_poison"]),
                            "seed": int(s),
                            "degree": 2,
                            "minimum_change_fraction": float(mcf),
                            "complexity_penalty": float(cp),
                            "ingest": ing,
                            "explain_rtt_ms": round6(dt_e),
                            "cg_eval": cg_eval,
                            "server_edges_raw": list(cg_raw.get("edges") or []) if not dry_run else [],
                            "server_eq_y_raw": next((e for e in (cg_raw.get("equations") or []) if str(e.get("target")) == "y"), None) if not dry_run else None,
                            "dry_run": bool(dry_run),
                        }
                        if not dry_run:
                            h.cache.save(ck, rec)
                        cg_records.append(rec)

        mlp_records = _run_mlpv2_shared(h, domains, S.SEEDS_4)
        h.postflight()
        td_entries = list(h.cleanup_entries)
        if h.teardown_log_path is not None and h.teardown_log_path.is_file():
            rows = [loads_strict_json(ln) for ln in h.teardown_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if rows:
                td_entries = rows
        n_created = len(h.domains_created)
        n_verified = sum(1 for e in td_entries if bool(e.get("verified_404")))
        hyg = h.run_summary()
        hyg["domains_created_count"] = n_created
        hyg["domains_verified_404_count"] = n_verified
        hyg["all_teardowns_verified_404"] = bool(n_created == n_verified and len(td_entries) == n_created)

    stamp = build_runtime_stamp(
        server_version,
        expected_commit_sha=RECORDED_COMMIT_SHA,
        expected_schema_version=EXPECTED_SCHEMA_VERSION,
        expected_source_fingerprint=RECORDED_SOURCE_FINGERPRINT,
        dry_run=dry_run,
    )
    out = {
        "generated_utc": utc_now_iso(),
        "track": "study_1b_active_sla_actuation",
        **stamp,
        "dry_run": bool(dry_run),
        "hygiene": hyg,
        "cg_records": cg_records,
        "mlp_records": mlp_records,
    }
    out_name = "dry_study_1b_active_sla_live_receipt.json" if dry_run else "study_1b_active_sla_live_receipt.json"
    out_path = output_dir / out_name
    write_strict_json_atomic(out_path, out, indent=2)
    print(
        f"DONE study_1b_active_sla (dry={dry_run}): cg={len(cg_records)} mlp={len(mlp_records)} "
        f"calls={hyg['total_http_calls']} out={out_path}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Study 1B Active SLA Actuation live runner.")
    ap.add_argument("--domains", nargs="+", default=list(S.ACTIVE_DOMAINS), choices=S.ACTIVE_DOMAINS)
    ap.add_argument("--output-dir", type=Path, default=get_cache_dir("study_1b_active_sla"))
    ap.add_argument("--confirm-live", action="store_true", help="Execute live API calls (omit for zero-network --dry-run).")
    args = ap.parse_args()
    run_active(domains=args.domains, output_dir=args.output_dir, dry_run=not args.confirm_live)


if __name__ == "__main__":
    main()
