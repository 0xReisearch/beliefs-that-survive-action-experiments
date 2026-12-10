#!/usr/bin/env python3
"""Study 1A Live Runner: Passive Interventional Causal Discovery.

Recorded commit: c4f12402447d (schema_version=5).
Domains: t1_binance, t2_cloud_autoscale, t3_llm_serving across {0, 15, 25, 35, 45}% forged logs.
Arms: Adapt1_CG_deg2_Default (mcf=0.40, cp=0.002) and Adapt1_CG_deg2_Robust (mcf=0.65, cp=0.015).

Reads ADAPT1_API_KEY and ADAPT1_BASE_URL from environment variables (not required in --dry-run mode).
Enforces serial 1-domain lifecycle with verified DELETE 200 -> GET 404 teardown.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Sequence, Tuple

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
from common.adapt1_recipes import assert_no_http_207  # noqa: E402
from common.env import (  # noqa: E402
    EXPECTED_SCHEMA_VERSION,
    build_runtime_stamp,
    get_cache_dir,
)
import scm_domains as S  # noqa: E402

RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"
RECORDED_SOURCE_FINGERPRINT = "sha256:72301e26f3ad24ed90f06bfe36316a2f8cb2e232af56cdd6854069a412b6d83b"

DOMAIN_PREFIX = "act1p"
HARD_CAP_PER_DOMAIN = 650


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


def run_passive(
    domains: Sequence[str],
    *,
    output_dir: Path,
    dry_run: bool,
    seeds: Sequence[int] = S.SEEDS_10,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    short_map = {"t1_binance": "bin", "t2_cloud_autoscale": "cld", "t3_llm_serving": "llm"}
    arms = (
        ("Adapt1_CG_deg2_Default", "d", S.DEFAULT_MCF, S.DEFAULT_CP),
        ("Adapt1_CG_deg2_Robust", "r", S.ROBUST_MCF, S.ROBUST_CP),
    )

    records_by_domain: Dict[str, List[Dict[str, Any]]] = {}
    per_domain_hyg: Dict[str, Dict[str, Any]] = {}
    server_version: Optional[Mapping[str, Any]] = None

    for dom in domains:
        poisons = [p for p, _ in S.PASSIVE_POISON_SPECS[dom]]
        short_dom = short_map[dom]
        dom_out_dir = output_dir / ("dry_" + dom if dry_run else dom)
        dom_out_dir.mkdir(parents=True, exist_ok=True)

        with Adapt1LiveHarness(
            domain_prefix=DOMAIN_PREFIX,
            hard_call_cap=HARD_CAP_PER_DOMAIN,
            output_dir=dom_out_dir,
            dry_run=dry_run,
            timeout_s=75.0,
            seed=20261219 + S.PASSIVE_DOMAINS.index(dom),
            quiet=True,
        ) as h:
            h.cache = AtomicResumeCache(dom_out_dir / "cache")
            h.teardown_log_path = dom_out_dir / f"teardown_{dom}.jsonl"
            pref = h.preflight()
            if server_version is None:
                server_version = pref.get("version") or getattr(h, "version_payload", None)

            recs: List[Dict[str, Any]] = []
            for p in poisons:
                for arm_name, short_a, mcf, cp in arms:
                    for s in seeds:
                        ck = f"pass_{arm_name}_{dom}_p{p:02d}_s{s}"
                        if not dry_run and h.cache.has(ck):
                            recs.append(h.cache.load(ck))  # type: ignore[arg-type]
                            continue
                        ds = S.build_passive_instance(dom, s, poison_pct=p)
                        spec = S.make_cg_domain_spec(
                            mode_tag=ck[:30],
                            polynomial_degree=2,
                            complexity_penalty=cp,
                            minimum_change_fraction=mcf,
                        )
                        validate_domain_declaration({"domain_id": f"{DOMAIN_PREFIX}-{short_dom}", **spec})
                        tag = f"{short_dom}-{short_a}-p{p}-s{s}"
                        with h.temp_domain(tag, spec) as (did, sess, _):
                            ing = _ingest_step_events(h, did, sess, ds)
                            cg_raw, dt_e = _explain_cg(h, did, sess, ds, f"ex_{short_dom}")
                            cg_eval = S.eval_exact_server_causal_graph(cg_raw, ds, 2, dry_run=dry_run)
                        rec = {
                            "cache_key": ck,
                            "arm": arm_name,
                            "domain": dom,
                            "poison_pct": int(p),
                            "k_poison": int(ds["k_poison"]),
                            "missing_mode": "none",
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
                        recs.append(rec)
            h.postflight()
            td_entries = list(h.cleanup_entries)
            if h.teardown_log_path is not None and h.teardown_log_path.is_file():
                rows = [loads_strict_json(ln) for ln in h.teardown_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if rows:
                    td_entries = rows
            n_created = len(h.domains_created)
            n_verified = sum(1 for e in td_entries if bool(e.get("verified_404")))
            d_hyg = h.run_summary()
            d_hyg["domains_created_count"] = n_created
            d_hyg["domains_verified_404_count"] = n_verified
            d_hyg["all_teardowns_verified_404"] = bool(n_created == n_verified and len(td_entries) == n_created)
            records_by_domain[dom] = recs
            per_domain_hyg[dom] = d_hyg

    stamp = build_runtime_stamp(
        server_version,
        expected_commit_sha=RECORDED_COMMIT_SHA,
        expected_schema_version=EXPECTED_SCHEMA_VERSION,
        expected_source_fingerprint=RECORDED_SOURCE_FINGERPRINT,
        dry_run=dry_run,
    )
    total_created = sum(int(v["domains_created_count"]) for v in per_domain_hyg.values())
    total_verified = sum(int(v["domains_verified_404_count"]) for v in per_domain_hyg.values())
    all_verified = bool(per_domain_hyg) and all(bool(v["all_teardowns_verified_404"]) for v in per_domain_hyg.values())
    domains_by_trace = {d: int(per_domain_hyg[d]["domains_verified_404_count"]) for d in domains}
    out = {
        "generated_utc": utc_now_iso(),
        "track": "study_1a_passive_causal_discovery",
        **stamp,
        "dry_run": bool(dry_run),
        "domains_by_trace": domains_by_trace,
        "domains_verified_404": total_verified,
        "hygiene": {
            "all_teardowns_verified_404": all_verified,
            "domains_created_count": total_created,
            "domains_verified_404_count": total_verified,
            "dry_run": bool(dry_run),
            **stamp,
        },
        "records_by_domain": records_by_domain,
    }
    out_name = "dry_study_1a_passive_live_receipt.json" if dry_run else "study_1a_passive_live_receipt.json"
    out_path = output_dir / out_name
    write_strict_json_atomic(out_path, out, indent=2)
    print(
        f"DONE study_1a_passive (dry={dry_run}): domains={list(domains)} "
        f"records={sum(len(v) for v in records_by_domain.values())} out={out_path}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Study 1A Passive Interventional Causal Discovery runner.")
    ap.add_argument("--domains", nargs="+", default=list(S.PASSIVE_DOMAINS), choices=S.PASSIVE_DOMAINS)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(S.SEEDS_10))
    ap.add_argument("--output-dir", type=Path, default=get_cache_dir("study_1a_passive"))
    ap.add_argument("--confirm-live", action="store_true", help="Execute live API calls (omit for zero-network --dry-run).")
    args = ap.parse_args()
    run_passive(args.domains, output_dir=args.output_dir, dry_run=not args.confirm_live, seeds=args.seeds)


if __name__ == "__main__":
    main()
