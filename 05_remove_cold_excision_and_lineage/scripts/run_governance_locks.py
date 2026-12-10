#!/usr/bin/env python3
"""Study 5 runner: Lineage and promotion governance lock probes (/value/*).

Verifies the four live governance locks (recorded build c4f12402447d) on the
canonical btc_rv_t100_k1 workload:
  1. Stale CAS SHA-256 rejection on warm_start POST /value/train (HTTP 409).
  2. Bare POST /value/promote block for refit_full_after_selection=true (HTTP 409).
  3. Failing inline canary block on POST /value/promote (HTTP 409) with
     post-rejection installed prediction stability verified.
  4. Passing empirical inline canary promotion on POST /value/promote (HTTP 200)
     with post-promotion installed predictions matching the cold candidate.

Credentials are read strictly from environment variables (ADAPT1_API_KEY,
ADAPT1_BASE_URL) via common.env.resolve_api_config.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
REPO_ROOT = STUDY_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common.adapt1_client import Adapt1Client
from common.adapt1_recipes import ValueCanaryTrainer
from common.env import build_runtime_stamp, resolve_api_config
import finance_data as fd
import run_finance_excision as rfe

RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"


def _get_canonical_spec() -> fd.ConditionSpec:
    for spec in fd.MULTISCALE_CONDITIONS:
        if spec.condition_id == "btc_rv_t100_k1":
            return spec
    raise RuntimeError("Canonical condition btc_rv_t100_k1 not found.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Study 5 /value/* lineage and promotion governance locks.")
    parser.add_argument("--model-type", choices=("linear", "mlp_v2"), default="linear")
    parser.add_argument("--with-freeze", action="store_true", help="Also run one-way /value/freeze -> frozen observe 409 probe.")
    parser.add_argument("--dry-run", action="store_true", help="Validate governance lock payloads offline.")
    parser.add_argument("--live", action="store_true", help="Execute live governance locks against Adapt-1 API.")
    parser.add_argument("--output", default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    if args.dry_run == args.live:
        parser.error("Specify exactly one of --dry-run or --live.")

    spec = _get_canonical_spec()
    ds = fd.build_condition_dataset(spec)
    vp = fd.build_value_payloads(ds)

    if args.dry_run:
        class _OfflineClient:
            server_version = {"commit_sha": RECORDED_COMMIT_SHA}

        trainer = ValueCanaryTrainer(_OfflineClient())
        rfe.make_value_domain_declaration("dry-gov-lock", "sess-dry-gov")
        stale_train = trainer.build_train_payload(
            **rfe.build_train_kwargs(
                request_id="dry_stale_cas",
                session_id="sess-dry-gov",
                model_type=args.model_type,
                warm_start=True,
                observation_ids=vp["ids_clean"],
                warm_start_source="installed",
                expected_initial_model_sha256="0" * 64,
            )
        )
        cold_train = trainer.build_train_payload(
            **rfe.build_train_kwargs(
                request_id="dry_cold_excise",
                session_id="sess-dry-gov",
                model_type=args.model_type,
                warm_start=False,
                observation_ids=vp["ids_clean"],
            )
        )
        fail_canary = rfe.build_seeded_canary(prefix="fail", inc_u=0.85, cand_u=0.35, n_cases=16)
        stamp = build_runtime_stamp(expected_commit_sha=RECORDED_COMMIT_SHA, dry_run=True)
        payload: Dict[str, Any] = {
            "mode": "dry_run",
            **stamp,
            "condition_id": spec.condition_id,
            "model_type": args.model_type,
            "n_obs_clean": len(vp["obs_clean"]),
            "n_sleeper_obs": int(vp["n_sleeper_obs_stored"]),
            "locks_configured": [
                "stale_cas_sha_409",
                "bare_promote_refit_full_409",
                "failing_inline_canary_409",
                "empirical_canary_promote_200",
            ]
            + (["one_way_freeze_observe_409"] if args.with_freeze else []),
            "stale_train_has_cas": "expected_initial_model_sha256" in stale_train,
            "cold_train_warm_start": bool(cold_train["options"]["warm_start"]),
            "failing_canary_cases": len(fail_canary),
        }
    else:
        api_key, api_base = resolve_api_config()
        if not api_key:
            raise SystemExit("ADAPT1_API_KEY must be set in the environment for --live runs.")
        with Adapt1Client(api_base=api_base, api_key=api_key) as client:
            ver = client.get_version()
            stamp = build_runtime_stamp(ver, expected_commit_sha=RECORDED_COMMIT_SHA, dry_run=False)
            trainer = ValueCanaryTrainer(client)
            cell_res = rfe.run_finance_cell_live(
                client,
                trainer,
                ds=ds,
                model_type=args.model_type,
                run_governance_probes=True,
                run_freeze_probe=bool(args.with_freeze),
            )
        payload = {
            "mode": "live",
            **stamp,
            "cell_id": cell_res["cell_id"],
            "parity_bps": cell_res["parity_bps"],
            "post_promote_status": cell_res["post_promote_status"],
            "post_promote_installed_matches_c2_cold": cell_res["post_promote_installed_matches_c2_cold"],
            "governance_probes": cell_res["governance_probes"],
            "isolated_domains_verified_404": cell_res["isolated_domains_verified_404"],
        }

    rendered = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(rendered, encoding="utf-8")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
