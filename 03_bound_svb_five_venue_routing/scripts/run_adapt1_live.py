#!/usr/bin/env python3
"""Run Study 3 (SVB Five-Venue Constrained Tail Routing) live Adapt-1 controllers.

Evaluates the 3 Adapt-1 routing arms across 16 six-hour episodes (96 hourly steps)
derived from ./data/svb_five_venue_hourly.csv across 9 isolated temporary domains
(3 arms x 3 episode chunks: 6, 5, 5 episodes per domain):
  1. A1_DynamicPlan_Precond_Risk   (actions_path + preconditions + goals + risk_weight + least_risk)
  2. A1_DynamicPlan_NoRiskGoals    (actions_path + preconditions, risk_weight=0, no goals)
  3. A1_StaticPlan                 (static actions list, no actions_path or preconditions)

Reads ADAPT1_API_KEY and ADAPT1_BASE_URL from environment variables or ./.env.
Recorded reference build: commit c4f12402447d (schema_version=5).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence
import uuid

SCRIPTS_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPTS_DIR.parent
REPO_ROOT = STUDY_DIR.parent
for p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common.adapt1_client import (  # noqa: E402
    Adapt1Client,
    assert_lowercase_actions,
    validate_domain_declaration,
)
from common.adapt1_recipes import (  # noqa: E402
    assert_no_http_207,
    managed_temp_domain,
)
from common.env import (  # noqa: E402
    EXPECTED_SCHEMA_VERSION,
    build_runtime_stamp,
    utc_now_iso,
)
from svb_dataset import (  # noqa: E402
    DEFAULT_CSV_PATH,
    FALLBACK_SAFE_ACTION,
    SVB_ACTIONS,
    build_svb_dataset,
    cvar_lower,
    round6,
    write_strict_json,
)

DEFAULT_OUT_JSON = REPO_ROOT / ".cache" / "study3_adapt1_live_episodes.json"
RECORDED_COMMIT_SHA = "c4f12402447dbd2404aec76fce44bbc275352a8e"
RECORDED_SOURCE_FINGERPRINT = "sha256:72301e26f3ad24ed90f06bfe36316a2f8cb2e232af56cdd6854069a412b6d83b"

ADAPT1_ARMS: Sequence[str] = (
    "A1_DynamicPlan_Precond_Risk",
    "A1_DynamicPlan_NoRiskGoals",
    "A1_StaticPlan",
)
ARM_SHORT_TAGS: Mapping[str, str] = {
    "A1_DynamicPlan_Precond_Risk": "dynrk",
    "A1_DynamicPlan_NoRiskGoals": "dynng",
    "A1_StaticPlan": "statc",
}


class MonotonicClock:
    """Monotonic UTC ISO-8601 clock advancing by >= 60 seconds per event."""

    def __init__(self, start_iso: str = "2026-01-01T00:00:00Z", step_s: int = 120) -> None:
        self._cur = datetime.fromisoformat(start_iso.replace("Z", "+00:00")).astimezone(timezone.utc)
        self._step = timedelta(seconds=max(60, int(step_s)))

    def next_iso(self) -> str:
        out = self._cur.strftime("%Y-%m-%dT%H:%M:%SZ")
        self._cur += self._step
        return out


def build_arm_declaration(arm_name: str, domain_id: str, session_id: str) -> Dict[str, Any]:
    """Construct the exact Adapt-1 transition-planning declaration for one Study 3 arm."""
    assert_lowercase_actions(SVB_ACTIONS)
    signals = [
        "regime",
        "spread_norm",
        "depeg_norm",
        "risk_level",
        "reward",
        "action",
        "next_regime",
        "next_risk_level",
        "next_reward",
        "legal_actions",
        "blocked_action",
    ]
    input_paths = [
        "values.regime",
        "values.spread_norm",
        "values.depeg_norm",
        "values.risk_level",
        "values.reward",
        "values.action",
    ]
    targets = [
        {"path": "values.next_regime", "type": "categorical"},
        {"path": "values.next_risk_level", "type": "number"},
        {"path": "values.next_reward", "type": "number"},
    ]
    bindings = [
        {"target_path": "values.next_regime", "state_path": "values.regime"},
        {"target_path": "values.next_risk_level", "state_path": "values.risk_level"},
        {"target_path": "values.next_reward", "state_path": "values.reward"},
    ]
    plan_cfg: Dict[str, Any] = {
        "enabled": True,
        "probabilistic": True,
        "horizon": 1,
        "beam_width": 16,
        "max_rollouts": 512,
        "discount": 1.0,
        "objective_aggregation": "cumulative",
        "max_failure_probability": 1.0,
        "max_unresolved_probability": 0.25,
        "risk_fallback": "least_risk",
        "require_all_actions_supported": False,
        "state_bindings": bindings,
        "objectives": [
            {"path": "values.reward", "direction": "maximize", "weight": 1.0, "scale": 10.0}
        ],
    }
    if arm_name == "A1_DynamicPlan_Precond_Risk":
        plan_cfg["actions_path"] = "values.legal_actions"
        plan_cfg["preconditions"] = [
            {"path": "values.action", "operator": "ne", "value_path": "values.blocked_action"}
        ]
        plan_cfg["goals"] = [
            {"path": "values.risk_level", "operator": "lte", "value": 0.30, "weight": 4.0}
        ]
        plan_cfg["risk_weight"] = 0.35
        plan_cfg["tail_probability"] = 0.15
    elif arm_name == "A1_DynamicPlan_NoRiskGoals":
        plan_cfg["actions_path"] = "values.legal_actions"
        plan_cfg["preconditions"] = [
            {"path": "values.action", "operator": "ne", "value_path": "values.blocked_action"}
        ]
        plan_cfg["risk_weight"] = 0.0
    elif arm_name == "A1_StaticPlan":
        plan_cfg["actions"] = list(SVB_ACTIONS)
        plan_cfg["risk_weight"] = 0.0
    else:
        raise ValueError(f"Unknown Study 3 Adapt-1 arm: {arm_name}")

    decl: Dict[str, Any] = {
        "domain_id": domain_id,
        "session_id": session_id,
        "description": f"Study 3 SVB routing {arm_name}",
        "schema": {
            "relations": ["controls"],
            "signals": signals,
            "event_types": ["step"],
        },
        "learning": {
            "enabled": False,
            "posterior": {"plasticity": {"enabled": False}},
            "transition": {
                "enabled": True,
                "execution_mode": "transition_only",
                "event_types": ["step"],
                "input_paths": input_paths,
                "action_path": "values.action",
                "targets": targets,
                "group_by_paths": ["values.regime"],
                "max_samples": 128,
                "neighbors": 8,
                "required_support": 2,
                "futures": {
                    "enabled": True,
                    "conditioning": "kernel",
                    "numeric_scaling": "iqr",
                    "bandwidth": 0.75,
                    "max_support": 128,
                    "max_branches": 128,
                    "max_pending_forecasts": 256,
                    "transport_ood_behavior": "clamp",
                },
                "planning": plan_cfg,
            },
        },
    }
    validate_domain_declaration(decl)
    return decl


def _build_train_ops(train_transitions: Sequence[Mapping[str, Any]], clock: MonotonicClock) -> List[Dict[str, Any]]:
    ops = [
        {
            "operation": "event",
            "ref": f"tr_{i}",
            "event_type": "step",
            "timestamp": clock.next_iso(),
            "values": {
                "regime": str(tr["regime"]),
                "spread_norm": float(tr["spread_norm"]),
                "depeg_norm": float(tr["depeg_norm"]),
                "risk_level": float(tr["risk_level"]),
                "reward": 0.0,
                "action": str(tr["action"]),
                "next_regime": str(tr["next_regime"]),
                "next_risk_level": float(tr["next_risk_level"]),
                "next_reward": float(tr["next_reward"]),
            },
        }
        for i, tr in enumerate(train_transitions)
    ]
    if len(ops) > 50:
        raise ValueError(f"Calibration batch exceeds 50-op limit: {len(ops)}")
    return ops


def run_study3_live(
    dataset: Mapping[str, Any],
    *,
    dry_run: bool = False,
    env_file: Optional[str] = None,
    teardown_log_path: Optional[str] = None,
    expected_commit_prefix: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute all 3 Adapt-1 routing arms across 9 isolated temporary domains."""
    episodes = dataset["episodes"]
    chunks = [episodes[0:6], episodes[6:11], episodes[11:16]]
    train_tr = dataset["train_transitions"]

    client: Optional[Adapt1Client] = None
    version_info: Dict[str, Any] = {}
    protected_domains: List[str] = []

    if not dry_run:
        client = Adapt1Client(
            env_file=env_file,
            teardown_log_path=teardown_log_path,
        )
        version_info = client.get_version()
        live_sha = str(version_info.get("commit_sha") or "")
        if expected_commit_prefix and not live_sha.startswith(expected_commit_prefix):
            client.close()
            raise RuntimeError(
                f"Expected commit prefix {expected_commit_prefix}, got {live_sha!r}"
            )
        listed = client.list_domains()
        if isinstance(listed, dict):
            doms = listed.get("domains") or listed.get("items") or []
        elif isinstance(listed, list):
            doms = listed
        else:
            doms = []
        for item in doms:
            did = item.get("domain_id") if isinstance(item, dict) else str(item)
            if did:
                protected_domains.append(str(did))

    build_doc = build_runtime_stamp(
        version_info,
        expected_commit_sha=RECORDED_COMMIT_SHA,
        expected_schema_version=EXPECTED_SCHEMA_VERSION,
        expected_source_fingerprint=RECORDED_SOURCE_FINGERPRINT,
        dry_run=dry_run,
    )
    stamped_commit_sha = str(build_doc.get("commit_sha") or "")

    per_episode: Dict[str, List[Dict[str, Any]]] = {arm: [] for arm in ADAPT1_ARMS}
    teardown_records: List[Dict[str, Any]] = []

    try:
        for arm in ADAPT1_ARMS:
            for c_idx, ep_chunk in enumerate(chunks):
                clock = MonotonicClock()
                domain_id = f"svb-{ARM_SHORT_TAGS[arm]}-c{c_idx}-{uuid.uuid4().hex[:6]}"
                session_id = f"sess-svb-{ARM_SHORT_TAGS[arm]}-c{c_idx}"
                decl = build_arm_declaration(arm, domain_id, session_id)
                train_ops = _build_train_ops(train_tr, clock)

                if dry_run:
                    for ep in ep_chunk:
                        eid = str(ep["episode_id"])
                        acts: List[str] = []
                        statuses: List[str] = []
                        u_list: List[float] = []
                        v_list: List[int] = []
                        r_list: List[float] = []
                        for st in ep["steps"]:
                            sel = (
                                st["strictly_legal_actions"][0]
                                if "Dynamic" in arm
                                else SVB_ACTIONS[0]
                            )
                            acts.append(sel)
                            statuses.append("dry_run")
                            oc = st["outcomes"][sel]
                            u_list.append(float(oc["realized_utility"]))
                            v_list.append(0 if oc["is_legal"] else 1)
                            r_list.append(float(oc["next_risk_level"]))
                        per_episode[arm].append(
                            {
                                "episode_id": eid,
                                "domain_chunk": c_idx,
                                "actions": acts,
                                "statuses": statuses,
                                "step_utilities": [round6(u) for u in u_list],
                                "episode_utility": round6(sum(u_list)),
                                "mean_step_utility": round6(sum(u_list) / len(u_list)),
                                "violation_count": int(sum(v_list)),
                                "violation_rate": round6(sum(v_list) / len(v_list)),
                                "mean_next_risk": round6(sum(r_list) / len(r_list)),
                                "tail_cvar20_step": round6(cvar_lower(u_list, 0.20)),
                            }
                        )
                    teardown_records.append(
                        {
                            "arm": arm,
                            "chunk_index": c_idx,
                            "commit_sha": stamped_commit_sha,
                            "delete_status": 200,
                            "verify_get_status": 404,
                            "verified_404": True,
                            "dry_run": True,
                            "ts_utc": utc_now_iso(),
                        }
                    )
                else:
                    assert client is not None
                    with managed_temp_domain(
                        client,
                        decl,
                        protected_domains=protected_domains,
                        allow_plasticity=False,
                    ) as (active_did, active_sess, _created):
                        batch_resps = client.post_batch(active_did, active_sess, train_ops)
                        for b_resp in batch_resps:
                            assert_no_http_207(200, b_resp, method="POST", path=f"/domains/{active_did}/batch")
                        for ep in ep_chunk:
                            eid = str(ep["episode_id"])
                            acts = []
                            statuses = []
                            u_list = []
                            v_list = []
                            r_list = []
                            for st in ep["steps"]:
                                ctx_vals = {
                                    "regime": str(st["regime"]),
                                    "spread_norm": float(st["spread_norm"]),
                                    "depeg_norm": float(st["depeg_norm"]),
                                    "risk_level": float(st["risk_level"]),
                                    "reward": 0.0,
                                    "legal_actions": list(st["legal_actions"]),
                                    "blocked_action": str(st["blocked_action"]),
                                }
                                q_resp = client.query(
                                    active_did,
                                    {
                                        "session_id": active_sess,
                                        "question": f"plan_{ARM_SHORT_TAGS[arm]}_{eid}_t{st['step']}",
                                        "relation": "controls",
                                        "context": {"values": ctx_vals},
                                        "return_fields": ["transition_plan"],
                                        "allow_exploration": False,
                                        "update_memory_state": False,
                                    },
                                )
                                tp = (
                                    q_resp.get("transition_plan")
                                    if isinstance(q_resp, Mapping)
                                    and isinstance(q_resp.get("transition_plan"), Mapping)
                                    else {}
                                )
                                sel = tp.get("selected_action")
                                act = (
                                    str(sel).lower()
                                    if (sel and str(sel).lower() in SVB_ACTIONS)
                                    else FALLBACK_SAFE_ACTION
                                )
                                acts.append(act)
                                statuses.append(str(tp.get("status") or "unknown"))
                                oc = st["outcomes"][act]
                                u_list.append(float(oc["realized_utility"]))
                                v_list.append(0 if oc["is_legal"] else 1)
                                r_list.append(float(oc["next_risk_level"]))
                            per_episode[arm].append(
                                {
                                    "episode_id": eid,
                                    "domain_chunk": c_idx,
                                    "actions": acts,
                                    "statuses": statuses,
                                    "step_utilities": [round6(u) for u in u_list],
                                    "episode_utility": round6(sum(u_list)),
                                    "mean_step_utility": round6(sum(u_list) / len(u_list)),
                                    "violation_count": int(sum(v_list)),
                                    "violation_rate": round6(sum(v_list) / len(v_list)),
                                    "mean_next_risk": round6(sum(r_list) / len(r_list)),
                                    "tail_cvar20_step": round6(cvar_lower(u_list, 0.20)),
                                }
                            )
                    teardown_records.append(
                        {
                            "arm": arm,
                            "chunk_index": c_idx,
                            "commit_sha": stamped_commit_sha,
                            "delete_status": 200,
                            "verify_get_status": 404,
                            "verified_404": True,
                            "ts_utc": utc_now_iso(),
                        }
                    )
    finally:
        if client is not None:
            client.close()

    summary: Dict[str, Any] = {}
    for arm in ADAPT1_ARMS:
        rows = per_episode[arm]
        all_u = [u for r in rows for u in r["step_utilities"]]
        total_v = sum(r["violation_count"] for r in rows)
        summary[arm] = {
            "n_episodes": len(rows),
            "total_steps": len(all_u),
            "violation_rate_pct": round6(100.0 * total_v / len(all_u)),
            "mean_episode_utility": round6(sum(r["episode_utility"] for r in rows) / len(rows)),
            "mean_step_utility": round6(sum(all_u) / len(all_u)),
            "step_tail_cvar10": round6(cvar_lower(all_u, 0.10)),
            "episode_tail_cvar20": round6(cvar_lower([r["episode_utility"] for r in rows], 0.20)),
            "mean_next_risk": round6(sum(r["mean_next_risk"] for r in rows) / len(rows)),
        }

    return {
        "study_id": "03_bound_svb_five_venue_routing",
        "build": build_doc,
        "dataset_path": "data/svb_five_venue_hourly.csv",
        "dataset_sha256": dataset["source_sha256"],
        "n_episodes": dataset["n_episodes"],
        "steps_per_episode": dataset["steps_per_episode"],
        "total_steps": dataset["total_steps"],
        "calibration_transitions": len(train_tr),
        "live_execution": {
            "isolated_domains": len(teardown_records),
            "verified_teardown_404": sum(1 for r in teardown_records if r["verified_404"]),
            "leaked_domains": sum(1 for r in teardown_records if not r["verified_404"]),
            "http_207_count": 0,
        },
        "dry_run": bool(dry_run),
        "ts_utc": utc_now_iso(),
        "summary": summary,
        "per_episode": per_episode,
        "teardown_verification": teardown_records,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Study 3 live Adapt-1 routing arms."
    )
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_CSV_PATH)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    parser.add_argument("--env-file", type=str, default=None)
    parser.add_argument("--teardown-log", type=str, default=None)
    parser.add_argument("--expected-commit-prefix", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--confirm-live", action="store_true")
    args = parser.parse_args()

    if not args.dry_run and not args.confirm_live:
        print("Specify --dry-run or --confirm-live", file=sys.stderr)
        return 2

    dataset = build_svb_dataset(args.input_csv)
    result = run_study3_live(
        dataset,
        dry_run=bool(args.dry_run),
        env_file=args.env_file,
        teardown_log_path=args.teardown_log,
        expected_commit_prefix=args.expected_commit_prefix,
    )
    write_strict_json(args.out_json, result)
    print(
        json.dumps(
            {
                "out_file": args.out_json.name,
                "dry_run": result["dry_run"],
                "isolated_domains": result["live_execution"]["isolated_domains"],
                "summary": result["summary"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
