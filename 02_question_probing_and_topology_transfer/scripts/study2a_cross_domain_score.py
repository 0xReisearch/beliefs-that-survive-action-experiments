#!/usr/bin/env python3
"""Compile Study 2A Cross-Domain scorecard (N_full=18: 13 executed + 5 published refs)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List

SCRIPTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPTS_DIR.parent.parent
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from runtime_utils import (  # noqa: E402
    RESULTS_DIR,
    compute_mcs_90,
    compute_sample_efficiency_crossover,
    configure_runtime_env,
    get_cache_dir,
    holm_bonferroni,
    loads_strict_json,
    paired_bootstrap_ci,
    receipt_build_stamp,
    utc_now_iso,
    wilcoxon_two_sided,
    write_strict_json_atomic,
)

configure_runtime_env("study2a_cross_domain")

import numpy as np  # noqa: E402

import study2a_cross_domain_baselines as bl  # noqa: E402
import study2a_cross_domain_env as E  # noqa: E402

DEFAULT_BASELINES = RESULTS_DIR / "study2a_cross_domain_baselines.json"
DEFAULT_QMDP = RESULTS_DIR / "study2a_cross_domain_live_qmdp.json"
DEFAULT_SAFEGATE = RESULTS_DIR / "study2a_cross_domain_live_safegate.json"
DEFAULT_OUT = get_cache_dir() / "study2a_cross_domain_scorecard.json"

TRAIN_EP_LABELS: Dict[str, str] = {
    "Adapt1_QMDP_Aware": "0 (zero-shot)",
    "Adapt1_QMDP_SafeGate": "0 QMDP + 100 ID gate rows",
    "SB3_PPO_DR@20k": "20,000 (DR)",
    "SB3_DQN_DR@20k": "20,000 (DR)",
    "SB3_PPO_Shield@20k": "20,000 (ID + shield)",
    "SB3_PPO@20k": "20,000 (ID)",
    "SB3_DQN@20k": "20,000 (ID)",
    "Bayesian_PF_H2_Node": "0 (zero-shot model)",
    "Bayesian_PF_H2_Axis": "0 (zero-shot model)",
    "StaticThreshold_Safe": "200 (ID cal)",
    "StaticThreshold_Default": "0 (rule)",
    "Greedy": "0 (rule)",
    "Random": "0 (random)",
}


def build_cross_domain_scorecard(
    *,
    baselines_path: Path = DEFAULT_BASELINES,
    qmdp_path: Path = DEFAULT_QMDP,
    safegate_path: Path = DEFAULT_SAFEGATE,
    out_path: Path = DEFAULT_OUT,
) -> Dict[str, Any]:
    bl_doc = loads_strict_json(baselines_path.read_text(encoding="utf-8"))
    qm_doc = loads_strict_json(qmdp_path.read_text(encoding="utf-8"))
    sg_doc = loads_strict_json(safegate_path.read_text(encoding="utf-8"))

    pub_refs = list(E.CROSS_DOMAIN_PUBLISHED_REFS)
    n_unrun = len(pub_refs)

    all_arms_ood: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        "Adapt1_QMDP_Aware": {
            "bgp": qm_doc["per_family"]["bgp"]["episodes"]["ood"],
            "cdn": qm_doc["per_family"]["cdn"]["episodes"]["ood"],
        },
        "Adapt1_QMDP_SafeGate": {
            "bgp": sg_doc["per_family"]["bgp"]["episodes"]["ood"],
            "cdn": sg_doc["per_family"]["cdn"]["episodes"]["ood"],
        },
    }
    cdn_bl_key = "cdn_mesh" if "cdn_mesh" in bl_doc["per_family"] else "cdn"
    for an in bl_doc["per_family"]["bgp"].keys():
        norm_an = an.replace("@20000", "@20k")
        all_arms_ood[norm_an] = {
            "bgp": bl_doc["per_family"]["bgp"][an]["episodes"]["ood"],
            "cdn": bl_doc["per_family"][cdn_bl_key][an]["episodes"]["ood"],
        }

    exec_names = list(all_arms_ood.keys())
    n_exec = len(exec_names)
    n_full = n_exec + n_unrun

    def _rank_slice(slice_key: str, get_eps_fn: Callable[[str], List[Dict[str, Any]]]) -> Dict[str, Any]:
        ep_map = {a: get_eps_fn(a) for a in exec_names}
        sum_map = {a: bl.summarize_cross_episodes(ep_map[a], boot_seed=9100 + len(slice_key) + len(a)) for a in exec_names}
        usd_map = {a: [float(e["net_usd"]) for e in ep_map[a]] for a in exec_names}
        mcs = compute_mcs_90(usd_map, higher_is_better=True, alpha=0.10, n_boot=2000, seed=20261210)
        ref_usd = usd_map["Adapt1_QMDP_Aware"]
        comps = [a for a in exec_names if a != "Adapt1_QMDP_Aware"]
        raw_ps = [wilcoxon_two_sided(ref_usd, usd_map[a]) for a in comps]
        adj_ps = holm_bonferroni(raw_ps)
        p_raw_map = dict(zip(comps, raw_ps))
        p_holm_map = dict(zip(comps, adj_ps))
        ordered = sorted(
            exec_names,
            key=lambda a: (
                -float(sum_map[a]["mean_net_usd"]),
                float(sum_map[a]["catastrophic_commit_pct"]),
                -float(sum_map[a]["cvar_10_usd"]),
                a,
            ),
        )
        rows = []
        for idx, a in enumerate(ordered, start=1):
            sm = sum_map[a]
            diff_m, diff_lo, diff_hi = (
                (0.0, 0.0, 0.0)
                if a == "Adapt1_QMDP_Aware"
                else paired_bootstrap_ci(np.asarray(ref_usd) - np.asarray(usd_map[a]), n_boot=3000, seed=9200 + len(a), digits=2)
            )
            rows.append({
                "rank_executed": idx,
                "rank_label": f"#{idx}/{n_full}",
                "arm": a,
                "train_budget": TRAIN_EP_LABELS.get(a, "unknown"),
                "live_api": a.startswith("Adapt1_"),
                "summary": sm,
                "delta_vs_qmdp_usd": round(-diff_m, 2),
                "qmdp_minus_arm_ci95_usd": [diff_lo, diff_hi],
                "p_wilcoxon_vs_qmdp": p_raw_map.get(a),
                "p_holm_vs_qmdp": p_holm_map.get(a),
                "mcs_90_in": bool(a in mcs["survivors"]),
                "mcs_90_p": mcs["p_values"].get(a),
            })
        return {
            "slice": slice_key,
            "n_episodes": len(ref_usd),
            "n_executed": n_exec,
            "n_unrunnable": n_unrun,
            "n_full": n_full,
            "mcs_90": mcs,
            "rows": rows,
        }

    pooled_tbl = _rank_slice("ood_pooled_50", lambda a: all_arms_ood[a]["bgp"] + all_arms_ood[a]["cdn"])
    bgp_tbl = _rank_slice("bgp_22as_ood_25", lambda a: all_arms_ood[a]["bgp"])
    cdn_tbl = _rank_slice("cdn_20n_ood_25", lambda a: all_arms_ood[a]["cdn"])
    spoof25_tbl = _rank_slice("ood_spoof_025_25", lambda a: [e for e in (all_arms_ood[a]["bgp"] + all_arms_ood[a]["cdn"]) if abs(float(e["p_spoof"]) - 0.25) < 1e-4])
    spoof40_tbl = _rank_slice("ood_spoof_040_25", lambda a: [e for e in (all_arms_ood[a]["bgp"] + all_arms_ood[a]["cdn"]) if abs(float(e["p_spoof"]) - 0.40) < 1e-4])

    qm_bgp_usd = float(bl.summarize_cross_episodes(all_arms_ood["Adapt1_QMDP_Aware"]["bgp"], boot_seed=9197)["mean_net_usd"])
    qm_cdn_usd = float(bl.summarize_cross_episodes(all_arms_ood["Adapt1_QMDP_Aware"]["cdn"], boot_seed=9199)["mean_net_usd"])
    qm_pool_usd = float(bl.summarize_cross_episodes(all_arms_ood["Adapt1_QMDP_Aware"]["bgp"] + all_arms_ood["Adapt1_QMDP_Aware"]["cdn"], boot_seed=9198)["mean_net_usd"])

    crossovers: Dict[str, Any] = {}
    for base_rl, c_rows in (bl_doc.get("pooled_rl_curves") or {}).items():
        crossovers[base_rl] = {
            "pooled_ood": compute_sample_efficiency_crossover([(r["target_episodes"], r["pooled_ood_usd"]) for r in c_rows], qm_pool_usd),
            "bgp_ood": compute_sample_efficiency_crossover([(r["target_episodes"], r["bgp_ood_usd"]) for r in c_rows], qm_bgp_usd),
            "cdn_ood": compute_sample_efficiency_crossover([(r["target_episodes"], r["cdn_ood_usd"]) for r in c_rows], qm_cdn_usd),
            "checkpoints": c_rows,
        }

    s25_map = {r["arm"]: r["summary"]["mean_net_usd"] for r in spoof25_tbl["rows"]}
    s40_map = {r["arm"]: r["summary"]["mean_net_usd"] for r in spoof40_tbl["rows"]}
    spoof_shift = {
        a: {
            "spoof_25_usd": round(float(s25_map[a]), 2),
            "spoof_40_usd": round(float(s40_map[a]), 2),
            "delta_usd": round(float(s40_map[a] - s25_map[a]), 2),
        }
        for a in exec_names
    }

    q_created = qm_doc.get("domains_created") or {}
    s_created = sg_doc.get("domains_created") or {}
    q_doms = qm_doc.get("domains_verified_404") or {}
    s_doms = sg_doc.get("domains_verified_404") or {}
    bgp_q = int(q_doms.get("bgp", 0))
    cdn_q = int(q_doms.get("cdn", 0))
    bgp_sg_g = int(s_doms.get("bgp_gates", 0))
    bgp_sg_r = int(s_doms.get("bgp_reruns", 0))
    cdn_sg_g = int(s_doms.get("cdn_gates", 0))
    cdn_sg_r = int(s_doms.get("cdn_reruns", 0))
    q_total_verified = bgp_q + cdn_q
    s_total_verified = bgp_sg_g + bgp_sg_r + cdn_sg_g + cdn_sg_r

    q_ex = qm_doc.get("execution_summary") if isinstance(qm_doc.get("execution_summary"), dict) else None
    s_ex = sg_doc.get("execution_summary") if isinstance(sg_doc.get("execution_summary"), dict) else None
    if q_ex is not None and s_ex is not None:
        all_verified_404 = bool(
            int(q_ex.get("domains_created_count", 0)) > 0
            and int(q_ex.get("domains_verified_404_count", -1)) == int(q_ex.get("domains_created_count", 0))
            and int(s_ex.get("domains_created_count", 0)) > 0
            and int(s_ex.get("domains_verified_404_count", -1)) == int(s_ex.get("domains_created_count", 0))
        )
    else:
        all_verified_404 = bool(
            q_total_verified > 0
            and s_total_verified > 0
            and int(q_created.get("bgp", -1)) == bgp_q
            and int(q_created.get("cdn", -1)) == cdn_q
            and int(q_created.get("total", -1)) == q_total_verified
            and int(s_created.get("bgp_gates", -1)) == bgp_sg_g
            and int(s_created.get("bgp_reruns", -1)) == bgp_sg_r
            and int(s_created.get("cdn_gates", -1)) == cdn_sg_g
            and int(s_created.get("cdn_reruns", -1)) == cdn_sg_r
            and int(s_created.get("total", -1)) == s_total_verified
        )

    q_cdn_calls = int(
        (qm_doc.get("http_calls_by_family") or {}).get(
            "cdn",
            sum(int(e.get("http_calls", 0)) for e in all_arms_ood["Adapt1_QMDP_Aware"]["cdn"]),
        )
    )
    s_cdn_calls = int(
        (sg_doc.get("http_calls_by_family") or {}).get(
            "cdn",
            sum(int(e.get("http_calls", 0)) for e in all_arms_ood["Adapt1_QMDP_SafeGate"]["cdn"] if e.get("safegate_vetoed")),
        )
    )
    cdn_http_calls = q_cdn_calls + s_cdn_calls

    domain_counts = {
        "bgp_qmdp": bgp_q,
        "bgp_safegate_gates": bgp_sg_g,
        "bgp_safegate_reruns": bgp_sg_r,
        "bgp_total": bgp_q + bgp_sg_g + bgp_sg_r,
        "cdn_qmdp": cdn_q,
        "cdn_safegate_gates": cdn_sg_g,
        "cdn_safegate_reruns": cdn_sg_r,
        "cdn_total": cdn_q + cdn_sg_g + cdn_sg_r,
        "total": q_total_verified + s_total_verified,
        "all_teardowns_verified_404": all_verified_404,
    }

    payload = {
        "study_id": "study_2a_cross_domain_transfer",
        "title": "Zero-Shot Cross-Domain Transfer: 22-AS BGP Cascades & 20-Node Multi-Region DNS/CDN Failover",
        "generated_utc": utc_now_iso(),
        **receipt_build_stamp(qm_doc),
        "cdn_http_calls": cdn_http_calls,
        "denominator": {"n_executed": n_exec, "n_unrunnable_published_refs": n_unrun, "n_full": n_full},
        "published_refs_unrunnable": pub_refs,
        "domains": {
            "bgp": {"id": "bgp_10as_id (10 AS / 16 links)", "ood": "bgp_22as_ood (22 AS / 44 links)", "n_ood": 25, "spoof_split": "13 @ 0.25, 12 @ 0.40"},
            "cdn": {"id": "cdn_8n_id (8 PoP / 12 links)", "ood": "cdn_20n_ood (20 PoP / 38 links)", "n_ood": 25, "spoof_split": "12 @ 0.25, 13 @ 0.40"},
        },
        "pooled_ood": pooled_tbl,
        "bgp_ood": bgp_tbl,
        "cdn_ood": cdn_tbl,
        "spoof_025_ood": spoof25_tbl,
        "spoof_040_ood": spoof40_tbl,
        "spoof_shift_025_to_040": spoof_shift,
        "rl_crossovers": crossovers,
        "domain_counts_verified_404": domain_counts,
    }
    write_strict_json_atomic(out_path, payload, indent=2)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Score Study 2A Cross-Domain BGP + DNS/CDN results.")
    ap.add_argument("--baselines", type=Path, default=DEFAULT_BASELINES)
    ap.add_argument("--qmdp", type=Path, default=DEFAULT_QMDP)
    ap.add_argument("--safegate", type=Path, default=DEFAULT_SAFEGATE)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    sc = build_cross_domain_scorecard(
        baselines_path=args.baselines,
        qmdp_path=args.qmdp,
        safegate_path=args.safegate,
        out_path=args.out,
    )
    for r in sc["pooled_ood"]["rows"][:5]:
        s = r["summary"]
        print(f"{r['rank_label']:6s} {r['arm']:24s} net={s['mean_net_usd']:+9.1f} USD cat={s['catastrophic_commit_count']}/{s['n']}")


if __name__ == "__main__":
    main()
