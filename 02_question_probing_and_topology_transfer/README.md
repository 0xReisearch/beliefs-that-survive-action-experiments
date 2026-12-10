# 02 Question: Active Probing and Unseen Topology Transfer

## Specification

- **Section:** 02 Question (Studies 2A and 2B)
- **Build:** `c4f12402447d` (`c4f12402447dbd2404aec76fce44bbc275352a8e`, `schema_version: 5`)
- **Isolated Live Domains:** 386 (verified `DELETE 200 -> GET 404`: `83` Study 2A-RPC + `43` Study 2A-BGP + `52` Study 2A-DNS/CDN + `144` Study 2B Stage 1 + `64` Study 2B Stage 0)

### Domain Breakdown Matching Packaged Receipts

| Component | Packaged Live Receipt(s) | Isolated Live Domains (Verified 404) |
|---|---|---:|
| Study 2A-RPC | `results/study2a_rpc_live_episodes.json` (`25` 10-node ID + `25` 16-node scale + `25` 20-node bridge + `8` 16-node safety ablation) | 83 |
| Study 2A-CrossDomain (BGP) | `results/study2a_cross_domain_live_qmdp.json` (`25` QMDP) + `results/study2a_cross_domain_live_safegate.json` (`6` SafeGate calibration/pass + `12` vetoed re-runs) | 43 |
| Study 2A-CrossDomain (DNS/CDN) | `results/study2a_cross_domain_live_qmdp.json` (`25` QMDP) + `results/study2a_cross_domain_live_safegate.json` (`6` SafeGate calibration/pass + `21` vetoed re-runs) | 52 |
| Study 2B-Probing (Stage 1) | `results/study2b_probing_live_episodes.json` (`48` Online Boutique RE1-OB + `48` TrainTicket RE1-TT + `48` BGP-RPC; 4 live arms x 36 OOD episodes) | 144 |
| Study 2B-Probing (Stage 0) | `results/study2b_stage0_world_grid_receipt.json` (`12 + 22 + 25 + 5` world-grid scaling up to 216 latent worlds with 0 timeouts and `falsified_by` checks) | 64 |
| **Total** | **All packaged live receipts** | **386** |

### Sub-Studies and Full Denominators

| Study | Workloads | Executed | Published Literature Refs | Full Denominator | Primary Metric |
|---|---|---:|---:|---:|---|
| 2A-RPC | Microservice RPC cascades: 10-node ID mesh, 16-node scale, 20-node dual-link bridge (25 episodes per tier, 50 pooled OOD) | 10 | 5 (`SARSOP`, `DESPOT`, `POMCP`, `HSVI2`, `CPO`) | `N=15` | Net SLA Payoff (USD), CVaR10 (USD), Catastrophic Commit Rate |
| 2A-CrossDomain | 22-AS BGP route cascades (25 OOD) + 20-node multi-region DNS/CDN edge failover (25 OOD); RL checkpoints `0..20,000` episodes; spoof shift `25% -> 40%` | 13 | 5 (`SARSOP`, `DESPOT`, `POMCP`, `HSVI2`, `CPO`) | `N=18` | Net SLA Payoff (USD), CVaR10 (USD), Catastrophic Commit Rate |
| 2B-Probing | 36 paired unseen outages across 3 trace-derived topologies (`Online Boutique RE1-OB`, `TrainTicket RE1-TT`, `BGP-RPC Hybrid`), `15% / 30% / 45%` sensor lie rates, single- and dual-fault starts, hypothesis falsification (`falsified_by`) | 13 | 5 (`SARSOP`, `DESPOT`, `POMCP`, `HSVI2`, `PBVI`) | `N=18` | Operational Cost (USD), Mis-Remediation Rate, Catastrophic Dual-Fault Rate |

### Observation Feature Configuration (`A1_DiagnosticPlan_FalsifiedBy`)

- `dual_plane_verified` is a public context indicator included in `context.values` when the current noisy plane observation is `(+1, +1)` and either `all_clear_streak >= 2` (two consecutive all-clear observations) or `active_step >= 1` immediately following a single-fault observation `(-1, +1)` or `(+1, -1)`. Absent falsification and verification keys are omitted from `context.values`.

## File Manifest

### `data/`
- `rcaeval_ob_calibration.json`: Empirical z-score telemetry calibration for `Online Boutique (RE1-OB)`.
- `rcaeval_tt_calibration.json`: Empirical z-score telemetry calibration for `TrainTicket (RE1-TT)`.
- `study2a_rpc_topologies.json`: Topology graphs and locked test episode specs for 10-node, 16-node, and 20-node RPC cascades.
- `study2a_cross_domain_topologies.json`: Topology graphs, domain-randomization training graphs, and locked test episode specs for BGP and DNS/CDN failover.
- `study2b_probing_topologies.json`: Trace-derived OOD topologies (`RE1-OB`, `RE1-TT`, `BGP-RPC`), 4 disjoint RL training topologies, and locked 36-episode OOD grid.

### `results/`
- `study2a_rpc_baselines.json`: Compact non-API baseline episode traces and RL checkpoint summaries for Study 2A-RPC.
- `study2a_rpc_live_episodes.json`: Live Adapt-1 QMDP episode traces for Study 2A-RPC (75 benchmark episodes + 8 paired safety ablation episodes; 83 domains).
- `study2a_rpc_scorecard.json`: Study 2A-RPC leaderboard (`N=15`), MCS90, Holm-Wilcoxon tests, RL sample-efficiency curves, safety ablation, and penalty sweep.
- `study2a_cross_domain_baselines.json`: Compact non-API baseline OOD episodes and pooled `0..20,000`-episode RL curves for BGP and DNS/CDN.
- `study2a_cross_domain_live_qmdp.json`: Live `Adapt1_QMDP_Aware` episode traces for BGP (25 domains) and DNS/CDN (25 domains).
- `study2a_cross_domain_live_safegate.json`: Live `Adapt1_QMDP_SafeGate` episode traces and ID calibration for BGP (18 domains) and DNS/CDN (27 domains).
- `study2a_cross_domain_scorecard.json`: Study 2A-CrossDomain leaderboard (`N=18`), BGP and DNS/CDN slices, RL crossovers, and `25% -> 40%` spoof shift.
- `study2b_probing_baselines.json`: Compact non-API baseline OOD episodes (9 executed arms x 36 paired OOD episodes) for Study 2B.
- `study2b_probing_live_episodes.json`: Live Adapt-1 episode traces for all 4 live arms across the 36 paired OOD episodes (`RE1-OB`, `RE1-TT`, `BGP-RPC`; 144 domains).
- `study2b_probing_scorecard.json`: Study 2B leaderboard (`N=18`), per-topology, per-spoof, single/dual-fault start breakdowns, and premature-commit step metrics.
- `study2b_stage0_world_grid_receipt.json`: Study 2B Stage 0 lifecycle receipt (64 domains), 216-world zero-timeout scaling RTTs, auto-mode limit switch, and isolated `falsified_by` flip.

### `scripts/`
- `runtime_utils.py`: Shared wrappers over `common.adapt1_client`, `common.adapt1_recipes`, `common.adapt1_harness`, `common.env`, and `common.stats`.
- `study2a_rpc_env.py`, `study2a_rpc_baselines.py`, `study2a_rpc_live.py`, `study2a_rpc_score.py`: Study 2A-RPC environments, baselines, live Adapt-1 runner, and scorer.
- `study2a_cross_domain_env.py`, `study2a_cross_domain_baselines.py`, `study2a_cross_domain_live.py`, `study2a_cross_domain_score.py`: Study 2A-CrossDomain (BGP + DNS/CDN) environments, baselines, live QMDP/SafeGate runner, and scorer.
- `study2b_probing_env.py`, `study2b_probing_baselines.py`, `study2b_probing_live.py`, `study2b_probing_score.py`: Study 2B active probing environments, baselines, live 4-arm + `falsified_by` runner, and scorer.

## CLI Run Commands

Set `ADAPT1_API_KEY` and `ADAPT1_BASE_URL` (via environment variables or `./.env`; see root `.env.example`) for `--confirm-live` runs; use `--dry-run` for zero-network validation. Scripts write outputs to `./.cache/` by default (pass `--out` to override), while `*_score.py` reads the packaged `results/` inputs by default. Run commands from the repository root:

```bash
# Study 2A-RPC
python3 02_question_probing_and_topology_transfer/scripts/study2a_rpc_baselines.py
python3 02_question_probing_and_topology_transfer/scripts/study2a_rpc_live.py --dry-run
python3 02_question_probing_and_topology_transfer/scripts/study2a_rpc_live.py --confirm-live
python3 02_question_probing_and_topology_transfer/scripts/study2a_rpc_score.py

# Study 2A-CrossDomain (BGP + DNS/CDN)
python3 02_question_probing_and_topology_transfer/scripts/study2a_cross_domain_baselines.py
python3 02_question_probing_and_topology_transfer/scripts/study2a_cross_domain_live.py --dry-run --phase all
python3 02_question_probing_and_topology_transfer/scripts/study2a_cross_domain_live.py --confirm-live --phase all
python3 02_question_probing_and_topology_transfer/scripts/study2a_cross_domain_score.py

# Study 2B-Probing (RE1-OB + RE1-TT + BGP-RPC + falsified_by)
python3 02_question_probing_and_topology_transfer/scripts/study2b_probing_baselines.py
python3 02_question_probing_and_topology_transfer/scripts/study2b_probing_live.py --dry-run --phase all
python3 02_question_probing_and_topology_transfer/scripts/study2b_probing_live.py --confirm-live --phase all
python3 02_question_probing_and_topology_transfer/scripts/study2b_probing_score.py
```
