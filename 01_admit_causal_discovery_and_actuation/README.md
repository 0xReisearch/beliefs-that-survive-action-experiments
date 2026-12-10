# 01 Admit: Interventional Causal Discovery and SLA Actuation

Technical specification, datasets, runnable scripts, and recorded receipts for Study 1A (Interventional Causal Discovery) and Study 1B (Downstream SLA Actuation).

## Execution Metadata

| Field | Value |
| :--- | :--- |
| Commit SHA | `c4f12402447dbd2404aec76fce44bbc275352a8e` (`c4f12402447d`) |
| Schema Version | `5` |
| Source Fingerprint | `sha256:72301e26f3ad24ed90f06bfe36316a2f8cb2e232af56cdd6854069a412b6d83b` |
| Isolated Live Domains | `606` (`300` passive + `161` misspecification + `145` active SLA; `100%` verified `HTTP 404` teardown) |

| Study | Denominator (`N`) | Executed Systems | Published References | Scope |
| :--- | :--- | :--- | :--- | :--- |
| **1A · Causal Discovery** | `23` | `18` (`2` Adapt-1 + `16` external) | `5` (`DCDI`, `ENCO`, `SDCD`, `NOTEARS-MLP`, `CD-NOD`) | `t1_binance`, `t2_cloud_autoscale`, `t3_llm_serving` x `{0, 15, 25, 35, 45}%` forged logs (`n=10` seeds, `N_train=50`, `N_test=256`) |
| **1A · Misspecification** | `23` | `18` (`4` Adapt-1 + `14` external) | `5` (`DCDI`, `ENCO`, `SDCD`, `NOTEARS-MLP`, `CD-NOD`) | `s_nonpoly`, `s_corrunfaith`, `s_purecross`, `s_heavyconf` x `{0, 20}%` forged logs (`N_train=50`, `N_test=256`) |
| **1B · SLA Actuation** | `20` | `16` (`Oracle` + `3` Adapt-1 + `12` external) | `4` (`CausalBO`, `CBO`, `DCDI-Act`, `ENCO-Act`) | `t1_binance`, `t2_cloud_autoscale`, `t3_llm_serving` x `{0, 20, 35}%` forged logs (`9` slices, `90` domain-seeds, `T=32` incidents x `K=8` levers, `-5,000 USD` decoy penalty) |

Locked screening parameters (`Adapt1_CG_deg2_Robust`): `minimum_change_fraction=0.65`, `complexity_penalty=0.015`.
Default screening parameters (`Adapt1_CG_deg2_Default`): `minimum_change_fraction=0.40`, `complexity_penalty=0.002`.

## File Manifest

### `data/`
- `binance_klines_1h.csv`: Binance 1h crypto microstructure panel (`8,000` train rows, `168h` chronological embargo, `4,401` test rows; `8` features).
- `cloud_autoscale_re1ob_panel.csv.gz`: RCAEval RE1-OB Online Boutique Kubernetes telemetry (`125` fault runs, 10s bars; run-disjoint split: `75` train runs / `15,915` rows vs `50` test runs / `10,443` rows).
- `azure_llm_serving_1min_panel.csv.gz`: Microsoft Azure LLM Inference Trace 2024 (`37.5M` requests aggregated into 1-min UTC bars; `48.02h` chronological embargo: `1,440` train / `2,880` embargo dropped / `2,880` test rows).
- `misspec_exogenous_pools.npz`: Two pre-extracted float64 8-column disjoint train/test exogenous background pools (`nonpoly_train` `12,308 x 8` / `nonpoly_test` `1,307 x 8` for `s_nonpoly` and `s_purecross`; `heavyconf_train` `1,458 x 8` / `heavyconf_test` `693 x 8` for `s_heavyconf`; `s_corrunfaith` reads `binance_klines_1h.csv`).
- `panel_provenance.json`: SHA-256 digests, split rules, and column schemas for all data files.

### `scripts/`
- `scm_domains.py`: Disjoint panel loaders, SCM generators, Adapt-1 domain specs, server causal-graph evaluator, and SLA decision scorer.
- `stats_utils.py`: Paired exact Wilcoxon signed-rank + bootstrap 95% CI, Holm-Bonferroni adjustment, and Hansen-Lunde-Nason MCS_90.
- `causal_baselines_lib.py`: Baseline implementations (`ICP_Poly2_OLS`, `ICP_Poly2_Huber`, `GES_Poly2_Huber`, `PC_Poly2_Huber`, `DirectLiNGAM`, `GroupDRO_MLP`, `IRM_MLP`, `V-REx_MLP`, `RANSAC_Poly2`, `Huber_Poly2`, `TabPFN-2.6` / `TabPFN_v2_6`, `CatBoost`, `XGBoost`, `LightGBM`, `PyTorch_MLP`, `Ridge`, `LinUCB`, `NeuralUCB`).
- `run_passive_live.py`, `run_passive_baselines.py`, `score_passive.py`: Study 1A Passive Causal Discovery pipeline.
- `run_misspec_live.py`, `run_misspec_baselines.py`, `score_misspec.py`: Study 1A Misspecification Suite pipeline.
- `run_active_sla_live.py`, `run_active_sla_baselines.py`, `score_active_sla.py`: Study 1B Active SLA Actuation pipeline.

### `results/`
- `study_1a_passive_scorecard.json`: Study 1A Passive scorecard (`N=23`, all `15` domain x poison tables, multi-hop propagation, breaking points, MCS_90, Wilcoxon + Holm).
- `study_1a_passive_live_receipt.json`: Study 1A Passive per-seed live records (`300` isolated domains across `t1_binance`, `t2_cloud_autoscale`, `t3_llm_serving`).
- `study_1a_misspec_scorecard.json`: Study 1A Misspecification scorecard (`N=23`, all `8` scenario x poison slices, pooled paired ablations, MCS_90, Wilcoxon + Holm).
- `study_1a_misspec_live_receipt.json`: Study 1A Misspecification per-seed live records (`161` isolated domains; `160` causal-graph records + `32` MLPv2 records).
- `study_1b_active_sla_scorecard.json`: Study 1B Active SLA scorecard (`N=20`, all `9` domain x poison slices, per-arm win counts, pooled regret by poison level, MCS_90, Wilcoxon + Holm).
- `study_1b_active_sla_live_receipt.json`: Study 1B Active SLA per-seed live records (`145` isolated domains; `144` causal-graph records + `36` MLPv2 records).

## CLI Run Commands

Set environment variables for live API runs (omit `--confirm-live` for zero-network dry-run call metering):

```bash
export ADAPT1_API_KEY="your_api_key_here"
export ADAPT1_BASE_URL="https://api.reilabs.org"
```

Run from the repository root:

```bash
# Confounding and sign-flip precheck (zero API calls)
python3 01_admit_causal_discovery_and_actuation/scripts/scm_domains.py

# Study 1A — Passive Interventional Causal Discovery (dry-run; add --confirm-live for live API)
python3 01_admit_causal_discovery_and_actuation/scripts/run_passive_live.py
python3 01_admit_causal_discovery_and_actuation/scripts/run_passive_baselines.py --workers 4
python3 01_admit_causal_discovery_and_actuation/scripts/score_passive.py \
  --live-receipt 01_admit_causal_discovery_and_actuation/results/study_1a_passive_live_receipt.json \
  --baselines-json .cache/study_1a_passive/baselines_passive.json \
  --output-json .cache/study_1a_passive/scorecard_passive_recomputed.json

# Study 1A — Misspecification Suite (dry-run; add --confirm-live for live API)
python3 01_admit_causal_discovery_and_actuation/scripts/run_misspec_live.py
python3 01_admit_causal_discovery_and_actuation/scripts/run_misspec_baselines.py
python3 01_admit_causal_discovery_and_actuation/scripts/score_misspec.py \
  --live-receipt 01_admit_causal_discovery_and_actuation/results/study_1a_misspec_live_receipt.json \
  --baselines-json .cache/study_1a_misspec/baselines_misspec.json \
  --output-json .cache/study_1a_misspec/scorecard_misspec_recomputed.json

# Study 1B — Active-Decision SLA Actuation (dry-run; add --confirm-live for live API)
python3 01_admit_causal_discovery_and_actuation/scripts/run_active_sla_live.py
python3 01_admit_causal_discovery_and_actuation/scripts/run_active_sla_baselines.py --workers 4
python3 01_admit_causal_discovery_and_actuation/scripts/score_active_sla.py \
  --live-receipt 01_admit_causal_discovery_and_actuation/results/study_1b_active_sla_live_receipt.json \
  --baselines-json .cache/study_1b_active_sla/baselines_active_sla.json \
  --output-json .cache/study_1b_active_sla/scorecard_active_sla_recomputed.json
```
