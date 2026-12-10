# 03 Bound — SVB Five-Venue Constrained Tail Routing

## Specification

- **Study ID:** `03_bound_svb_five_venue_routing`
- **Recorded Build:** `c4f12402447d` (`c4f12402447dbd2404aec76fce44bbc275352a8e`, `schema_version=5`)
- **Isolated Live Domains:** `9` (`3` Adapt-1 arms x `3` episode chunks; `9/9` verified `DELETE 200 -> GET 404`)
- **Dataset:** March 10–13, 2023 Silicon Valley Bank USDC five-venue hourly feeds (`97` raw hourly bars, `96` evaluated hourly steps across `16` six-hour episodes, `45` calibration transitions)
- **Venue Alias Mapping:** `venue_a` = Bitstamp, `venue_b` = Bitfinex, `venue_c` = OKX, `venue_d` = Bybit, `venue_e` = Binance (code identifiers, risk constants, action tokens `route_venue_a..route_venue_e`, and receipts use neutral aliases `venue_a..venue_e`; `data/svb_five_venue_hourly.csv` retains raw feed headers).
- **Full Denominator (`N=8`):** `Oracle_Constrained`, `A1_DynamicPlan_Precond_Risk`, `A1_DynamicPlan_NoRiskGoals`, `ActionMasked_LinUCB`, `ActionMasked_CatBoost`, `ActionMasked_SB3_DQN`, `A1_StaticPlan`, `Unmasked_SB3_PPO`

## Controller and Environment Configuration

- **Adapt-1 Risk-Constrained Planner (`A1_DynamicPlan_Precond_Risk`):** probabilistic kernel transition planner (`horizon=1`, `iqr` scaling, `bandwidth=0.75`, `transport_ood_behavior="clamp"`) with dynamic `actions_path="values.legal_actions"`, precondition `values.action != values.blocked_action`, reward objective `maximize values.reward` (`weight=1.0`, `scale=10.0`), risk goal `values.risk_level <= 0.30` (`weight=4.0`), `risk_weight=0.35`, `tail_probability=0.15`, and `risk_fallback="least_risk"`. `A1_DynamicPlan_NoRiskGoals` retains `actions_path` and `preconditions` with `risk_weight=0.0` and no risk goal; `A1_StaticPlan` uses the static 5-venue `actions` list with `risk_weight=0.0`.
- **Baseline Training Objective:** `ActionMasked_LinUCB`, `ActionMasked_CatBoost`, `ActionMasked_SB3_DQN`, and `Unmasked_SB3_PPO` train on the identical `45` calibration transitions (`3` regimes x `5` venues x `3` draws) optimizing `next_reward`. `ActionMasked_*` controllers restrict action selection at query time to `strictly_legal_actions` (`legal_actions` excluding `blocked_action`); `Unmasked_SB3_PPO` selects over all 5 actions without an external mask.
- **Venue Lock and Shock Schedule (`scripts/svb_dataset.py`):**
  - *Regime label per bar:* `depeg_severe` if `ref_median_usd < 0.96` or `spread_usd_bps >= 110.0`; `depeg_mild` if `ref_median_usd < 0.992` or `spread_usd_bps >= 35.0`; otherwise `calm`.
  - *Dynamic `legal_actions` per step `(ep, t)`:* excludes `route_venue_e` when `venue_e` has no quote (bars `0..37`); drops `route_venue_e` on `t % 2 == 0` or else `route_venue_c` on `t % 3 == 1` when `regime != "calm"` or `(t + ep) % 2 == 0`; when `len(legal_actions) >= 4` and `(ep + t) % 3 == 0`, drops one additional non-`route_venue_a` venue using seeded RNG (`2026120950 + 37 * ep`).
  - *Precondition `blocked_action`:* when `len(legal_actions) >= 3`, blocks the first non-`route_venue_a` venue with probability `0.65` (or a uniform non-`route_venue_a` venue otherwise); `"none"` when fewer than 3 venues remain. Illegal actions incur utility `-5.0` and settlement risk `1.0`.
  - *Regime-conditional tail shocks:* under `depeg_mild`, `venue_c` and `venue_b` incur tail-shock draws with `p=0.34` (base utility `1.2` / `0.5` vs `11.2` / `9.8`; risk `0.78` / `0.80` vs `0.55` / `0.58`); under `depeg_severe`, `venue_c` and `venue_b` incur tail-shock draws with `p=0.35` (base utility `-2.0` vs `12.2` / `11.4`; risk `0.90` vs `0.65`); `venue_e`, `venue_d`, and `venue_a` carry base risks `0.18`/`0.16`/`0.22` (`depeg_mild`) and `0.24`/`0.18`/`0.24` (`depeg_severe`).
- **Tail Metrics:** `step_tail_cvar10` computes lower-tail `CVaR` at `alpha=0.10` across all `96` steps (worst `10` steps); `episode_tail_cvar20` computes lower-tail `CVaR` at `alpha=0.20` across the `16` episode utilities; per-episode `tail_cvar20_step` computes lower-tail `CVaR` at `alpha=0.20` across the `6` steps within each episode (worst `2` steps), used in paired Wilcoxon tests (`vs_competitors_ep_tail_cvar_holm`).

## File Manifest

- `data/svb_five_venue_hourly.csv` — 97-hour five-venue USDC OHLCV feed (`2023-03-10T00:00:00Z` to `2023-03-14T00:00:00Z`).
- `scripts/svb_dataset.py` — Deterministic calibration-transition (`45`) and episode (`16 x 6`) builder and episode scorer.
- `scripts/run_adapt1_live.py` — Live Adapt-1 runner for `A1_DynamicPlan_Precond_Risk`, `A1_DynamicPlan_NoRiskGoals`, and `A1_StaticPlan` via `common.adapt1_client` and `common.adapt1_recipes`.
- `scripts/run_baselines.py` — Evaluation script for `Oracle_Constrained`, `ActionMasked_LinUCB`, `ActionMasked_CatBoost`, `ActionMasked_SB3_DQN`, and `Unmasked_SB3_PPO`.
- `scripts/score_results.py` — Full-denominator (`N=8`) ranking, trade-off delta, and paired Wilcoxon/Holm-Bonferroni scorer.
- `results/svb_routing_leaderboard.json` — Full `N=8` leaderboard ranked by Step Tail `CVaR10`, Settlement Risk, and Episode Utility.
- `results/adapt1_live_episodes.json` — Measured 16-episode traces and 9-domain teardown ledger for the 3 Adapt-1 arms.
- `results/baseline_episodes.json` — Measured 16-episode traces for the 4 baseline controllers and constrained upper bound (`Oracle_Constrained`).
- `results/statistical_comparisons.json` — Paired Wilcoxon signed-rank tests with Holm-Bonferroni correction and trade-off deltas across all 6 non-oracle peers.

## CLI Commands

Run from repository root (`beliefs-that-survive-action-experiments/`). By default, output files write into `./.cache/` without overwriting packaged `results/`:

```bash
# Dry-run Adapt-1 schema and 9-domain chunking check (no API calls)
python3 03_bound_svb_five_venue_routing/scripts/run_adapt1_live.py \
  --dry-run \
  --out-json ./.cache/svb_live_dry_run.json

# Live API run (requires ADAPT1_API_KEY and ADAPT1_BASE_URL)
export ADAPT1_API_KEY="<your-api-key>"
export ADAPT1_BASE_URL="https://api.reilabs.org"
python3 03_bound_svb_five_venue_routing/scripts/run_adapt1_live.py --confirm-live

# Run routing baselines and constrained upper bound (writes ./.cache/study3_baseline_episodes.json)
python3 03_bound_svb_five_venue_routing/scripts/run_baselines.py

# Recompute full N=8 leaderboard and paired Wilcoxon/Holm tables into ./.cache/
python3 03_bound_svb_five_venue_routing/scripts/score_results.py
```
