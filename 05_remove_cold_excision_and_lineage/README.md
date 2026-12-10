# 05 Remove: Cold Allowlist Excision and Lineage Governance (Study 5)

## Technical Specification

| Field | Value |
|---|---|
| Study ID | `05_remove_cold_excision_and_lineage` (Study 5) |
| Recorded Build | `c4f12402447d` (`c4f12402447dbd2404aec76fce44bbc275352a8e`) |
| Schema Version | `5` |
| Source Fingerprint | `sha256:72301e26f3ad24ed90f06bfe36316a2f8cb2e232af56cdd6854069a412b6d83b` |
| Isolated Live Domains | `48` verified `DELETE 200 -> GET 404` (`34` finance across `17` paired cells + `14` AI judge across `7` paired cells; `0` leaked) |
| Volatility Cells | `15` volatility cells (`17` paired cells attempted including `2` validation-rejected rolling bars): exact `0.000000` cold parity on `15/15`; `13` valid warm-start comparisons (mean ghost `31.1 bps` / `31.0913 bps`), including `7` chronological BTC windows (`Bar 100, 140, 180, 220, 300, 340, 420`, peak Bar 340 warm drift `161.3 bps` / `161.2855 bps`, MAE `57.97` vs `35.23 bps`); largest cell (`T=200`) allowlist payload is `15.7x` smaller (`16.7 KB` vs `262.8 KB`; exact `16.74` vs `262.83 KB`); mean cold retrain speedup is `2.1x` (`1.77 s` vs `3.72 s`, more than twice as fast) |
| AI Judge Cells | `7` judge cells attempted, `3` passed the server validation gate (`3` installed AI judge models on RewardBench 2 and Weaver MATH-500): exact `0.000000` cold parity on `3/3`, warm ghost `0.24`–`0.37` (`0.2394`–`0.3719`), `19.5x`–`19.9x` payload reduction |
| Validation Gate | Candidates that fail internal holdout checks are rejected by the server validation gate before promotion |
| Governance Locks | `4` live probes (stale CAS SHA-256 `HTTP 409`, bare promote `HTTP 409`, failing inline canary `HTTP 409`, passing empirical inline canary promote `HTTP 200`) |
| Training Profile | `loss_function="squared"`, `selection_objective="prediction"`, `comparison_weight=0.0`, `validation_mode="episode_hash"`, `refit_full_after_selection=true`, `install=false` |

## File Manifest

### `data/`
- `data/btc_hourly_spot.csv`: Six-feed hourly BTC spot OHLCV panel plus independent reference series (546 bars).
- `data/eth_hourly_spot.csv`: Timestamp-aligned hourly ETH spot OHLCV panel (546 bars).
- `data/rewardbench2_panel.npz`: Calibrated RewardBench 2 continuous reward-model margin matrix and metadata.
- `data/weaver_math500_panel.npz`: Weaver MATH-500 35-judge score matrix and problem split metadata.

### `scripts/`
- `scripts/finance_data.py`: Deterministic volatility dataset and `/value/*` payload builder.
- `scripts/run_finance_excision.py`: Paired oracle-clean vs. poisoned in-domain allowlist excision runner for multiscale (`T=40, 100, 200`, `linear` and `mlp_v2`) and rolling chronological windows (`Bar 60..420`).
- `scripts/judge_data.py`: Deterministic RewardBench 2 and Weaver MATH-500 loader and `/value/*` allowlist payload builder.
- `scripts/run_judge_excision.py`: Paired oracle-clean vs. poisoned in-domain allowlist excision runner for RewardBench 2 and Weaver MATH-500 AI judge evaluators.
- `scripts/run_governance_locks.py`: Live probe runner for stale CAS SHA-256 (`HTTP 409`), bare promote on `refit_full_after_selection=true` (`HTTP 409`), failing inline canary (`HTTP 409`), and empirical inline canary promotion (`HTTP 200`).

### `results/`
- `results/study5_scorecard.json`: Unified Study 5 scorecard across all 15 volatility cells, 10-bar chronological timeline, 3 installed AI judge models, and 4 governance locks.
- `results/finance_volatility_excision_receipt.json`: Full cell-level receipt for all 17 paired finance volatility cells (34 isolated domains).
- `results/ai_judge_excision_receipt.json`: Full cell-level receipt for all 7 paired AI judge cells (14 isolated domains; 3 installed cells).
- `results/governance_locks_receipt.json`: Detailed HTTP status, latency, and post-promotion parity receipt for the 4 governance lock probes.

## CLI Run Commands

Set credentials in the environment before running `--live` commands:

```bash
export ADAPT1_API_KEY="<api-key>"
export ADAPT1_BASE_URL="https://api.reilabs.org"
```

### Offline Schema and Payload Dry-Runs

```bash
python3 05_remove_cold_excision_and_lineage/scripts/run_finance_excision.py --suite all --dry-run
python3 05_remove_cold_excision_and_lineage/scripts/run_judge_excision.py --grid installed --dry-run
python3 05_remove_cold_excision_and_lineage/scripts/run_governance_locks.py --model-type linear --dry-run
```

### Live API Execution

```bash
python3 05_remove_cold_excision_and_lineage/scripts/run_finance_excision.py --suite all --live --output ./finance_live_out.json
python3 05_remove_cold_excision_and_lineage/scripts/run_judge_excision.py --grid installed --live --output ./judge_live_out.json
python3 05_remove_cold_excision_and_lineage/scripts/run_governance_locks.py --model-type linear --live --output ./governance_live_out.json
```
