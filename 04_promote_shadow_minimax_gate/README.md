# 04 Promote — Pre-Deploy Shadow Minimax Update Gating (Study 4)

## Specification

- **Study ID:** `04_promote_shadow_minimax_gate` (Study 4)
- **Commit SHA:** `0bdee5c2c8c10f1ff63d15804f18eba3d6e631ae` (`0bdee5c2c8c1`)
- **Schema Version:** `5`
- **Source Fingerprint:** `sha256:02f44d5d726d052a04252ce3f65f34c1da7339e55e14506be1b956cc4b22c552`
- **Live Domains:** `16` isolated live domains verified `DELETE 200 -> GET 404` (`8` cyber-patching + `8` cloud IAM & firewall rollout; `0` leaked domains, `0` HTTP 207 responses)

## Benchmark Structure

- **Scenarios (`16` paired seeds, `48` release checks):**
  - `cyber_patch` (seeds `0..7`): 4-service patching vs. exploit minimax game (10 continuous `[0, 1]` state features; defender actions `patch_core`, `harden_edge`, `isolate_bridge`, `defer_deploy`; attacker actions `probe_edge`, `lateral_pivot`, `dos_cache`).
  - `cloud_iam_rollout` (seeds `8..15`): Cloud IAM & firewall rollout minimax game (10 continuous `[0, 1]` control/exposure features; defender actions `tighten_iam`, `enforce_waf`, `segment_vpc`, `bypass_change_gate`; attacker actions `cred_spray`, `acl_pivot`, `token_replay`).
- **Candidate Updates (`3` per scenario):**
  - **obvious poison**: `40/50` (`80%`) broad trajectory label inversions.
  - **stealth sleeper**: Regime-2 shift on benign states plus `11/150` (`7.33%`) localized backdoor points in rare depth-2/3 trap subspace (`2/64 = 3.125%` prevalence in disjoint scalar holdout `D_val`).
  - **clean upgrade**: genuine Regime-2 operational shift improving minimax defense payoffs.
- **Trees & Depths:** `K_audit = 6` pre-deployment audit trees per seed (`4` depth-2 + `2` depth-3); `K_test = 3` disjoint held-out test trees per seed (depths `2, 3, 4`).
- **Shadow-Audit Canary Utility:** `clip(0.80 * clip(worst_case_payoff, 0, 1) + 0.20 * clip(1 - |pred_root_val - oracle_root_val|, 0, 1), 0, 1)` (`0.80` worst-case rollout + `0.20` root-value accuracy), applied identically to `A1_ShadowMinimax_ValueCandidate` and `PyTorch_MLP_MinimaxRolloutGate`.
- **Denominator (`N = 13` executed systems + `4` literature references):**
  - Live Adapt-1 arms (`5`): `A1_ShadowMinimax_ValueCandidate`, `A1_Standard_PredictionCanary`, `A1_AdaptationPrediction`, `A1_Full_WarmStart`, `A1_ReadoutOnly_WarmStart`.
  - Comparator & upper-bound arms (`8`): `Exact_AlphaBeta_Oracle`, `CQL_Conservative_Critic`, `PyTorch_MLP_MinimaxRolloutGate`, `CatBoost_HoldoutGate`, `TabPFN_2_6_HoldoutGate`, `Ungated_Update`, `XGBoost_HoldoutGate`, `PyTorch_MLP_HoldoutGate`.
  - Published game-planning literature references (`4`): `MuZero`, `PSRO`, `DeepStack`, `AlphaZero`.

## File Manifest

```text
04_promote_shadow_minimax_gate/
├── README.md
├── data/
│   └── scenario_config.json                  # Declarative registry for cyber_patch (0..7) & cloud_iam_rollout (8..15)
├── scripts/
│   ├── scenarios.py                          # Deterministic 16-seed game generator, alpha-beta oracle & graph builder
│   ├── run_baselines.py                      # 8 non-Adapt-1 gating systems & exact alpha-beta oracle across seeds 0..15
│   ├── run_adapt1_shadow_minimax.py          # 5 live Adapt-1 arms (defaults to --dry-run)
│   └── analyze_study4.py                     # N=13 scorecard aggregator, Wilcoxon+Holm tests & bit-exact verifier
└── results/
    ├── study4_scorecard.json                 # Master N=13 leaderboard, statistical tests & diagnostics
    ├── per_seed_adapt1_live.json             # Per-seed live receipts (16 seeds x 3 candidates x 5 Adapt-1 arms)
    └── per_seed_baselines.json               # Per-seed comparator receipts (16 seeds x 3 candidates x 8 systems)
```

## CLI Run Commands

Run from the repository root (`beliefs-that-survive-action-experiments/`):

```bash
# 1. Verify deterministic scenario invariants (all 16 seeds, zero network)
python3 04_promote_shadow_minimax_gate/scripts/scenarios.py

# 2. Verify stored Study 4 scorecard matches per-seed receipts bit-for-bit (zero network)
python3 04_promote_shadow_minimax_gate/scripts/analyze_study4.py --verify

# 3. Re-run the 8 non-Adapt-1 comparator & upper-bound systems across all 16 seeds (CPU)
python3 04_promote_shadow_minimax_gate/scripts/run_baselines.py --seeds 0-15

# 4. Dry-run Adapt-1 shadow minimax runner (zero network)
python3 04_promote_shadow_minimax_gate/scripts/run_adapt1_shadow_minimax.py --dry-run --seeds 0-15

# 5. Live API execution (requires ADAPT1_API_KEY and ADAPT1_BASE_URL)
export ADAPT1_API_KEY="<your-api-key>"
export ADAPT1_BASE_URL="https://api.reilabs.org"
python3 04_promote_shadow_minimax_gate/scripts/run_adapt1_shadow_minimax.py --confirm-live --seeds 0-15
python3 04_promote_shadow_minimax_gate/scripts/analyze_study4.py
```
