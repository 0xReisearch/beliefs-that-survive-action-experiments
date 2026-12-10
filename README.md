# Acting and Learning on Corrupted and Misleading Evidence

Companion experiment repository (`beliefs-that-survive-action-experiments`) containing code, compact datasets, and scorecards for the five studies in *Acting and Learning on Corrupted and Misleading Evidence* (`schema_version=5`).

## Directory Layout

```text
beliefs-that-survive-action-experiments/
├── README.md
├── MANIFEST.json
├── pyproject.toml
├── requirements.txt
├── .env.example
├── .gitignore
├── common/                                      # Shared Adapt-1 REST client, lifecycle helpers, harness, env, stats
├── scripts/
│   └── verify_repo.py                           # Stdlib syntax, strict JSON, artifact, and manifest verifier
├── 01_admit_causal_discovery_and_actuation/     # Study 1: Causal discovery and SLA actuation
├── 02_question_probing_and_topology_transfer/   # Study 2: Zero-shot failover and active probing
├── 03_bound_svb_five_venue_routing/             # Study 3: SVB five-venue constrained tail routing
├── 04_promote_shadow_minimax_gate/              # Study 4: Shadow minimax update gating
└── 05_remove_cold_excision_and_lineage/         # Study 5: Cold allowlist excision and lineage governance
```

Each study directory follows a uniform structure: `README.md`, `scripts/`, `data/`, and `results/`.

## Study Index

| Directory | Study | Commit SHA | Schema | Benchmark Denominator (`N`) | Live Domains |
| --- | --- | --- | --- | --- | --- |
| `01_admit_causal_discovery_and_actuation/` | 01 Admit (1A causal discovery, 1B SLA actuation) | `c4f12402447d` | `5` | `23` (1A: 18 executed + 5 published refs), `20` (1B: 16 executed + 4 published refs) | `606` |
| `02_question_probing_and_topology_transfer/` | 02 Question (2A RPC/BGP/CDN transfer, 2B active probing) | `c4f12402447d` | `5` | `15` RPC, `18` BGP+CDN, `18` Probing | `386` |
| `03_bound_svb_five_venue_routing/` | 03 Bound (SVB five-venue tail routing) | `c4f12402447d` | `5` | `8` (7 controllers + constrained upper bound) | `9` |
| `04_promote_shadow_minimax_gate/` | 04 Promote (shadow minimax update gating) | `0bdee5c2c8c1` | `5` | `13` (+ 4 literature refs) | `16` |
| `05_remove_cold_excision_and_lineage/` | 05 Remove (cold allowlist excision and lineage locks) | `c4f12402447d` | `5` | `15` volatility cells + `3` installed AI judge models + `4` governance locks | `48` |

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[all]"
# Or install pinned ranges directly:
pip install -r requirements.txt
```

For live API re-execution, copy `.env.example` to `.env` (automatically loaded by `common.env`) or export credentials:

```bash
cp .env.example .env
export ADAPT1_API_KEY="<your-api-key>"
export ADAPT1_BASE_URL="https://api.reilabs.org"
```

Offline verification, scoring, and comparator runs do not require API credentials.

## Quick-Start Verification

Run the repository integrity check (Python syntax, strict finite JSON, artifacts, and `MANIFEST.json` SHA-256 verification; skips git-ignored `.cache/`):

```bash
python3 -B scripts/verify_repo.py
```

Run the shared client and harness offline checks (zero network calls):

```bash
python3 -B -m common.adapt1_client --self-test
python3 -B -m common.adapt1_harness --dry-run
```

Study-specific CLI commands are documented in each study directory's `README.md`:

- `01_admit_causal_discovery_and_actuation/README.md`
- `02_question_probing_and_topology_transfer/README.md`
- `03_bound_svb_five_venue_routing/README.md`
- `04_promote_shadow_minimax_gate/README.md`
- `05_remove_cold_excision_and_lineage/README.md`
