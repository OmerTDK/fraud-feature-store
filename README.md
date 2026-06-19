# fraud-feature-store

[![CI](https://github.com/OmerTDK/fraud-feature-store/actions/workflows/ci.yml/badge.svg)](https://github.com/OmerTDK/fraud-feature-store/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-omertdk.github.io-blue)](https://omertdk.github.io/fraud-feature-store/)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

Point-in-time-correct fraud feature store with **provable** online/offline parity — and a quantified demonstration of what goes wrong when those properties are missing.

---

## The problem

Feature stores fail in two ways that produce silent disasters in fraud ML.

**Label leakage.** A training set joins features to fraud verdicts without a time gate. The model sees verdicts that did not exist at training time — investigators flagged a transaction days after the fact, but the model gets that label attached to features computed at transaction time. It learns from the future. It scores perfectly in backtesting and underperforms in production. Nothing crashes.

**Train/serve skew.** Features are computed twice: in a warehouse over historical data for training, and in a low-latency path for live scoring. If those two computations diverge — different timestamp axes, different window semantics, different null handling — the model is evaluated on features it never trained on. Again: nothing crashes.

This repo makes both failures **testable, measured, and fixed**. The deliverable is not a fraud model. It is the parity tests and skew demonstration — the machinery that keeps two serving paths provably aligned and proves the tests are non-trivial.

---

## Architecture

```mermaid
flowchart TD
    GEN["Transaction generator\n30,032 events · seed 42\nevent_time + ingested_at\nlabel_available_at (14 d lag)"]

    REG["Feature registry\n11 features · single source of truth\ninjection guard at definition time"]

    OFF["Offline path\nengine.py\nas-of join · mandatory AsOfAxis\n~1 s / 30 k events"]

    ON["Online store\nonline_store.py\nmaterialized DuckDB snapshot\n509 accounts · ~65 ms bulk INSERT\nlookup p50 ~4 ms"]

    TRAIN["Training builder\ntraining.py\nleakage-free: 26,661 rows\nnaive join leaks 3,371 rows\n(incl. 3 future fraud verdicts)"]

    PAR["Parity harness\ntest_parity.py\n4 fixed probes · exact equality\nabsolute-value pins all 11 features\n2 kill-verified mutant tests"]

    PROP["Property-based parity\ntest_parity_properties.py\nHypothesis · 40 examples/CI run\nall accounts · all features"]

    SKEW["Skew demonstration\nskew_demo.py\nLabelLeakageSummary\nOnlineSkewSummary\n1 kill-verified mutant test"]

    GEN --> REG
    REG --> OFF
    REG --> ON
    OFF --> TRAIN
    OFF --> PAR
    ON --> PAR
    PAR --> PROP
    OFF --> SKEW
    ON --> SKEW
```

---

## Key features

- **As-of join engine** — one generated DuckDB query per request batch, joining events to requests on a mandatory `AsOfAxis` (no silent default). Every axis choice is auditable by `grep`.
- **Leakage guard** — three timestamp axes (`event_time`, `ingested_at`, `label_available_at`) all bounded at the training cutoff. A deliberately broken `build_leaky_training_set` is shipped alongside the correct builder as the falsifiable counter-example.
- **Online store** — pre-computed keyed DuckDB snapshot for all 509 accounts; `lookup()` is a primary-key read, not a re-join. Making the serving form structurally different from the offline path is what makes parity a real, non-trivial property to test.
- **Parity harness** — exact equality over 4 fixed `(account, as_of)` probes, absolute-value pins for all 11 features on three fixture accounts, plus property-based tests via Hypothesis. Two kill-verified mutant tests confirm the suite catches real drift.
- **Injection guard** — `validate_aggregation_sql_no_subquery` rejects any `aggregation_sql` containing `SELECT`/`FROM`/`JOIN`/`UNION` at feature-definition time; no subquery injections through the registry.
- **Observability layer** — `build_health_report` returns `null_count`, `null_rate`, `min/max_value`, and `has_range_violation` per feature for each materialized store.

---

## Results

All numbers from the seed-42 run. Runtimes measured on Apple M-series; Linux x86 CI is somewhat slower.

| Metric | Value |
|---|---|
| Transactions generated (seed 42) | 30,032 |
| Fraud transactions | 32 (0.107%) |
| Leakage-free training rows (2026-02-15 cutoff) | 26,661 |
| Leaked rows in naive label join | 3,371 |
| Of which: future fraud verdicts | 3 |
| Accounts in online store | 509 |
| Online store materialization (509 accounts, 30 k events) | ~65 ms (bulk Arrow INSERT) |
| Online lookup p50 (single account, keyed read) | ~4 ms |
| Online lookup p95 (500 calls, seed-42 store) | ~5 ms |
| Online path skew at sim+10 min | 2 / 509 accounts (0.4%) |
| Skew type | `txn_count_24h`: 0 (correct) vs 1 (naive `EVENT_TIME`) |
| Test suite | **249 passed**, 0 failed, ~19 s |
| Feature registry size | 11 features (5× BIGINT, 3× DECIMAL(18,2), 3× DOUBLE) |
| Kill-verified parity mutant tests | 2 |
| Kill-verified skew mutant test | 1 |
| Property-based parity examples per CI run | 40 (Hypothesis) |

---

## Tech stack

| Layer | Technology |
|---|---|
| Language | Python 3.12+ |
| Offline engine | DuckDB (SQL as-of joins) |
| Online store | DuckDB (keyed snapshot) |
| Data format | Apache Arrow / Parquet (via PyArrow) |
| Schema validation | Pydantic v2 |
| Testing | pytest, Hypothesis |
| Linting | Ruff |
| Package management | uv |
| CI | GitHub Actions |
| Docs | pdoc → GitHub Pages |
| Containerization | Docker |

---

## Quickstart

```bash
# Requires Python 3.12+ and uv (https://docs.astral.sh/uv/)
git clone https://github.com/OmerTDK/fraud-feature-store
cd fraud-feature-store
uv sync

# Generate synthetic data (reproducible from seed 42)
make generate
# → data/landing/transactions.parquet  (30,032 rows)
# → data/landing/labels.parquet        (30,032 rows, 32 fraud)

# Build the leakage-free training frame
make build-training-set
# → data/training/training_set.parquet (26,661 rows)
# Prints: naive label join would add 3,371 rows (3 future fraud verdicts)

# Full CI: lint + tests (249 passed, ~19 s)
make ci

# Score one account via both paths and confirm parity
make score
# → side-by-side online/offline for acct-00418, all 11 features, Parity: OK

# Run the skew demonstration
make skew-demo
# → LabelLeakageSummary + OnlineSkewSummary with exact numbers

# Latency benchmark (500 lookup() calls, p50/p95)
uv run python benchmarks/bench_online_store.py
# → p50 ~4 ms, p95 ~5 ms (threshold: 25 ms)

# Docker (self-contained CI)
make docker-build && make docker-test
```

Full API reference: [omertdk.github.io/fraud-feature-store](https://omertdk.github.io/fraud-feature-store/)

---

## Fraud score demo: both paths, side by side

```
Account: acct-00418
As-of:   2026-01-30T20:00:00+00:00

Feature                                           Online              Offline  Match
-------------------------------------------------------------------------------------
txn_count_1h                                           0                    0     OK
txn_count_24h                                          4                    4     OK
txn_count_7d                                          23                   23     OK
total_amount_1h                                     0.00                 0.00     OK
total_amount_24h                                 1669.51              1669.51     OK
total_amount_7d                                 28595.87             28595.87     OK
cash_out_share_24h                    0.5770675228060927   0.5770675228060927     OK
seconds_since_last_transaction               14760.09794          14760.09794     OK
balance_volatility_24h                 297.5387597019925    297.5387597019925     OK
distinct_destinations_24h                              4                    4     OK
is_first_transaction                                   0                    0     OK

Heuristic fraud score (online features): 0.5328
Parity: OK — online and offline feature vectors are identical.
```

---

## Design decisions

Each major decision is documented as an ADR with the trade-off, not just the choice.

| ADR | Decision |
|---|---|
| [ADR-0001](docs/adr/0001-hand-rolled-feature-store-over-feast.md) | Hand-rolled over Feast — parity machinery is what this showcases; a framework hides it |
| [ADR-0002](docs/adr/0002-paysim-generator-and-late-label-stream.md) | PaySim-shaped generator with separate late-arriving label stream |
| [ADR-0003](docs/adr/0003-duckdb-sql-as-of-engine.md) | DuckDB SQL as-of engine with mandatory knowability axis |
| [ADR-0004](docs/adr/0004-online-store-materialized-snapshot.md) | Online store as a materialized keyed snapshot |
| [ADR-0005](docs/adr/0005-skew-demonstration-and-hardest-decision.md) | Skew demonstration and the hardest design decision |
| [ADR-0006](docs/adr/0006-hardening-parity-proof.md) | Hardening the parity proof: property-based parity, injection guard, observability |

### The hardest decision

The `as_of_axis` parameter in `compute_features_as_of` has **no default**.

```python
def compute_features_as_of(
    transactions_path: Path,
    requests: Sequence[FeatureRequest],
    as_of_axis: AsOfAxis,           # mandatory — no default
    features: Sequence[FeatureDefinition] = FEATURE_REGISTRY,
) -> pa.Table:
```

A "safe default" of `AsOfAxis.INGESTED_AT` would make the API easier to call. Nearly every caller wants `INGESTED_AT`. But the exception — when `EVENT_TIME` is correct — is exactly where the wrong default causes silent leakage. A default makes the axis decision once, in the function signature, for all callers. A mandatory argument makes it at every call site, by the caller who has the context.

The practical consequence: a reviewer auditing the system for point-in-time correctness can `grep -r AsOfAxis` and inspect every axis choice in one pass. Every `AsOfAxis.EVENT_TIME` is a named, auditable, intentional decision. Cost: five extra words at every call site. Benefit: the correctness property is auditable by inspection, not by trust.

Full record: [ADR-0005](docs/adr/0005-skew-demonstration-and-hardest-decision.md)

---

## License

[Apache 2.0](LICENSE)
