# fraud-feature-store

[![CI](https://github.com/OmerTDK/fraud-feature-store/actions/workflows/ci.yml/badge.svg)](https://github.com/OmerTDK/fraud-feature-store/actions/workflows/ci.yml)
[![Docs](https://github.com/OmerTDK/fraud-feature-store/actions/workflows/docs.yml/badge.svg)](https://omertdk.github.io/fraud-feature-store/)

Point-in-time-correct fraud feature store with **provable** online/offline parity — and a quantified demonstration of what goes wrong when those properties are missing.

---

## The problem

Feature stores fail in two ways that produce silent disasters:

**Label leakage.** A training set joins features to fraud verdicts without a time gate. The model sees verdicts that did not exist at training time — investigators flagged a transaction days after the fact, but the model gets that label attached to features computed at transaction time. It learns from the future. It scores perfectly in backtesting and underperforms in production. Nothing crashes.

**Train/serve skew.** Features are computed twice: in a warehouse over historical data for training, and in a low-latency path for live scoring. If those two computations diverge — different timestamp axes, different window semantics, different null handling — the model is evaluated on features it never trained on. Again: nothing crashes.

This repo makes both failures **testable, measured, and fixed**. The deliverable is not a fraud model. It is the parity tests and skew demonstration — the machinery that keeps two serving paths provably aligned and proves the tests are non-trivial.

---

## Architecture

```
                ┌────────────────────────────────────────────┐
                │              FEATURE_REGISTRY              │
                │  11 features × (name, window, dtype,       │
                │   aggregation_sql, as_of_semantics,        │
                │   min_value?, max_value?)                  │
                │  Single source of truth for both paths.    │
                │  Injection guard: SELECT/FROM/JOIN/UNION   │
                │  rejected at definition time.              │
                └──────────────┬─────────────────────────────┘
                               │
          ┌────────────────────┴────────────────────┐
          │                                         │
          ▼                                         ▼
┌──────────────────────┐               ┌────────────────────────┐
│     OFFLINE PATH     │               │      ONLINE PATH       │
│     engine.py        │               │      online_store.py   │
│                      │               │                        │
│  compute_features_   │               │  materialize(          │
│  as_of(              │               │    transactions_path,  │
│    transactions,     │               │    store_path,         │
│    requests,         │               │    as_of=now           │
│    AsOfAxis.         │               │  )                     │
│    INGESTED_AT       │               │  → keyed DuckDB table  │
│  )                   │               │    509 accounts        │
│  → one row per       │               │    ~65 ms bulk INSERT  │
│    (account, as_of)  │               │                        │
│  → arbitrary         │               │  lookup(account_id)    │
│    historical        │               │  → primary-key read    │
│    timestamps        │               │    p50 ~4 ms           │
│  ~1 s/30 k (M-series)│               │    p95 ~5 ms           │
└──────────┬───────────┘               └──────────┬─────────────┘
           │                                      │
           └──────────────────┬───────────────────┘
                              │
              ┌───────────────▼───────────────┐
              │         PARITY HARNESS        │
              │         test_parity.py        │
              │                               │
              │  4 fixed (account, as_of)     │
              │  probes: offline == online,   │
              │  value-for-value, exact dtype │
              │                               │
              │  Absolute-value pins for ALL  │
              │  11 features on acct-a/b/c    │
              │  (catches symmetric bugs)     │
              │                               │
              │  2 kill-verified mutant tests │
              │  confirm the harness catches  │
              │  real drift                   │
              └───────────────────────────────┘

              ┌───────────────────────────────┐
              │    PROPERTY-BASED PARITY      │
              │    test_parity_properties.py  │
              │                               │
              │  Hypothesis: 1–15 events ×    │
              │  3-account pool × random      │
              │  lags/amounts/types           │
              │  → offline == online for      │
              │    ALL accounts, ALL features │
              │  40 examples per CI run       │
              └───────────────────────────────┘

              ┌───────────────────────────────┐
              │     SKEW DEMONSTRATION        │
              │     skew_demo.py              │
              │                               │
              │  Label leakage:               │
              │    correct builder: 26,661    │
              │    naive join:      30,032    │
              │    leaked: 3,371 rows,        │
              │    including 3 future fraud   │
              │    verdicts                   │
              │                               │
              │  Online path skew:            │
              │    INGESTED_AT (correct) vs   │
              │    EVENT_TIME (naive)         │
              │    2/509 accounts diverge at  │
              │    sim+10 min                 │
              │    txn_count_24h: 0 vs 1      │
              │                               │
              │  Kill-verified: mutating axis │
              │  drops divergence count 1→0  │
              └───────────────────────────────┘
```

---

## How to run it

```bash
# Install (requires Python 3.12+)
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

# Full CI: lint + tests
make ci
# → ruff clean, 249 passed in ~19 s

# Score one account via both paths and confirm parity
make score
# → side-by-side online/offline for acct-00418, all 11 features, Parity: OK

# Run the skew demonstration
make skew-demo
# → LabelLeakageSummary + OnlineSkewSummary with exact numbers

# Latency benchmark (500 lookup() calls, p50/p95)
uv run python benchmarks/bench_online_store.py
# → p50 ~4 ms, p95 ~5 ms (threshold: 25 ms)

# Generate API docs locally (published automatically on push to main)
make docs
# → docs/api/index.html

# Docker (self-contained CI)
make docker-build && make docker-test
```

---

## Results

All numbers are from the seed-42 run. Runtimes measured on Apple M-series; Linux x86 CI is somewhat slower.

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
| Skew type | `txn_count_24h`: 0 (correct) vs 1 (naive EVENT_TIME) |
| Test suite | **249 passed**, 0 failed, ~19 s |
| Feature registry size | 11 features (5× BIGINT, 3× DECIMAL(18,2), 3× DOUBLE) |
| Kill-verified parity mutant tests | 2 |
| Kill-verified skew mutant test | 1 |
| Property-based parity examples per CI run | 40 (Hypothesis) |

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

## The hardest design decision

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

The practical consequence: a reviewer auditing the system for point-in-time correctness can `grep -r AsOfAxis` and inspect every axis choice in one pass. Every `AsOfAxis.EVENT_TIME` in production code is a named, auditable, intentional decision. Every `AsOfAxis.INGESTED_AT` is a commitment that the caller understood the knowability requirement.

Cost: five extra words at every call site and an enum import. Benefit: the correctness property is auditable by inspection, not by trust.

Full record: [ADR-0005](docs/adr/0005-skew-demonstration-and-hardest-decision.md).

---

## Components

**Transaction event source** (`fraud_feature_store.generator`, `fraud_feature_store.landing`). 30,032 synthetic payment transactions (PaySim-shaped: PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT) generated from a fixed seed. Two timestamps per event: `event_time` (when it happened) and `ingested_at` (when the store received it, 5–1,800 s later). Fraud labels are a separate stream: `label_available_at = event_time + delay`, median 14 days. Written to `data/landing/` as Parquet.

**Feature registry** (`fraud_feature_store.features`). 11 account-level features defined once in `FEATURE_REGISTRY`: rolling transaction counts (1 h, 24 h, 7 d), rolling amounts (1 h, 24 h, 7 d), CASH_OUT share (24 h), seconds-since-last-transaction, balance volatility (24 h), distinct destination count (24 h), and first-transaction indicator. Each definition carries name, window, output dtype, DuckDB aggregation SQL, explicit `as_of_semantics`, and optional declared value range for health monitoring. An injection guard (`validate_aggregation_sql_no_subquery`) rejects any `aggregation_sql` containing SELECT/FROM/JOIN/UNION at definition time.

**Offline path** (`fraud_feature_store.engine`). One generated DuckDB SQL query per request batch. Requests LEFT JOIN events on `origin_account_id` and the visibility predicate. `as_of_axis` is mandatory with no default.

**Training builder** (`fraud_feature_store.training`). Leakage-free training frame: three axes bounded at the cutoff (`event_time`, `ingested_at`, `label_available_at`). `build_leaky_training_set` is the deliberately broken counter-example, differing in exactly one predicate.

**Online store** (`fraud_feature_store.online_store`). Pre-computes current feature values for every account into a keyed DuckDB table. `lookup()` is a primary-key read that does not touch the Parquet. The structural gap between pre-computed snapshot and on-demand join is what makes parity a real, non-trivial property to test.

**Parity harness** (`tests/test_parity.py`). Exact equality for 4 fixed `(account, timestamp)` pairs across both paths, plus absolute-value pins for all 11 features on three fixture accounts. Two kill-verification tests confirm the harness catches drift.

**Property-based parity** (`tests/test_parity_properties.py`). Hypothesis draws random event lists and asserts offline == online for every drawn account and every feature — converting "parity at 4 fixed probes" into "parity as an unfalsified property over 40 drawn input spaces per CI run".

**Observability** (`fraud_feature_store.health`). `build_health_report(store_path)` returns a `FeatureHealthReport`: `materialized_at`, `account_count`, and one `FeatureStatRow` per registry feature with `null_count`, `null_rate`, `min_value`, `max_value`, and `has_range_violation`.

**Skew demonstration** (`fraud_feature_store.skew_demo`). `measure_label_leakage` compares the correct and leaky training builders and returns a typed `LabelLeakageSummary`. `measure_online_skew` compares `INGESTED_AT` vs `EVENT_TIME` axis for all accounts and returns a typed `OnlineSkewSummary` with per-account divergence records.

---

## Design decisions

Each major decision is documented as an ADR with the trade-off, not just the choice.

| ADR | Decision |
|---|---|
| [ADR-0001](docs/adr/0001-hand-rolled-feature-store-over-feast.md) | Hand-rolled over Feast — parity machinery is what this showcases; a framework hides it |
| [ADR-0002](docs/adr/0002-paysim-generator-and-late-label-stream.md) | PaySim-shaped generator with separate late-arriving label stream — without the ingestion gap and label-delay gap, both correctness demonstrations are vacuous |
| [ADR-0003](docs/adr/0003-duckdb-sql-as-of-engine.md) | DuckDB SQL as-of engine with mandatory knowability axis — one generated query per batch, axis with no default, three-axis label bounding |
| [ADR-0004](docs/adr/0004-online-store-materialized-snapshot.md) | Online store as a materialized keyed snapshot — the serving form that makes parity a real, verifiable, non-trivial property |
| [ADR-0005](docs/adr/0005-skew-demonstration-and-hardest-decision.md) | Skew demonstration design and the hardest decision: why `as_of_axis` has no default |
| [ADR-0006](docs/adr/0006-hardening-parity-proof.md) | Hardening the parity proof: property-based parity, injection guard, novelty features, observability, bulk INSERT |

---

## Standards

Engineering conventions in [standards/](standards/) cover Python, SQL, git workflow, and engineering principles. Linting: `ruff`. Tests: `pytest`. Package management: `uv`.
