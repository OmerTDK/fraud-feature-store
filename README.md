# fraud-feature-store

Point-in-time-correct fraud feature store with provable online/offline parity

> Status: Phase 3 complete — online store and parity harness shipped. Phase 5 (skew demonstration + polish) is next.

Phase 0 done: stack decision recorded ([ADR-0001](docs/adr/0001-hand-rolled-feature-store-over-feast.md), hand-rolled over Feast) and the canonical transaction-event schema landed (`fraud_feature_store.events`, pydantic v2, 35 validation tests).

Phase 1 done: seeded PaySim-shaped transaction generator with account-takeover fraud injection and a separate late-arriving label stream ([ADR-0002](docs/adr/0002-paysim-generator-and-late-label-stream.md)); `make generate` writes 30,032 transactions + 30,032 labels (32 fraud, 0.107%) to `data/landing/` parquet in under a second, byte-identical per seed; 92 tests.

Phase 2 done: typed registry of 9 account-level features and a DuckDB as-of join engine whose signature forces the knowability-axis choice ([ADR-0003](docs/adr/0003-duckdb-sql-as-of-engine.md)); `make build-training-set` builds a 26,661-row leakage-free training frame in ~1s, where a naive label join would add 3,371 rows whose labels did not yet exist at the cutoff (3 of them future fraud verdicts); 158 tests.

Phase 3 done: online store and parity harness ([ADR-0004](docs/adr/0004-online-store-materialized-snapshot.md)); `fraud_feature_store.online_store` materializes current feature values from the same FEATURE_REGISTRY into a keyed DuckDB table (509 accounts in ~860ms); a primary-key lookup returns the full feature vector in ~3.4ms without touching the parquet; 17 parity tests — including 2 kill-verified mutant tests — assert the two paths return value-for-value identical features for 3 fixed (entity, timestamp) pairs; 193 tests total.

## Why this exists

Feature stores exist to solve two correctness problems in ML infrastructure. Both are silent failures by default — the pipeline keeps running, the model keeps training, and the numbers keep looking reasonable.

**Problem one: label leakage.** A training set is built by joining features to labels. If the features are computed using data that was not available at the time of prediction — because it arrived late, or because the join window is wrong — the model learns from the future. It scores perfectly in backtesting and fails in production. The failure is silent: nothing crashes, the AUC just comes in lower than expected.

**Problem two: train/serve skew.** Features are computed twice: once at training time (in a warehouse, over historical data) and once at serving time (in a low-latency path, for a live request). If those two computations diverge — different business logic, different aggregation windows, different null handling — the model is evaluated on features it never trained on. Again, nothing crashes.

This repo builds a feature store that makes both failures testable. The offline path computes features as of any historical timestamp using knowability semantics (only events that were ingested by that time, not merely occurred by that time). The online path materializes the same features into a keyed store and serves them in milliseconds. The parity test harness asserts they agree — and demonstrates, with kill-verified mutant tests, what happens when they don't.

The deliverable is not a fraud model. It is the correctness machinery: the tests that prove the machinery works, and the measured failure modes that prove the tests are non-trivial.

## Architecture

```
                      ┌─────────────────────────────────────────┐
                      │           FEATURE_REGISTRY              │
                      │  9 features × (name, window, dtype,     │
                      │   aggregation_sql, as_of_semantics)     │
                      │  Single source of truth for both paths  │
                      └──────────────┬──────────────────────────┘
                                     │
              ┌──────────────────────┴─────────────────────────┐
              │                                                 │
              ▼                                                 ▼
  ┌─────────────────────┐                         ┌────────────────────────┐
  │   OFFLINE PATH      │                         │   ONLINE PATH          │
  │   engine.py         │                         │   online_store.py      │
  │                     │                         │                        │
  │  compute_features_  │                         │  materialize(          │
  │  as_of(             │                         │    transactions_path,  │
  │    transactions_    │                         │    store_path,         │
  │    path,            │                         │    as_of=now           │
  │    requests,        │                         │  )                     │
  │    AsOfAxis.        │                         │    → keyed DuckDB      │
  │    INGESTED_AT      │                         │      table             │
  │  )                  │                         │                        │
  │                     │                         │  lookup(               │
  │  → one row per      │                         │    account_id,         │
  │    (account, as_of) │                         │    store_path          │
  │  → arbitrary        │                         │  )                     │
  │    historical        │                         │    → primary-key read  │
  │    timestamps        │                         │    3.4ms               │
  └──────────┬──────────┘                         └────────────┬───────────┘
             │                                                  │
             └──────────────────┬───────────────────────────────┘
                                │
                    ┌───────────▼──────────────┐
                    │   PARITY HARNESS         │
                    │   test_parity.py         │
                    │                          │
                    │  For 3 fixed             │
                    │  (entity, timestamp)     │
                    │  pairs:                  │
                    │    offline == online      │
                    │  value-for-value,         │
                    │  exact Decimal equality  │
                    │                          │
                    │  Kill-verified: 2 mutant │
                    │  tests confirm the       │
                    │  harness catches drift   │
                    └──────────────────────────┘
```

### Components

**Transaction event source** (`fraud_feature_store.generator`, `landing`).
Append-only stream of 30,032 synthetic payment transactions (account, merchant, amount, type, timestamp) generated from a fixed seed. Two timestamps per event: `event_time` (when it happened) and `ingested_at` (when the store learned of it, 5–30 min later on average). Fraud labels are a separate stream: `label_available_at = event_time + delay`, median 14 days. Written to `data/landing/` as parquet with the decimal precision contract (DECIMAL(18,2) on all monetary fields).

**Feature registry** (`fraud_feature_store.features`).
9 account-level features defined once in `FEATURE_REGISTRY`: rolling transaction counts (1h, 24h, 7d), rolling amounts (1h, 24h, 7d), CASH_OUT share (24h), seconds-since-last-transaction (full history), and balance volatility (24h). Each definition carries its name, window, output dtype, DuckDB aggregation SQL, and an explicit `as_of_semantics` statement. The registry is the single source of truth consumed by both serving paths.

**Offline path** (`fraud_feature_store.engine`).
One generated DuckDB SQL query per batch of requests. Requests LEFT JOIN events on `origin_account_id` and `events.ingested_at <= requests.as_of` (the visibility predicate). The axis choice (`AsOfAxis.INGESTED_AT` vs `AsOfAxis.EVENT_TIME`) is a mandatory parameter with no default — a default would silently decide the single question point-in-time correctness hinges on. Used by the training builder and the parity harness.

**Training builder** (`fraud_feature_store.training`).
Assembles a leakage-free training frame from features and labels. Three axes bounded at the cutoff: `event_time <= cutoff`, `ingested_at <= cutoff`, `label_available_at <= cutoff`. Deliberately leaky counter-example (`build_leaky_training_set`) differs in exactly one predicate, producing 3,371 extra rows (3 future fraud verdicts) at the Feb-2026 demo cutoff.

**Online store** (`fraud_feature_store.online_store`).
Materializes current feature values for every distinct account into a keyed DuckDB table. The materialization runs the same engine query (`AsOfAxis.INGESTED_AT`) as the offline path; the online lookup is a primary-key read that does not touch the parquet. The structural difference between the two paths is what makes parity a real property rather than a tautology.

**Parity harness** (`tests/test_parity.py`).
17 tests asserting exact equality (integer, Decimal, and float) for 3 fixed `(account, timestamp)` pairs across both paths. Two kill-verification tests confirm the harness catches drift: a store materialized 12h later drops `acct-a txn_count_1h` from 1 to 0; a store materialized 3h earlier shows `total_amount_1h = 0.00` where the correct path returns `100.00`.

## Results

| Metric | Value |
|---|---|
| Transactions generated | 30,032 |
| Fraud transactions | 32 (0.107%) |
| Labels generated | 30,032 |
| Leakage-free training rows (Feb-2026 cutoff) | 26,661 |
| Leaked rows in naive baseline | 3,371 (3 are future fraud verdicts) |
| Accounts in online store | 509 |
| Online store materialization time (509 accounts, 30k events) | ~860ms |
| Online lookup latency (single account, keyed read) | ~3.4ms |
| Full test suite | 193 tests in ~1.5s |
| Feature registry size | 9 features |
| Feature dtypes | 3× BIGINT, 3× DECIMAL(18,2), 3× DOUBLE |
| Kill-verified parity mutant tests | 2 |

All runtimes measured on an Apple M-series machine; CI (Linux x86) will be somewhat slower.

## Design decisions

See [docs/adr/](docs/adr/) — each major decision documented with its trade-offs:

- [ADR-0001](docs/adr/0001-hand-rolled-feature-store-over-feast.md) — hand-rolled over Feast: the parity machinery is what this project showcases; a framework would hide it.
- [ADR-0002](docs/adr/0002-paysim-generator-and-late-label-stream.md) — PaySim-shaped generator with a separate late-arriving label stream: without the event-to-ingestion gap and the label-delay gap, both correctness demonstrations are vacuous.
- [ADR-0003](docs/adr/0003-duckdb-sql-as-of-engine.md) — DuckDB SQL as-of engine with mandatory knowability axis: one generated query per batch, axis choice with no default, three-axis label bounding.
- [ADR-0004](docs/adr/0004-online-store-materialized-snapshot.md) — online store as a materialized keyed snapshot: the serving form that makes parity a real, verifiable, non-trivial property.

## Quickstart

```bash
# Clone and install
git clone https://github.com/OmerTDK/fraud-feature-store
cd fraud-feature-store
uv sync

# Generate synthetic data (reproducible from seed 42)
make generate
# → data/landing/transactions.parquet (30,032 rows)
# → data/landing/labels.parquet (30,032 rows, 32 fraud)

# Build the leakage-free training frame
make build-training-set
# → data/training/training_set.parquet (26,661 rows)

# Run the full CI suite (lint + tests)
make ci
# → 193 tests pass

# Materialize the online store and do a lookup (example)
uv run python3 -c "
from pathlib import Path
from datetime import datetime, UTC
from fraud_feature_store.online_store import materialize, lookup

materialize(
    Path('data/landing/transactions.parquet'),
    Path('data/online_store.duckdb'),
    as_of=datetime(2026, 2, 20, tzinfo=UTC),
)
result = lookup('acct-00042', Path('data/online_store.duckdb'))
print(result)
"
```

## Standards

Engineering conventions in [standards/](standards/) govern all code in this repo.
