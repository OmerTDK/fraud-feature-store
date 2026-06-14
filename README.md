# fraud-feature-store

Point-in-time-correct fraud feature store with provable online/offline parity — and a quantified demonstration of what goes wrong when those properties are missing.

> Status: Phase 5 + hardening complete — property-based parity, injection guard, 11-feature registry, observability module, bulk INSERT materialization.

## What this is

A feature store over a synthetic payment-transaction stream that makes two correctness failures **testable and measured**:

1. **Label leakage**: a naive training-set builder attaches fraud verdicts that did not yet exist at training time. The correct builder gates on `label_available_at`. The divergence at the 2026-02-15 cutoff: **3,371 extra rows, 3 of which are future fraud verdicts**.
2. **Train/serve skew**: the correct online path windows on `ingested_at` (what the store had received). A naive online path windows on `event_time` (what had occurred, regardless of receipt). At 10 minutes into the simulation, **2 of 509 accounts diverge** — `txn_count_24h` is 0 on the correct path and 1 on the naive path for both accounts.

The headline artifact is not a fraud model. It is the **parity tests and skew demonstration** — the machinery that keeps the two paths provably aligned and proves the tests are non-trivial.

## Architecture

```
                    ┌─────────────────────────────────────────┐
                    │           FEATURE_REGISTRY              │
                    │  11 features × (name, window, dtype,    │
                    │   aggregation_sql, as_of_semantics,     │
                    │   min_value?, max_value?)               │
                    │  Single source of truth for both paths  │
                    │  Injection guard: SELECT/FROM/JOIN/     │
                    │  UNION rejected at definition time      │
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
│    INGESTED_AT      │                         │      table (509 accts) │
│  )                  │                         │      ~65ms             │
│                     │                         │                        │
│  → one row per      │                         │  lookup(               │
│    (account, as_of) │                         │    account_id,         │
│  → arbitrary        │                         │    store_path          │
│    historical        │                         │  )                     │
│    timestamps        │                         │    → primary-key read  │
│    ~1s               │                         │    p50 ~3.1ms          │
└──────────┬──────────┘                         └────────────┬───────────┘
           │                                                  │
           └──────────────────┬───────────────────────────────┘
                              │
                  ┌───────────▼──────────────┐
                  ┌───────────────────────────┐
                  │   PARITY HARNESS          │
                  │   test_parity.py          │
                  │                           │
                  │  4 fixed probes:          │
                  │    offline == online       │
                  │    value-for-value,        │
                  │    exact equality         │
                  │  + absolute-value pins    │
                  │    for ALL 11 features    │
                  │    on acct-a, -b, -c      │
                  │                           │
                  │  Kill-verified: 2 mutant  │
                  │  tests confirm harness    │
                  │  catches drift            │
                  └───────────────────────────┘

                  ┌───────────────────────────┐
                  │   PROPERTY-BASED PARITY   │
                  │   test_parity_properties  │
                  │                           │
                  │  hypothesis draws:        │
                  │    1–15 events ×          │
                  │    3-account pool ×       │
                  │    random lags/amounts    │
                  │  For each draw:           │
                  │    offline == online for  │
                  │    ALL accounts           │
                  │    ALL 11 features        │
                  │  40 examples / CI run     │
                  └───────────────────────────┘

                  ┌───────────────────────────┐
                  │   SKEW DEMONSTRATION      │
                  │   skew_demo.py            │
                  │                           │
                  │  measure_label_leakage:   │
                  │    correct vs naive       │
                  │    training builder       │
                  │    26,661 vs 30,032 rows  │
                  │    3,371 leaked (3 fraud) │
                  │                           │
                  │  measure_online_skew:     │
                  │    INGESTED_AT vs         │
                  │    EVENT_TIME axis        │
                  │    2/509 accounts diverge │
                  │    at sim+10min           │
                  │                           │
                  │  Kill-verified: mutating  │
                  │  INGESTED_AT→EVENT_TIME   │
                  │  drops skewed count 1→0  │
                  └───────────────────────────┘
```

## Why this exists

Feature stores exist to solve two correctness problems in ML infrastructure. Both are silent failures by default — the pipeline keeps running, the model keeps training, and the numbers keep looking reasonable.

**Problem one: label leakage.** A training set is built by joining features to labels. If the labels are joined without a time gate, the model sees fraud verdicts that were not known at training time — verdicts that emerged from the investigation that happens *after* a transaction is flagged. The model learns from the future. It scores perfectly in backtesting and underperforms in production. Nothing crashes.

**Problem two: train/serve skew.** Features are computed twice: once at training time (in a warehouse, over historical data) and once at serving time (in a low-latency path, for a live request). If those two computations diverge — different timestamp axes, different aggregation windows, different null handling — the model is evaluated on features it never trained on. Again, nothing crashes.

This repo builds a feature store that makes both failures testable. The offline path computes features as of any historical timestamp using knowability semantics (only events that were ingested by that time). The online path materializes the same features into a keyed store and serves them in milliseconds. The parity test harness asserts they agree. The skew demonstration shows what happens when they don't — with exact numbers.

## Results

| Metric | Value |
|---|---|
| Transactions generated (seed 42) | 30,032 |
| Fraud transactions | 32 (0.107%) |
| Labels generated | 30,032 |
| Leakage-free training rows (2026-02-15 cutoff) | 26,661 |
| Leaked rows in naive label join | 3,371 |
| Of which: future fraud verdicts | 3 |
| Accounts in online store | 509 |
| Online store materialization time (509 accounts, 30k events) | ~65ms (bulk Arrow INSERT; was ~750ms) |
| Online lookup latency p50 (single account, keyed read) | ~3.1ms |
| Online lookup latency p95 (500 random calls, seed-42 store) | ~3.8ms |
| Accounts with online-path skew at sim+10min | 2 / 509 (0.4%) |
| Skew type | txn_count_24h: 0 (correct) vs 1 (naive EVENT_TIME) |
| Full test suite | 243 pass, 6 skip (249 collected; run `make generate` for seed-42 regression pins) in ~4s |
| Feature registry size | 11 features |
| Feature dtypes | 5× BIGINT, 3× DECIMAL(18,2), 3× DOUBLE |
| Kill-verified parity mutant tests | 2 |
| Kill-verified skew mutant test | 1 |
| Property-based parity examples (hypothesis) | 40 drawn (events × as_of × timing) per CI run |

All runtimes measured on an Apple M-series machine; CI (Linux x86) will be somewhat slower.

## Demo

### End-to-end run

```bash
# Clone and install
git clone https://github.com/OmerTDK/fraud-feature-store
cd fraud-feature-store
uv sync

# Generate synthetic data (reproducible from seed 42)
make generate
# → data/landing/transactions.parquet (30,032 rows)
# → data/landing/labels.parquet (30,032 rows, 32 fraud)

# Build the leakage-free training frame and see the leakage delta
make build-training-set
# → data/training/training_set.parquet (26,661 rows)
# Leakage check: naive label join would add 3371 rows (3 fraud verdicts from the future)

# Run the full CI suite (lint + tests)
make ci
# → 243 passed, 6 skipped (seed-42 regression pins skip without make generate)
```

### Fraud score demo: both paths, side by side

```bash
# Materialize the online store at the end of the simulation
uv run python3 -c "
from pathlib import Path
from datetime import datetime, UTC
from fraud_feature_store.online_store import materialize
materialize(
    Path('data/landing/transactions.parquet'),
    Path('data/online_store.duckdb'),
    as_of=datetime(2026, 1, 30, 20, 0, 0, tzinfo=UTC),
)
"

# Score account acct-00418 — shows both online and offline paths, confirms parity
uv run fraud-score \
    --account acct-00418 \
    --transactions data/landing/transactions.parquet \
    --store data/online_store.duckdb \
    --as-of 2026-01-30T20:00:00+00:00
```

Output:
```
Account: acct-00418
As-of:   2026-01-30T20:00:00+00:00
Store:   data/online_store.duckdb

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

Heuristic fraud score (online features): 0.5328
Parity: OK — online and offline feature vectors are identical.
```

### Skew demonstration: what goes wrong

```python
from pathlib import Path
from datetime import datetime, UTC
from fraud_feature_store.skew_demo import measure_label_leakage, measure_online_skew

transactions_path = Path("data/landing/transactions.parquet")
labels_path = Path("data/landing/labels.parquet")

# Failure mode 1: label leakage at the training cutoff
leakage = measure_label_leakage(
    transactions_path, labels_path, datetime(2026, 2, 15, tzinfo=UTC)
)
print(leakage)
# → Label leakage at cutoff 2026-02-15T00:00:00+00:00:
#   correct=26661 rows, leaky=30032 rows,
#   leaked=3371 rows (3 future fraud verdicts)

# Failure mode 2: online path skew at 10 minutes into the simulation
skew = measure_online_skew(
    transactions_path, datetime(2026, 1, 1, 0, 10, 0, tzinfo=UTC)
)
print(skew)
# → Online skew: 2/509 accounts diverge (0.4%)
for d in skew.per_account_divergences:
    print(f"  {d['account_id']}: correct txn_count_24h={d['correct_txn_count_24h']}, "
          f"naive txn_count_24h={d['naive_txn_count_24h']}")
# → acct-00074: correct txn_count_24h=0, naive txn_count_24h=1
# → acct-00383: correct txn_count_24h=0, naive txn_count_24h=1
```

## Components

**Transaction event source** (`fraud_feature_store.generator`, `landing`).
Append-only stream of 30,032 synthetic payment transactions (account, merchant, amount, type, timestamp) generated from a fixed seed. Two timestamps per event: `event_time` (when it happened) and `ingested_at` (when the store learned of it, 5–1,800 seconds later). Fraud labels are a separate stream: `label_available_at = event_time + delay`, median 14 days. Written to `data/landing/` as parquet.

**Feature registry** (`fraud_feature_store.features`).
11 account-level features defined once in `FEATURE_REGISTRY`: rolling transaction counts (1h, 24h, 7d), rolling amounts (1h, 24h, 7d), CASH_OUT share (24h), seconds-since-last-transaction (full history), balance volatility (24h), distinct destination count (24h, cross-entity), and first-transaction indicator (full history). Each definition carries its name, window, output dtype, DuckDB aggregation SQL, an explicit `as_of_semantics` statement, and optional declared value range for health reporting. An injection guard (`validate_aggregation_sql_no_subquery`) rejects any `aggregation_sql` containing SELECT/FROM/JOIN/UNION at word boundaries at definition time, preventing subqueries that would bypass the engine's visibility JOIN.

**Offline path** (`fraud_feature_store.engine`).
One generated DuckDB SQL query per batch of requests. Requests LEFT JOIN events on `origin_account_id` and the visibility predicate. `as_of_axis` is a mandatory argument with no default — a default would silently decide the single question point-in-time correctness hinges on.

**Training builder** (`fraud_feature_store.training`).
Assembles a leakage-free training frame: three axes bounded at the cutoff (`event_time`, `ingested_at`, `label_available_at`). `build_leaky_training_set` is the deliberately broken counter-example, differing in exactly one predicate.

**Online store** (`fraud_feature_store.online_store`).
Materializes current feature values for every account into a keyed DuckDB table. The lookup is a primary-key read that does not touch the parquet. The structural difference from the offline path (pre-computed snapshot vs. on-demand join) is what makes parity a real, verifiable property.

**Parity harness** (`tests/test_parity.py`).
Tests asserting exact equality for 4 fixed `(account, timestamp)` pairs across both paths, plus absolute-value pins for ALL 11 features on acct-a, acct-b, and acct-c. Two kill-verification tests confirm the harness catches drift. Absolute-value pins catch symmetric bugs (same wrong value on both paths) that the symmetric parity tests would miss.

**Property-based parity** (`tests/test_parity_properties.py`).
A hypothesis test drawing random event lists (1–15 events, 3-account pool, random lag/amount/type) and asserting offline == online for every drawn account and every feature. Converts "parity at 4 fixed probes" into "parity as an unfalsified property over 40 drawn input spaces per CI run".

**Observability** (`fraud_feature_store.health`).
`build_health_report(store_path)` scans the materialized online store and returns a `FeatureHealthReport`: `materialized_at`, `account_count`, and one `FeatureStatRow` per registry feature carrying `null_count`, `null_rate`, `min_value`, `max_value`, and a `has_range_violation` flag derived from the feature's declared value range.

**Skew demonstration** (`fraud_feature_store.skew_demo`).
`measure_label_leakage`: compares the correct and leaky training builders, returns a typed `LabelLeakageSummary` with exact row counts.
`measure_online_skew`: runs both `INGESTED_AT` and `EVENT_TIME` axis computations for all accounts, returns a typed `OnlineSkewSummary` with per-account divergence records. Kill-verified: the kill-verification test calls `measure_online_skew` directly and asserts `skewed_account_count == 1`; swapping `AsOfAxis.INGESTED_AT` to `AsOfAxis.EVENT_TIME` in the correct path causes both paths to agree and drops the count to 0, failing the assertion.

**Fraud score consumer** (`fraud_feature_store.fraud_score`).
Thin CLI exercising both paths end to end for a single account: online lookup + offline engine at the same timestamp, side-by-side comparison, parity flag, and a heuristic rule-based score (not a trained model).

## Design decisions

See [docs/adr/](docs/adr/) — each major decision documented with its trade-offs:

- [ADR-0001](docs/adr/0001-hand-rolled-feature-store-over-feast.md) — hand-rolled over Feast: the parity machinery is what this project showcases; a framework would hide it.
- [ADR-0002](docs/adr/0002-paysim-generator-and-late-label-stream.md) — PaySim-shaped generator with a separate late-arriving label stream: without the event-to-ingestion gap and the label-delay gap, both correctness demonstrations are vacuous.
- [ADR-0003](docs/adr/0003-duckdb-sql-as-of-engine.md) — DuckDB SQL as-of engine with mandatory knowability axis: one generated query per batch, axis choice with no default, three-axis label bounding.
- [ADR-0004](docs/adr/0004-online-store-materialized-snapshot.md) — online store as a materialized keyed snapshot: the serving form that makes parity a real, verifiable, non-trivial property.
- [ADR-0005](docs/adr/0005-skew-demonstration-and-hardest-decision.md) — skew demonstration design and the hardest decision: why the `as_of_axis` parameter has no default.
- [ADR-0006](docs/adr/0006-hardening-parity-proof.md) — hardening the parity proof: property-based parity, injection guard, novelty features, observability, and bulk INSERT materialization.

## The hardest decision

The single hardest design decision in this project is the **mandatory `as_of_axis` parameter** in `compute_features_as_of`.

```python
def compute_features_as_of(
    transactions_path: Path,
    requests: Sequence[FeatureRequest],
    as_of_axis: AsOfAxis,           # mandatory — no default
    features: Sequence[FeatureDefinition] = FEATURE_REGISTRY,
) -> pa.Table:
```

A "safe default" of `AsOfAxis.INGESTED_AT` would make the API easier to call. Almost every caller wants `INGESTED_AT`. But the exception — when `EVENT_TIME` is needed — is exactly the case where the wrong default would cause silent leakage. A default means the axis decision is made once, in the function definition, for all callers. If the default is ever wrong for one caller, the failure is invisible.

A mandatory argument means the axis decision is made at every call site, by the caller who knows the context. Every use of `AsOfAxis.EVENT_TIME` in production code is a named, auditable, intentional choice. Every use of `AsOfAxis.INGESTED_AT` is a commitment that the caller understood the knowability requirement.

The cost: five extra words at every call site and an import of the enum. The benefit: a code reviewer auditing the system for point-in-time correctness can grep for all axis choices in one command and verify each one. That is the correct exchange for a system whose correctness is its primary claim.

See [ADR-0005](docs/adr/0005-skew-demonstration-and-hardest-decision.md) for the full decision record.

## Standards

Engineering conventions in [standards/](standards/) govern all code in this repo. Linting: `ruff` (check + format). Tests: `pytest`. Package management: `uv`.
