# fraud-feature-store

Point-in-time-correct fraud feature store with provable online/offline parity

> Status: 🚧 under construction — not yet at definition-of-done.

Phase 0 done: stack decision recorded ([ADR-0001](docs/adr/0001-hand-rolled-feature-store-over-feast.md), hand-rolled over Feast) and the canonical transaction-event schema landed (`fraud_feature_store.events`, pydantic v2, 35 validation tests).

Phase 1 done: seeded PaySim-shaped transaction generator with account-takeover fraud injection and a separate late-arriving label stream ([ADR-0002](docs/adr/0002-paysim-generator-and-late-label-stream.md)); `make generate` writes 30,032 transactions + 30,032 labels (32 fraud, 0.107%) to `data/landing/` parquet in under a second, byte-identical per seed; 85 tests.

Phase 2 done: typed registry of 9 account-level features and a DuckDB as-of join engine whose signature forces the knowability-axis choice ([ADR-0003](docs/adr/0003-duckdb-sql-as-of-engine.md)); `make build-training-set` builds a 26,661-row leakage-free training frame in ~1s, where a naive label join would add 3,371 rows whose labels did not yet exist at the cutoff (3 of them future fraud verdicts); 151 tests.

## Why this exists

<!-- System narrative: the problem, why it is interesting, what it demonstrates. -->

## Architecture

<!-- Diagram + one paragraph per component. -->

## Results

<!-- Quantified outcomes: runtime, cost, test count, data volumes. Real numbers only. -->

## Design decisions

See [docs/adr/](docs/adr/) — each major decision documented with its trade-offs.

## Quickstart

<!-- Reproducible setup: clone → install → run end-to-end. -->

## Standards

Engineering conventions in [standards/](standards/) govern all code in this repo.
