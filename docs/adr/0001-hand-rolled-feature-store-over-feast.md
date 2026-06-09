# ADR-0001: Hand-rolled feature store over Feast

**Date:** 2026-06-10
**Status:** Accepted

## Context

The central stack decision the brief deliberately left open: build the feature store by
hand (warehouse-backed offline path + lightweight online store) or adopt an existing
framework such as Feast.

The deciding force is what this project exists to demonstrate. The headline artifacts
are point-in-time correctness and provable online/offline parity — the two correctness
problems of ML feature infrastructure. The deliverable is the *mechanics*: as-of join
semantics, leakage tests, a parity suite in CI, and a quantified train/serve skew
demonstration where a deliberately broken implementation is shown next to the correct
one.

Constraints that bound the choice:

- Fixed stack regardless: Python, DuckDB locally with BigQuery as the warehouse target,
  pytest, GitHub Actions.
- Scope is small: one synthetic transaction stream, a handful of feature families
  (rolling windows, time-since-last-event, velocity/novelty flags), a thin demo
  consumer. No production-scale streaming.
- Everything must be reproducible end-to-end in CI on every PR.

## Decision

Hand-roll the feature store. Both serving paths are built in this repo from a single
set of feature definitions; no feature-store framework dependency.

The first piece of that machinery lands with this ADR: a canonical transaction-event
schema (`fraud_feature_store.events.TransactionEvent`) that every later component
consumes. It carries two timestamps with strictly different meanings — `event_time`
(when the transaction happened; feature windows are defined over this axis) and
`ingested_at` (when the store learned of it; *knowability* is defined over this axis).
A backfill is point-in-time correct precisely when it uses only events with
`ingested_at <= T` for a feature computed as of T. Conflating the two axes is the
leakage bug this project demonstrates and tests against, so the distinction is enforced
at the schema boundary: both timestamps are mandatory, timezone-aware, normalized to
UTC, and `ingested_at` may never precede `event_time`.

## Alternatives considered

- **Feast.** The strongest alternative: real ecosystem fluency signal, maintained
  integrations for offline/online stores, a registry, and `get_historical_features`
  with point-in-time join semantics built in. Rejected because it hides exactly the
  machinery this project exists to showcase — the as-of join and the
  materialization-freshness logic are Feast internals. The portfolio evidence would
  reduce to "configured feature views correctly," and the skew demonstration would mean
  deliberately breaking a framework rather than contrasting two implementations of
  mechanics we own. Framework leverage is also minimal at this scope: one event stream
  and a handful of features do not need a registry, providers, or plugin stores, while
  the dependency and configuration surface would dominate the diff.
- **Managed platforms (Tecton, Hopsworks, SageMaker Feature Store).** Rejected:
  account-bound services break "reproducible end-to-end in CI on every PR," add cost,
  and demonstrate vendor operation rather than correctness engineering.
- **Hybrid (hand-rolled offline path + Feast online store).** Rejected as the worst of
  both: parity must then be proven across two heterogeneous stacks without a shared
  feature-definition layer, which reintroduces the exact drift problem the project is
  supposed to engineer away.

## Consequences

- We own every correctness mechanism: as-of joins, leakage tests, online freshness,
  and the parity harness. That is the point — and also the risk; there is no framework
  to blame, so the test suites carry the burden of proof.
- More code than the Feast equivalent: feature definitions, backfill, and serving are
  all written here. Scope discipline (per the brief) keeps that tractable.
- No framework lock-in or version churn; the only heavyweight dependencies are the
  storage engines already fixed by the portfolio (DuckDB/BigQuery).
- The canonical event schema is now load-bearing: every later phase (generator,
  backfill, online store, parity suite) builds on `TransactionEvent`, so schema changes
  after Phase 1 require a migration story.
- A reviewer wanting evidence of framework fluency will not find Feast here; the README
  must make the build-vs-buy reasoning visible instead.
