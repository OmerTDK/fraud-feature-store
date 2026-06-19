# Brief 03 — Fraud Feature Store

Repo working title: `fraud-feature-store` (M). Finalized in the project's own brainstorm.

## Mission

Build a fraud feature store over a synthetic payment-transaction stream that is
**point-in-time correct** and has **provable online/offline parity**: every feature is
defined once, served through two paths (offline for training, online for scoring), and a
parity test suite demonstrates the two paths return identical values. The headline
artifact is not the features — it is the **parity tests** and a documented demonstration
of train/serve skew: a naive implementation that leaks future data, shown side by side
with the correct one, with the divergence quantified.

## Staff signal

**Axis C — ML-adjacent engineering.** This clears the staff bar because point-in-time
correctness and online/offline parity are the two correctness problems that separate
ML-infrastructure engineering from dashboard work:

- **Point-in-time correctness** proves an understanding of label leakage — the most
  common and most expensive silent failure in production ML. Backfilled training
  features must reflect only what was knowable at event time, never after.
- **Online/offline parity** proves an understanding of train/serve skew — the second
  most common failure. Two serving paths drifting apart is the default state of the
  world; keeping them provably identical takes deliberate engineering (single feature
  definitions, shared computation contracts, parity tests in CI).
- The deliverable is *verified correctness*, not a model. Demonstrating the failure mode
  (a deliberately broken naive baseline) next to the fix, with measured divergence, is
  the kind of evidence a reviewer cannot get from a tutorial repo.

## Scope

**In:**

- Feature definitions over a transaction stream (e.g. rolling transaction counts and
  amounts per borrower over multiple windows, time-since-last-event, velocity and
  novelty signals such as new-merchant and new-device flags).
- Offline path: point-in-time-correct backfill of training features over historical
  transactions, with as-of join semantics and leakage tests.
- Online path: low-latency feature lookup for a scoring request.
- **Parity test suite** — for a fixed set of entities and timestamps, the offline and
  online paths must return identical values; runs in CI on every PR.
- A documented **train/serve skew demonstration**: a naive (leaky or drifting)
  implementation vs. the correct one, with quantified divergence.
- Synthetic transaction data: consumed from the credit data platform's generator, or
  generated standalone in a PaySim-like shape (fraud-labeled payment transactions).
- A thin demo consumer (e.g. a simple fraud-score script) that exercises both paths
  end to end.

**Out:**

- Serious fraud model development — model quality is explicitly not the point; the demo
  consumer stays thin.
- Production-scale streaming infrastructure (Kafka clusters, exactly-once delivery) —
  real-time streaming depth belongs to a different portfolio axis.
- Entity resolution / customer matching across products — a separate project on the
  menu, not this one.
- Real payment or fraud data — everything is synthetic and shareable.

## Architecture

Framework-agnostic component view; the concrete implementation (hand-rolled vs. an
existing feature-store framework) is decided in the project's own brainstorm — see Stack.

1. **Transaction event source.** Append-only stream of payment transactions
   (borrower, merchant, device, amount, timestamp, fraud label) from the platform
   generator or a standalone PaySim-shaped synthetic generator. Reproducible from a
   fixed seed.
2. **Feature definitions (single source of truth).** Each feature defined exactly once
   — entity, computation, time window — in a form both serving paths consume. Parity is
   designed in, not bolted on.
3. **Offline store + backfill job.** Warehouse-backed historical feature values; the
   backfill computes features as-of each training timestamp (point-in-time joins), never
   peeking past it.
4. **Online store + serving path.** Low-latency keyed lookup of current feature values
   for scoring requests, kept fresh as new transactions arrive.
5. **Parity test harness.** Materializes both paths for a fixed entity/timestamp set and
   asserts value-for-value equality; wired into CI.
6. **Skew demonstration.** A deliberately naive implementation (e.g. windowing on load
   time instead of event time) run against the correct one, with the divergence measured
   and written up.

## Build phases

Each phase ends with an ADR, passing tests, and a README update.

- **Phase 0** — repo scaffold from the template, CI green, standards wired in; stack
  decision brainstorm (hand-rolled vs. framework) recorded as the first real ADR.
- **Phase 1** — transaction data: consume the platform generator's output or build the
  PaySim-shaped standalone generator; land the raw event stream.
- **Phase 2** — feature definitions + offline path: point-in-time-correct backfill with
  as-of joins; leakage tests proving no feature uses post-timestamp data.
- **Phase 3** — online path: keyed serving store and lookup, fed from the same feature
  definitions.
- **Phase 4** — parity test suite (the headline): offline and online values asserted
  identical in CI; backfill correctness regression-tested.
- **Phase 5** — train/serve skew demonstration: naive baseline vs. correct
  implementation, quantified divergence, written up as the hardest-decision narrative;
  results section, docs, polish.

## Stack

- **Deliberately not pre-decided.** The central stack choice — hand-rolled feature store
  (warehouse + lightweight online store) vs. an existing framework such as Feast — is
  made in the project's own brainstorm and documented as an ADR with the trade-off:
  hand-rolling proves the mechanics from first principles; a framework proves
  tool-ecosystem fluency but hides the correctness machinery this project exists to
  showcase. Note the trade-off; do not pre-decide here.
- **Fixed regardless of that choice:** Python for generation, backfill, serving, and
  tests; DuckDB for local development with BigQuery as the warehouse target (consistent
  with the rest of the portfolio); pytest for the parity and leakage suites; GitHub
  Actions for CI.

## Deployed means

A **reproducible end-to-end run in CI** — generate (or ingest) transactions, backfill
offline features, populate the online store, run the parity suite — plus a **documented
demo** in the README showing both serving paths answering the same request with
identical values, and the skew demonstration with real numbers.

## Dependencies

- **Transaction-shaped data from the credit data platform's generator** (platform
  Phase 1). If building ahead of or independently from the platform, fall back to a
  standalone PaySim-shaped synthetic generator — the rest of the project is unaffected.
- No dependency on the platform's dbt spine, semantic layer, or risk marts.

## Definition of done

- [ ] README that tells the **system story**, with an architecture diagram.
- [ ] **ADRs** for each major design decision (the tradeoff, not just the choice).
- [ ] **Full CI green** — lint + tests on every PR.
- [ ] Meaningful **tests / data contracts** (not just `not_null`/`unique`).
- [ ] **Observability** where applicable (test results, freshness, anomalies).
- [ ] A **results section** with quantified outcomes (runtime, cost, test count, savings).
- [x] **Generated docs** published (pdoc → GitHub Pages via `.github/workflows/docs.yml`).
- [ ] A short writeup of the **single hardest design decision**.
- [ ] Conforms to **Omer's coding standards** (§6).
- [ ] **Public** repo with a clean history once polished.
