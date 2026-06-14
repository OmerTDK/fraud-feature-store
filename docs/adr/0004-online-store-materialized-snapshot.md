# ADR-0004: Online store as a materialized keyed snapshot with a separate lookup path

**Date:** 2026-06-14
**Status:** Accepted

## Context

Phase 3 adds the online serving path.  The brief's requirement is two-fold:

1. **Low-latency keyed lookup** — a scoring request for one account must not pay
   the cost of a full as-of join over the transaction parquet.
2. **Provable parity with the offline path** — the parity test harness must be
   able to assert that, for a fixed set of `(account, timestamp)` pairs, both
   paths return value-for-value identical feature vectors.  For parity to be a
   meaningful property it must be possible to fail: the harness must detect if the
   two paths drift.

The central open question (Q6 in the project notes): what form does the online
serving path take?

- **(a) Re-run the offline engine per scoring request.** Every call to `lookup`
  calls `compute_features_as_of` with `as_of = now()`.  The online and offline
  paths share 100% of their code, so parity is trivially true — and therefore not
  meaningful.  The lookup is O(events) — no keying, no pre-computation.
- **(b) Materialize current feature values into a keyed store, then read from
  that.** The engine runs once (or incrementally) over all accounts and writes
  results into a keyed DuckDB table.  The online scoring path is a primary-key read:
  O(1) in accounts, does not touch the parquet.  Parity between the materialized
  snapshot and the offline engine is a real property — it can be violated if the
  materialization timestamp, axis, or feature SQL diverges.

Constraints:
- Must remain framework-agnostic and fully reproducible in CI (no external services).
- The online store must remain keyed (primary-key lookup) — this is the structural
  distinction between the two paths required by the brief.
- The online path must be fed from the same `FEATURE_REGISTRY` as the offline path —
  defining features twice is the train/serve skew bug this project exists to prevent.
- Parity tests must be kill-verifiable: a one-line mutant in materialization must
  cause at least one parity assertion to fail.

## Decision

**(b): Materialize current feature values into a keyed DuckDB table; the online
lookup is a primary-key read of that materialized snapshot.**

Concretely:

- `online_store.materialize(transactions_path, store_path, as_of)` runs the registry's
  generated aggregation query (via `compute_features_as_of` with `AsOfAxis.INGESTED_AT`)
  for every distinct account in the transaction parquet, and writes one row per account
  into a DuckDB table keyed on `account_id`.  The engine code is shared with the offline
  path; only the entry point and destination differ.
- `online_store.upsert(...)` calls `materialize` for a full rebuild at the new timestamp.
  At the project's scale (509 accounts, 30k events) a full rebuild takes ~860ms including
  Python startup; a smart delta (compute only touched accounts) adds complexity with no
  meaningful latency benefit and would require tracking which accounts had new events.
  This decision is revisited in consequences.
- `online_store.lookup(account_id, store_path)` is a single primary-key SQL read:
  `SELECT * FROM online_features WHERE account_id = ?`.  It does not open the parquet.
  Measured: 3.4ms per lookup on the 509-account store after connection establishment.
- The metadata table stores `materialized_at` as a VARCHAR ISO string.  DuckDB's Python
  fetchall/fetchone API requires `pytz` when returning TIMESTAMPTZ values; to avoid
  adding a mandatory dependency for a single timestamp field, the store serializes it as
  a human-readable ISO-8601 string and parses it back on read.  Feature values returned
  via Arrow are unaffected.

**Why parity is non-trivial with this design:** the offline path runs a DuckDB
as-of join over the parquet on every call, returning arbitrary-timestamp results;
the online path reads a pre-computed snapshot from a keyed table.  If the
materialization timestamp, the visibility axis, or any feature's SQL differ between
the two paths, the parity harness will catch it — and two kill-verification tests
confirm this explicitly.

## Alternatives considered

- **Option (a): re-run the engine per lookup.** Rejected.  It makes parity trivially
  true (the two paths are the same code), which means the parity tests prove nothing
  about serving infrastructure.  The brief explicitly calls for the parity tests to
  demonstrate that "two serving paths drifting apart is the default state of the
  world; keeping them provably identical takes deliberate engineering."  A shared code
  path produces that proof only if the online path's execution is identical to the
  offline path's — which is true by construction, making the test vacuous.  The
  lookup is also O(events) per call, which defeats the low-latency requirement.

- **Smart delta upsert (compute only changed accounts).** The natural production
  optimization: on each new batch of transactions, compute features only for accounts
  that appear in the batch, not all 509.  Rejected for this phase because (a) it
  requires tracking which accounts had new events since the last materialization —
  a stateful bookkeeping problem that adds meaningful complexity; (b) at 509 accounts
  and 30k events the full rebuild takes 860ms, which is fast enough for a batch
  materialization job; (c) the parity semantics are cleaner with a full rebuild —
  the store always reflects a single coherent as_of, never a per-account mix.
  Worth revisiting when account count grows by 10x.

- **Separate DuckDB file vs. in-process DuckDB connection pool.** The store uses a
  file-backed DuckDB database so it persists across process restarts and is
  independently inspectable.  An in-process connection pool would be faster (no
  file I/O per connection) but couples the store lifecycle to the process, which
  conflicts with the "deployed = reproducible end-to-end CI run" requirement.

- **SQLite as the keyed store.** SQLite has no DECIMAL type, so monetary amounts
  would need to be stored as text or integer cents.  DuckDB has DECIMAL(18,2) natively
  and is already a project dependency.  No reason to add a second embedded database.

## Consequences

- **Parity is a verifiable structural property.** The two kill-verification tests
  (`test_parity_harness_catches_mutant_materialization` and
  `test_parity_harness_catches_stale_total_amount_for_account_a`) confirm that a store
  materialized at a wrong timestamp produces divergent feature vectors that the harness
  detects.  This satisfies the brief's requirement that parity tests be non-trivial.
- **The three-axis leakage guard is preserved.** The online store calls
  `compute_features_as_of` with `AsOfAxis.INGESTED_AT`, inheriting the full
  knowability contract from Phase 2.  A careless caller who passes `AsOfAxis.EVENT_TIME`
  to `compute_features_as_of` directly would get a leaky snapshot; the online store
  API does not expose that axis.
- **Full rebuild on every upsert.** Correct and simple at this scale; may need a
  delta strategy as account count grows.  Tracked as an open question.
- **Grain of the online store:** one row per `origin_account_id`, reflecting feature
  values as of the materialization `as_of`.  The store is not time-series — older
  materializations are overwritten, not retained.  The parquet landing zone is the
  source of truth for historical replay.
- **Grain of the offline engine (unchanged):** one row per `(request_id, account_id,
  as_of)`, where as_of is caller-supplied.  The offline path supports arbitrary
  historical timestamps; the online path is a snapshot of "now."
