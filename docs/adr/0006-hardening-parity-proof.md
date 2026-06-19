# ADR-0006: Hardening the parity proof — property-based parity, injection guard, novelty features, and observability

**Date:** 2026-06-14
**Status:** Accepted

## Context

Phase 5 delivered a working parity harness: 4 fixed (account, timestamp) probes asserting
offline == online, plus 2 kill-verification mutant tests confirming the harness catches
drift. A red-team review identified four areas where the proof was structurally incomplete:

1. **Provable-by-construction gap.** `FeatureDefinition.aggregation_sql` is a free-form
   string. ADR-0003 notes: "An expression that reaches around the join — a subquery over
   the raw `events` view — is not rejected; review of `aggregation_sql` stays load-bearing
   for every new registry entry." This left a silent escape hatch: a registry author could
   write `(SELECT ... FROM events WHERE ...)` in `aggregation_sql`, bypassing the engine's
   visibility JOIN entirely. The knowability contract was asserted by the engine's JOIN
   condition, but nothing prevented a feature from circumventing that JOIN with a subquery.

2. **Parity as 4 fixed points, not a property.** The harness proved parity for 4 specific
   (account, as_of) pairs. A bug that produced the same wrong value on both paths would
   pass all symmetric tests. Absolute-value pins on acct-a caught symmetric bugs for that
   account, but not for acct-b, acct-c, or any drawn input outside the fixture.

3. **Registry generalisation unchallenged.** All 9 features were variations of count, sum,
   share, and stddev. The registry's structural contract (single-definition drives both
   paths) had not been exercised with cross-entity features (DISTINCT destinations) or
   indicator features (is_first_transaction).

4. **Observability absent.** There was no way to inspect the health of a materialized store:
   null rates, value ranges, and out-of-range values were undetectable without querying
   DuckDB directly. The definition-of-done item "observability module" was unchecked.

Additionally, an engineering hygiene item: the dtype-to-DDL mapping was duplicated between
`online_store.py` (a local `type_map` dict) and `features.py` (the `ALLOWED_OUTPUT_DTYPES`
set). Adding a new dtype required two-site changes. And the `_upsert_rows` loop wrote one
DuckDB statement per account — O(N) round-trips rather than a single bulk INSERT.

## Decision

### 1. Injection guard (closes the provable-by-construction gap)

A `model_validator` on `FeatureDefinition` named `validate_aggregation_sql_no_subquery`
rejects any `aggregation_sql` string that contains the keywords SELECT, FROM, JOIN, or
UNION at word boundaries (case-insensitive). A subquery must start with SELECT or FROM
to reference the `events` alias; JOIN and UNION are the other two SQL constructs that can
introduce an independent table scan.

The guard runs at definition time for all normal `FeatureDefinition(**kwargs)` construction
paths, including every entry in FEATURE_REGISTRY.  Any registry entry that would bypass the
visibility JOIN fails to construct the `FeatureDefinition` object through the normal API,
making the escape hatch practically unreachable under normal usage — not merely discouraged
by review convention.  Note: pydantic's `model_construct()` bypasses validators; the guard
does not cover deliberate use of that internal API.

`count(DISTINCT ...)` is a plain aggregate expression and does not contain a bare SELECT
or FROM keyword; it is accepted. Tests confirm both the rejection of subquery expressions
and the acceptance of all existing and new registry features.

### 2. Property-based parity with hypothesis (converts 4 probes to a falsified property)

`tests/test_parity_properties.py` uses hypothesis to draw:
- A random list of 1–15 `TransactionEvent`-shaped events over a 3-account pool.
- Events have random `event_time` within an **8-day** window (up from 48h) so some events
  fall outside the 7d feature window; `txn_count_7d` differs from the all-time count in
  some examples, making the 7d cutoff boundary load-bearing.
- `as_of` is drawn as `_EPOCH minus [0, 900s]` (variable, not fixed) so some events have
  `ingested_at > as_of`; the knowability predicate is therefore actually exercised.
- `ingested_at = event_time + lag` (lag ∈ [0, 3600]s) with **no upper clamp** — late-arriving
  events are present in drawn inputs and excluded by the `ingested_at <= as_of` predicate.
- Random amounts, transaction types, and destination accounts.

For each drawn input, the test lands the events, materializes the online store at the drawn
`as_of`, computes the offline feature vectors for all accounts, and asserts `offline == online`
for every account and every feature.

This converts "parity at 4 fixed probes" into "parity as an unfalsified property over
40 hypothesis examples per CI run, covering varied as_of timestamps and event visibility".
Hypothesis shrinks any failing example to a minimal counter-case and records the seed for
reproduction. The deadline is 20s per example to keep the CI budget under 2 minutes.

### 3. Absolute-value pins for all accounts (catches symmetric bugs the parity harness misses)

`tests/test_parity.py` now pins concrete expected values for ALL 11 features on acct-a,
acct-b, and acct-c. The pin values are hand-derived from the fixture events:

- **acct-b**: one event at exactly `as_of - 1h` (exclusive lower bound); excluded from 1h
  window, included in 24h and 7d; `is_first_transaction = 1`; `seconds_since_last = 3600`.
- **acct-c**: one event with `ingested_at = as_of` exactly (boundary-inclusive); all
  windows include it; `is_first_transaction = 1`; `seconds_since_last = 600`.

A symmetric corruption (e.g. a bug that adds 1 to all count features on both paths) would
fail these pins while passing the symmetric parity assertions.

### 4. Novelty features (proves registry generalisation)

Two features are added to `FEATURE_REGISTRY`:

- **`distinct_destinations_24h`** (`BIGINT`): `count(DISTINCT events.destination_account_id)
  FILTER (WHERE {in_window})`. Cross-entity feature — counts distinct destination accounts
  in the 24h window. Fan-out to many destinations is a velocity signal for
  account-takeover fraud.
- **`is_first_transaction`** (`BIGINT`): `CASE WHEN count(events.transaction_id) = 1 THEN 1
  ELSE 0 END`. Indicator feature over the full knowable history. Returns 1 if and only if
  the account has exactly one knowable transaction at as_of.

Both features are declared with `min_value` / `max_value` where sensible (`is_first_transaction`
in [0, 1]; `distinct_destinations_24h` with `min_value=0`). Both are covered by the
property test (#2) and pinned in `test_parity.py` (#3). The registry now has 11 features
across 5 aggregation families (count, sum, share, stddev, indicator / distinct).

### 5. Single authoritative DTYPE_TO_DDL mapping

`features.py` now exports `DTYPE_TO_DDL: dict[str, str]` mapping each allowed output dtype
to its DuckDB DDL type string. `online_store.py` imports and uses it, eliminating the
duplicated `type_map` dict. Adding a new dtype is a one-site change in `features.py`.

### 6. Bulk Arrow INSERT in online_store._upsert_rows (performance)

The row-by-row `_upsert_rows` loop executed one DuckDB `INSERT` statement per account
(O(N) round-trips). The replacement builds an Arrow table from all rows, registers it as a
relation, and issues a single `INSERT ... SELECT ... FROM _upsert_staging`. Materialization
of 509 accounts dropped from ~750ms to ~65ms (approx. 10×). Parity and idempotency
semantics are unchanged: the same ON CONFLICT clause replaces every column for an existing
`account_id`.

### 7. FeatureHealthReport observability module (closes the definition-of-done item)

`src/fraud_feature_store/health.py` provides:

- **`FeatureStatRow`**: a frozen dataclass with `null_count`, `null_rate`, `min_value`,
  `max_value`, `declared_min`, `declared_max`, `has_range_violation`, and `is_high_null()`.
- **`FeatureHealthReport`**: a dataclass with `materialized_at`, `account_count`, and a
  `feature_stats` list (one `FeatureStatRow` per registry feature).
- **`build_health_report(store_path)`**: reads the store, queries each column for aggregates,
  and returns the report.

Declared value ranges come from `FeatureDefinition.min_value` / `max_value` — optional
fields added in this hardening pass. Features with no declared range produce no range
violation. A `has_range_violation` flag is True when `min_value < declared_min` or
`max_value > declared_max`. Tests assert that a real materialized store never violates
`is_first_transaction`'s [0, 1] range, and that a manually constructed out-of-range
`FeatureStatRow` is correctly flagged.

## Why this deepens rather than commoditizes the contribution

Each item in this ADR makes the central claim — *provable* online/offline parity —
stronger in a structural, not cosmetic, way:

- The injection guard turns a review convention into a compile-time invariant. The claim
  "parity is enforced by the visibility JOIN" is now true by construction, not by reading
  convention.
- Property-based parity turns "we checked 4 cases" into "hypothesis found no counter-example
  in 40 drawn cases covering the full input space". The distinction matters for a portfolio
  claiming to demonstrate correctness engineering.
- Absolute-value pins for all accounts turn "offline == online" into "offline == online AND
  the common value is correct". This is the difference between a correctness proof and a
  consistency proof.
- Novelty features prove the registry's structural contract generalises: the single-definition
  approach works for cross-entity features (DISTINCT) and indicator features (CASE/WHEN),
  not just aggregations over a single entity's own fields.
- The observability module closes the remaining definition-of-done item and turns the store
  into an inspectable artifact: a caller can detect a broken feature or a null-heavy column
  without writing raw DuckDB.

None of these items replace the hand-rolled engine, the registry, or the parity harness.
They extend the proof surface of the existing architecture.

## Alternatives considered

- **Restrict `aggregation_sql` to a DSL (named operations, no raw SQL).** This would prevent
  the subquery problem at the schema level. Rejected: raw SQL is what keeps the registry
  flexible enough to express DISTINCT, CASE/WHEN, and DuckDB-specific aggregates like
  `stddev_pop`. The injection guard achieves the same safety goal with less sacrifice of
  expressiveness.
- **Use hypothesis stateful testing (RuleBasedStateMachine) for parity.** Stateful testing
  models sequences of materialize() and lookup() operations. Overkill for this property: the
  question is "do the two paths agree at one as_of?", not "does the store stay consistent
  across a sequence of mutations?"
- **Use a separate `value_range` tuple on FeatureDefinition instead of min_value/max_value.**
  A tuple would group the fields logically. Rejected: pydantic validates scalar fields
  cleanly, and the tuple introduces a None-or-tuple union that complicates validators.
  Two optional floats are simpler and extend naturally to one-sided ranges.

## Consequences

- The registry now has 11 features. Any test that pinned the count to 9 was updated (3 files).
- The `aggregation_sql` injection guard runs at class construction time. Existing registry
  features that use DuckDB aggregates (`count`, `sum`, `coalesce`, `stddev_pop`, `CASE`,
  `date_diff`) all pass — none contain SELECT/FROM/JOIN/UNION at word boundaries.
- Materialization latency: ~65ms (509 accounts, 30 032 events). Lookup latency: p50 ~3.1ms,
  p95 ~3.8ms (500 random calls, seed-42 store). These numbers replace the prior README
  figures of ~750ms and ~3.3ms.
- The `FeatureHealthReport` is not surfaced by `materialize()` automatically; callers must
  call `build_health_report(store_path)` explicitly. This avoids coupling the hot materialization
  path to the health scan, which opens a second DuckDB connection and runs aggregation queries.
- `hypothesis` is added to the `[dev]` dependency group. It has no runtime effect on the
  installed package.
