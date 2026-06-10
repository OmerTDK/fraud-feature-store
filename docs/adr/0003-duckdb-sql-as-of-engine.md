# ADR-0003: DuckDB-SQL-first as-of engine with a mandatory knowability axis

**Date:** 2026-06-10
**Status:** Accepted

## Context

Phase 2 builds the offline point-in-time path: compute feature values for an account as of
an arbitrary timestamp, and assemble a leakage-free training frame from them. Two design
questions dominate:

1. **How features are computed** — generate SQL and let DuckDB do the as-of join, or loop
   over requests with a dataframe library (pandas/polars) applying window logic in Python.
2. **How as-of correctness is enforced structurally** — the data has two timestamp axes
   (`event_time`, when it happened; `ingested_at`, when the store learned of it; ADR-0001)
   plus a third for labels (`label_available_at`, ADR-0002). Every historical leakage bug
   is some code path silently picking the wrong axis. The engine must make that choice
   impossible to make silently.

Constraints: DuckDB locally with BigQuery as the eventual warehouse target (brief), the
landing parquet from Phase 1 as the only input, byte-stable deterministic output for the
Phase 4 parity suite, and hand-computable test fixtures.

## Decision

**One generated DuckDB SQL query per backfill, driven by the typed feature registry.**
`fraud_feature_store.features.FEATURE_REGISTRY` defines each feature once — name, window,
output dtype, aggregation SQL, and an explicit `as_of_semantics` statement. The engine
(`fraud_feature_store.engine`) composes a single query: requests LEFT JOIN events on
account and visibility, one filtered aggregate per feature, grouped per request. SQL is
confined to the engine's three small generator functions, two module-level query
constants in the training builder, and the session-timezone pin; feature authors never
write join or visibility logic.

**As-of correctness is enforced structurally, in three ways:**

1. **The engine signature forces the axis choice.** `compute_features_as_of` takes
   `as_of_axis: AsOfAxis` with **no default**. `INGESTED_AT` is knowability — what the
   store had received by T, the only axis valid for training and scoring. `EVENT_TIME`
   reproduces the classic leakage bug and exists solely so tests and the skew
   demonstration can measure it. A default would silently decide the one question
   point-in-time correctness hinges on; the parameter makes every call site auditable.
2. **The visibility predicate lives in one place** — the generated JOIN condition
   (`events.<axis> <= requests.as_of`). Feature aggregation SQL receives the window
   predicate through a validated `{in_window}` placeholder (windows are over
   `event_time`; visibility is over the chosen axis — the two-axes distinction in code).
   The placeholder contract keeps join and visibility logic out of feature authors'
   hands; knowability itself is enforced by the visibility join, not by definition-time
   validation. Aggregation SQL is free-form, so an expression that reaches around the
   join — a subquery over the raw `events` view — is not rejected; review of
   `aggregation_sql` stays load-bearing for every new registry entry.
3. **The training builder bounds all three time axes at the cutoff.** A training row
   must have been enumerable at training time, so transactions are bounded on both of
   their axes — `event_time <= training_run_cutoff` *and* `ingested_at <=
   training_run_cutoff`; a transaction the store had not yet ingested at the cutoff
   cannot become a row even if its label claims earlier availability — and labels have
   their own knowability gate: joined only where `label_available_at <=
   training_run_cutoff`, with immature transactions *excluded* rather than labeled
   early. The deliberately broken `build_leaky_training_set` shares the transaction
   bounds and differs in exactly one predicate (the label gate), so the leakage delta is
   attributable and measurable (26,661 vs 30,032 rows at the demo cutoff; 3,371 leaked
   labels, 3 of them future fraud verdicts).

Supporting decisions: the DuckDB session timezone is pinned to UTC (TIMESTAMPTZ output
otherwise inherits the host timezone — caught by the output schema pin test on a Berlin
machine, and guarded in CI by a subprocess test that forces a non-UTC host zone);
trailing windows are `(as_of - W, as_of]` with both bounds emitted explicitly, and the
join also bounds event occurrence (`event_time <= as_of`) as defense-in-depth against
parquet that violates the ingestion invariant; windows must be a whole number of
seconds (validated at definition time — sub-second windows would truncate to an empty
interval); an event ingested exactly at `as_of` is knowable; output rows are keyed by a
caller-supplied unique `request_id` and ordered deterministically.

## Alternatives considered

- **Dataframe loops (pandas/polars per-request window filtering).** Rejected: the
  visibility filter becomes per-feature application code — exactly where axis bugs breed;
  per-request Python loops are O(requests × events) versus one hash join; and the logic
  would have to be rewritten as SQL anyway for the BigQuery target. SQL generated from
  the registry ports by swapping the dialect, not the architecture.
- **polars `join_asof`.** Genuinely fast, but it returns the *latest row* at or before a
  timestamp, not windowed aggregates over knowable history; each window would still need
  hand-rolled filtering, reintroducing the per-feature axis decision.
- **Raw SQL per feature (no registry).** Rejected: nine features each carrying their own
  copy of the join and visibility predicate is nine places for the axis bug to hide. The
  placeholder contract (windowed features *must* reference `{in_window}`, windowless must
  not — validated at definition time) keeps window logic out of feature authors' hands.
- **Restricting the engine to `INGESTED_AT` only.** Tempting — make the wrong axis
  unrepresentable. Rejected because the project's headline deliverable is *measured*
  leakage: the naive axis must be computable by the same engine for the comparison to be
  apples-to-apples. The compromise is that the leak is opt-in, explicit, and named at
  every call site.
- **Labeling immature transactions NULL instead of excluding them.** Rejected: a NULL
  label in a training frame invites a silent `fillna(0)` downstream — the same bug with
  one more step. Exclusion plus the row-count delta makes immaturity visible.

## Consequences

- The registry is now the single source of truth the Phase 3 online path must consume;
  parity (Phase 4) reduces to "two execution paths over one definition set."
- Adding a feature is one registry entry plus exact-value fixture tests; the engine does
  not change. The `as_of_semantics` field forces every new feature to state its
  knowability contract in prose, reviewable in diff.
- The leaky paths (`AsOfAxis.EVENT_TIME`, `build_leaky_training_set`) ship in the
  package, clearly documented as counter-examples. That is deliberate: Phase 5 quantifies
  skew with them, and tests pin their divergence. The cost is that a careless caller
  *could* use them; the mitigation is the mandatory axis argument and naming.
- Feature SQL is dialect-specific (DuckDB `FILTER`, `INTERVAL n SECOND`, `stddev_pop`).
  The BigQuery port will need a dialect pass over nine aggregation strings — accepted;
  the structure (registry + generated join) is the portable part.
- The engine materializes one row per request in memory via Arrow; fine at portfolio
  scale (30k events, 26.7k requests, ~1s), revisit if requests grow by orders of
  magnitude.
