# ADR-0005: Skew demonstration design and the hardest decision: mandatory axis parameter

**Date:** 2026-06-14
**Status:** Accepted

## Context

Phase 5 closes the project.  The brief requires:

1. A *quantified* train/serve skew demonstration — not just "here is a way it
   could go wrong", but concrete numbers from the actual data.
2. A deliberate naive baseline, side-by-side with the correct implementation.
3. A writeup of the single hardest design decision.
4. Regression-pinned tests so the demonstration cannot silently rot.

Two distinct failure modes needed to be demonstrated:

**Failure mode A — label leakage (training time).**  The naive `build_leaky_training_set`
joins labels without gating on `label_available_at`.  The divergence is
measurable: at the 2026-02-15 cutoff on the seed-42 dataset, the naive join
produces 3,371 extra rows — including 3 fraud verdicts that were not known until
after the cutoff.  This failure mode was established in Phase 2 (ADR-0003) and
the numbers were fixed then; Phase 5 adds `LabelLeakageSummary` to name and
pin them explicitly.

**Failure mode B — online path skew (serving time).**  The correct online path
uses `AsOfAxis.INGESTED_AT`: only events the store had received by `as_of` are
visible.  A naive online path would use `AsOfAxis.EVENT_TIME`: any event that
had occurred by `as_of`, regardless of whether the store had received it.  For
accounts with late-arriving events (ingested more than `as_of - event_time`
seconds after the event), the two axes produce different feature values.

On the seed-42 dataset at `as_of = 2026-01-01T00:10:00+00:00` (10 minutes into
the simulation), 2 of the 509 accounts diverge (0.4%):
- `acct-00074`: correct `txn_count_24h = 0`, naive `txn_count_24h = 1`
- `acct-00383`: correct `txn_count_24h = 0`, naive `txn_count_24h = 1`

Both accounts had a transaction event with `event_time < as_of` but
`ingested_at > as_of`.  The correct path sees them as invisible; the naive path
sees them as visible.

The divergence window is bounded by the maximum ingestion lag (30 minutes in
the generator).  At `as_of = 2026-02-15T00:00:00+00:00` (the training cutoff),
all ingestion lags have resolved and 0 of 509 accounts diverge.  This is correct
behaviour: the store's feature values stabilize as late events arrive.

## Decision

### How to demonstrate the skew

**Do not invent a separate broken implementation.**  Use the existing
`AsOfAxis.EVENT_TIME` code path, which already exists in the engine to make the
leakage measurable (ADR-0003, "Restricting the engine to INGESTED_AT only —
Rejected").  The naive online path is `compute_features_as_of` with
`AsOfAxis.EVENT_TIME`; the correct online path is the same function with
`AsOfAxis.INGESTED_AT`.  The only change is the axis argument.

This choice is important: it means the demonstration is *apples-to-apples*.
Both paths use the same engine, the same registry, the same SQL generation.
The only variable is the axis.  A reviewer can read the diff in one line.
If the two paths used different code, a reviewer could not tell whether the
divergence was caused by the axis or by some other implementation detail.

**Regression-pin the exact numbers.**  Six seed-42-specific tests in
`test_skew_demo.py::TestSeed42RegressionPins` assert the exact figures quoted
above.  A code change that silently eliminates the divergence (e.g. by fixing
the generator's ingestion lag to zero) will fail CI with a concrete number
mismatch, not a vague assertion error.

### The hardest decision: mandatory `as_of_axis` parameter with no default

This is the decision the whole project pivots on.

In `compute_features_as_of` the axis (`AsOfAxis.INGESTED_AT` or
`AsOfAxis.EVENT_TIME`) is a mandatory positional parameter with no default.
This was decided in Phase 2 and is documented in ADR-0003 ("The engine
signature forces the axis choice").

The surface-area cost is high: every call site must name the axis explicitly.
The benefit is that the axis decision is auditable at every call site — it
cannot be wrong silently.  A grep for `AsOfAxis.EVENT_TIME` in production code
finds every place where the leaky axis was used intentionally (the skew demo)
or accidentally (a bug).

**Why this is the hardest decision.**  The alternative is a default:

```python
def compute_features_as_of(
    transactions_path: Path,
    requests: Sequence[FeatureRequest],
    as_of_axis: AsOfAxis = AsOfAxis.INGESTED_AT,  # "safe default"
    features: Sequence[FeatureDefinition] = FEATURE_REGISTRY,
) -> pa.Table:
```

A safe default looks attractive: almost every caller wants `INGESTED_AT`, so
why force them to repeat it?  The temptation is strong because `INGESTED_AT`
*is* the right answer in almost every case.

The problem is that the exception — when `EVENT_TIME` is correct — is
*also* almost every case, just framed differently.  Consider:

- A developer writes a new backfill script.  They call `compute_features_as_of`
  without thinking about the axis, relying on the default.  If the default is
  `INGESTED_AT`, they get the correct answer — until someone changes the default.
- A developer writes the online store's materialization.  They also rely on the
  default.  If the default is later changed to `EVENT_TIME` for some use case,
  the online store silently starts leaking future events.

A default means the axis decision is *made once, in the function definition,
for all callers*.  If the default is ever wrong for one caller, the failure
is silent and hard to trace.

A mandatory argument means the axis decision is *made at every call site, by
the caller who knows the context*.  If a caller is wrong, the wrong axis is
visible in the diff and in code review.  The project's headline deliverable —
*demonstrated correctness* — requires that the correctness decision be
visible, not hidden.

The tradeoff accepted: every caller adds five words (`AsOfAxis.INGESTED_AT`
or `AsOfAxis.EVENT_TIME`) and imports the enum.  The benefit is that a code
reviewer auditing the system for point-in-time correctness can grep for all
axis choices in one command and verify each one.  That is the correct exchange.

## Alternatives considered

**Option A: safe default `AsOfAxis.INGESTED_AT`.**
Rejected.  Makes the wrong axis opt-in but hides the correct axis from code
review.  A caller who unknowingly needs `EVENT_TIME` (e.g. for the skew demo)
gets `INGESTED_AT` silently, producing correct-looking but misleading results.
The real risk is the reverse: a caller who needs `INGESTED_AT` but picks
`EVENT_TIME` by mistake, producing a leaky computation that looks right until
training diverges from serving in production.

**Option B: two separate functions `compute_features_as_of_ingested` and
`compute_features_as_of_event_time`.**
Tempting — makes the axis choice visible in the function name.  Rejected
because it doubles the public API surface and couples axis choice to function
dispatch rather than to data.  The parity harness needs to call the same
function with both axes to confirm they diverge; two separate functions would
require separate tests for each path, doubling the fixture duplication.  The
single function with a mandatory axis is more testable.

**Option C: wrap the online store API to hide the axis entirely.**
The `materialize` function in `online_store.py` already hides the axis:
it always uses `AsOfAxis.INGESTED_AT` internally and exposes no axis parameter.
This is the right design for the *serving* entry point — the online path
should never be called with `EVENT_TIME`.  But the offline engine must remain
axis-aware because the training builder, the parity harness, and the skew
demonstration all need to compare the two axes.  Hiding the axis in the
offline engine would make the demonstration impossible.

**Option D: invent a second broken implementation for the skew demo.**
Rejected.  A second implementation with its own bugs would demonstrate a
specific bug, not the axis problem.  Using the same engine with a different
axis demonstrates that the axis is the *only* variable — which is the claim
the project exists to prove.

## Consequences

- Every call to `compute_features_as_of` is a one-line declaration of its
  knowability contract, auditable by any code reviewer.
- The skew demonstration is apples-to-apples: the same engine, the same
  registry, the same SQL, the only variable is the axis.
- The six seed-42 regression tests in `TestSeed42RegressionPins` will fail
  if the generator's ingestion lag behaviour changes or if the axis logic is
  altered, making the demonstration rot-resistant.
- The kill-verification test (`test_measure_online_skew_detects_late_arriving_event_divergence`
  in `TestSkewKillVerification`) calls `measure_online_skew` directly and asserts
  `skewed_account_count == 1`.  Mutating `AsOfAxis.INGESTED_AT` to `AsOfAxis.EVENT_TIME`
  in the `correct_vectors` call inside `measure_online_skew` causes both paths to use
  `EVENT_TIME`, so `acct-late` no longer diverges and `skewed_account_count` drops to 0,
  failing the assertion.
- The grain of `OnlineSkewSummary.per_account_divergences`: one entry per
  account where the two axes disagree, with both correct and naive values for
  every feature in FEATURE_REGISTRY.  Accounts with no late-arriving events
  produce no entry.
- The grain of `LabelLeakageSummary`: one summary per (transactions, labels,
  cutoff) triple; correct and leaky row counts; leaked-row and leaked-fraud
  counts.  The same fixture parquet produces the same counts on every run
  (deterministic generator).
