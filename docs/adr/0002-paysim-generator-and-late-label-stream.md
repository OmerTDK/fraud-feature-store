# ADR-0002: PaySim-shaped generator with a late-arriving label stream

**Date:** 2026-06-10
**Status:** Accepted

## Context

Phase 1 lands the transaction data everything else consumes. The brief allows either
consuming an external generator or building a standalone PaySim-shaped one; the program
decision was standalone, in this repo. That makes the generator's design choices
feature-store design choices: the data must exhibit exactly the temporal structure the
later phases demonstrate correctness against.

Three gaps must exist in the data or the headline demonstrations are vacuous:

1. **Event-to-ingestion gap** (`ingested_at > event_time`) — without it, windowing on
   `event_time` and windowing on `ingested_at` produce identical features and the
   point-in-time join in Phase 2 has nothing to be correct *about*.
2. **Event-to-label gap** (`label_available_at >> event_time`) — without it, a training
   set can join labels at event time without consequence and the leakage demo cannot
   show divergence.
3. **Temporal fraud structure** — fraud must be bursty and account-correlated, or
   velocity features have no signal and the skew demonstration degenerates into noise
   comparison.

Reproducibility is a hard requirement: a fixed seed must yield byte-identical output,
because the parity suite and CI runs re-generate the data on every PR.

## Decision

**Standalone seeded generator (`fraud_feature_store.generator`), PaySim-shaped.**
The shape follows Table 1 of Lopez-Rojas, Elmir & Axelsson (2016), *"PaySim: a
financial mobile money simulator for fraud detection"* (EMSS 2016), dataset PS41840
(24,638,052 simulated transactions). Type mix computed from the published counts:
CASH_OUT 36.6%, PAYMENT 36.3%, CASH_IN 18.3%, TRANSFER 8.2%, DEBIT 0.6%. Per-type
amount distributions are lognormal with the paper's published per-type means scaled
1:100 into a euro-like range (TRANSFER ≈ 6,308 mean vs PAYMENT ≈ 108 — the ratios are
the signal, the currency is not disclosed in the paper). Balances evolve per account
through a chronological ledger pass; insufficient funds leave balances unchanged while
the attempted amount is still recorded, mirroring the published dataset's
balance-inconsistency quirk (which is itself fraud signal). Merchant counterparties
report zero balances.

**Fraud labels are a separate, late-arriving stream.** `FraudLabel` carries
`(transaction_id, is_fraud, label_available_at)` where
`label_available_at = event_time + delay`, delay drawn lognormal with median 14 days,
clamped to [1, 90] days. Every transaction eventually receives a label — a fraud
verdict or a matured not-fraud confirmation. The event schema deliberately has **no**
`is_fraud` field: at scoring time the verdict does not exist yet, and modeling it
otherwise would bake label leakage into the data contract itself. The Phase 2/5
leakage demonstration depends on this gap: a naive backfill that joins labels by
`transaction_id` alone trains on verdicts that were days away from existing.

**Fraud injection is account-takeover episodes**, following the published PaySim fraud
scenario ("taking control of customers' accounts and try to empty the funds by
transferring to another account and then cashing out of the system"): one TRANSFER
drains 75–95% of the victim's balance into a fresh mule account, then 2–4 CASH_OUTs at
30–300 second gaps empty the mule. Episodes are injected until the configured fraud
rate is met (default 0.1%; for comparison, the Kaggle PaySim dataset reports 0.129%).
Episodes are injected whole: generation stops at the first episode that reaches the
target, so the realized fraud rate can overshoot the configured rate by up to one
episode. Victims are drawn independently per episode, so two episodes can share a
victim — legal and ledger-consistent: the second takeover drains whatever balance the
first left behind.

**`ingested_at` is simulated** as `event_time + lag`, lag drawn from a shifted
exponential (a fixed 5s offset plus an exponential with mean 180s), clamped above at
30min — a realistic pipeline delay, small enough that most windows are unaffected and
large enough that some are: the property leakage tests need.

**Monetary precision contract: `max_digits=18, decimal_places=2`** on every monetary
field, enforced by pydantic at the schema boundary (rejects, never rounds) and carried
into storage as parquet `decimal128(18, 2)`. 18,2 is the conventional banking NUMERIC
shape: cents are the ledger unit, and 16 integer digits dwarf any simulated volume. The
generator quantizes everything it emits to cents; out-of-contract values are bugs and
fail loudly.

**Reproducibility:** one `random.Random(seed)` instance, strictly ordered draws, and
deterministic id assignment. Same config ⇒ byte-identical parquet, tested in CI.

## Alternatives considered

- **`is_fraud` inline on the transaction event (the Kaggle PaySim layout).** Rejected:
  it asserts the verdict is knowable at event time, which is false in any real fraud
  system and makes the leakage demonstration impossible — there is no gap left to
  leak across. The split stream is the entire point of this phase.
- **Replaying the Kaggle PaySim dataset or running the Java simulator.** Rejected: the
  published dataset has neither ingestion timestamps nor label-availability timestamps
  (it is one CSV with inline `isFraud`), so both gaps would have to be retrofitted
  anyway; the 6.3M-row artifact would dominate the repo or require a download step; and
  the Java/MASON simulator adds a JVM dependency to CI for no correctness benefit.
- **Fraud as a uniform random flag at 0.1%.** Rejected: uncorrelated noise gives
  velocity and novelty features nothing to detect, and the skew demonstration would
  compare two implementations on data where being wrong has no measurable cost.
- **numpy-vectorized generation.** Rejected at this scale: 30k rows generate in under
  a second with the stdlib; `random.Random` keeps the draw-order determinism story
  auditable and the dependency surface minimal. Revisit only if simulation size grows
  by orders of magnitude.
- **Float amounts / looser precision.** Rejected: floating-point money drifts under
  aggregation, which a financial feature store cannot tolerate; 2 decimal places
  matches both the source material and the cent-denominated ledger convention; pydantic
  validates rather than quantizes so that precision violations surface as failures
  instead of silent rounding.

## Consequences

- Phase 2 must respect two distinct knowability axes — `ingested_at` for features,
  `label_available_at` for labels — and the data now punishes conflating them, by
  construction.
- Generated data stays out of git (`data/landing/` is ignored); `make generate`
  reproduces it byte-identically from the seed, so CI can regenerate on every run.
- The canonical event schema gained its precision contract; any later producer
  (including the Phase 3 online path) must emit cent-quantized decimals or fail
  validation.
- Mule accounts transact only within fraud episodes — a deliberately clean signal.
  Good for proving feature correctness, too easy for benchmarking model quality; that
  is in line with the brief (model quality is explicitly out of scope).
- The fraud rate, episode shape, and delay distributions are config and constants, not
  research-calibrated values; the ADR records their provenance (PaySim paper for shape,
  Kaggle dataset description for the fraud scenario) so future tuning starts from cited
  baselines.
