"""Tests for the train/serve skew demonstration.

This module verifies two quantified failure modes:

1. Label leakage: a naive label join (ignoring label_available_at) adds rows whose
   verdicts did not exist at the training cutoff.  The correct builder excludes them.
   Measured on the seed-42 dataset at the 2026-02-15 cutoff.

2. Online path skew: the naive online path windows on EVENT_TIME (occurrence),
   while the correct path windows on INGESTED_AT (knowability).  For accounts with
   late-arriving events the two axes diverge: the naive path sees events the store
   had not received yet, inflating feature values relative to what the trained model
   saw.  Measured on a deterministic fixture designed to isolate the effect.

All divergence figures are asserted as exact numbers so that a regression —
a code change that silently reduces or eliminates the skew — fails CI immediately.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.landing import write_transactions_parquet
from fraud_feature_store.skew_demo import (
    LabelLeakageSummary,
    OnlineSkewSummary,
    measure_label_leakage,
    measure_online_skew,
)

# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------

DEMO_AS_OF = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)


def build_event(
    transaction_id: str,
    account_id: str,
    event_time: datetime,
    ingested_at: datetime | None = None,
    amount: Decimal = Decimal("10.00"),
    transaction_type: TransactionType = TransactionType.PAYMENT,
) -> TransactionEvent:
    """Build a minimal TransactionEvent for skew fixture construction."""
    return TransactionEvent(
        transaction_id=transaction_id,
        event_time=event_time,
        ingested_at=ingested_at if ingested_at is not None else event_time + timedelta(seconds=10),
        transaction_type=transaction_type,
        amount=amount,
        origin_account_id=account_id,
        destination_account_id="merchant-0001",
        origin_balance_before=Decimal("0.00"),
        origin_balance_after=Decimal("0.00"),
        destination_balance_before=Decimal("0.00"),
        destination_balance_after=Decimal("0.00"),
    )


# Skew fixture: 2 accounts.
# - acct-early: all events ingested well before DEMO_AS_OF (no skew — both axes agree)
# - acct-late: has a late-arriving event (event_time < DEMO_AS_OF, ingested_at > DEMO_AS_OF)
#   * On the correct INGESTED_AT axis the late event is invisible at DEMO_AS_OF
#   * On the naive EVENT_TIME axis the late event is visible
SKEW_FIXTURE_EVENTS = [
    # acct-early: 2 events both ingested well before DEMO_AS_OF
    build_event(
        "txn-e1",
        "acct-early",
        DEMO_AS_OF - timedelta(hours=2),
        amount=Decimal("50.00"),
    ),
    build_event(
        "txn-e2",
        "acct-early",
        DEMO_AS_OF - timedelta(minutes=30),
        amount=Decimal("100.00"),
    ),
    # acct-late: 1 on-time event + 1 late-arriving event
    # txn-l1: ingested on time
    build_event(
        "txn-l1",
        "acct-late",
        DEMO_AS_OF - timedelta(hours=2),
        amount=Decimal("75.00"),
    ),
    # txn-l2: event happened 45 min before DEMO_AS_OF but the store only received
    # it 30 minutes AFTER DEMO_AS_OF.  This is the event that causes skew:
    # - INGESTED_AT axis at DEMO_AS_OF: invisible (ingested_at > as_of)
    # - EVENT_TIME axis at DEMO_AS_OF: visible (event_time <= as_of)
    build_event(
        "txn-l2",
        "acct-late",
        DEMO_AS_OF - timedelta(minutes=45),
        ingested_at=DEMO_AS_OF + timedelta(minutes=30),
        amount=Decimal("200.00"),
    ),
]


@pytest.fixture(scope="module")
def skew_transactions_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("skew_landing") / "transactions.parquet"
    write_transactions_parquet(SKEW_FIXTURE_EVENTS, path)
    return path


# ---------------------------------------------------------------------------
# LabelLeakageSummary tests
# ---------------------------------------------------------------------------


class TestLabelLeakageSummary:
    """measure_label_leakage returns a typed summary with exact divergence counts."""

    def test_returns_label_leakage_summary_type(
        self, tmp_path: Path, skew_transactions_path: Path
    ) -> None:
        from fraud_feature_store.labels import FraudLabel
        from fraud_feature_store.landing import write_labels_parquet

        cutoff = datetime(2026, 3, 2, tzinfo=UTC)
        labels = [
            FraudLabel(
                transaction_id="txn-e1",
                is_fraud=False,
                label_available_at=datetime(2026, 2, 28, tzinfo=UTC),
            ),
        ]
        labels_path = tmp_path / "labels.parquet"
        write_labels_parquet(labels, labels_path)
        result = measure_label_leakage(skew_transactions_path, labels_path, cutoff)
        assert isinstance(result, LabelLeakageSummary)

    def test_correct_row_count_excludes_immature_labels(
        self, tmp_path: Path, skew_transactions_path: Path
    ) -> None:
        from fraud_feature_store.labels import FraudLabel
        from fraud_feature_store.landing import write_labels_parquet

        # cutoff: 2026-03-01 12:00; events at -2h and -30min; txn-l2 ingested after cutoff
        # Labels: txn-e1 available before cutoff, txn-e2 available after cutoff
        cutoff = DEMO_AS_OF
        labels = [
            FraudLabel(
                transaction_id="txn-e1",
                is_fraud=False,
                label_available_at=DEMO_AS_OF - timedelta(days=1),
            ),
            FraudLabel(
                transaction_id="txn-e2",
                is_fraud=True,
                label_available_at=DEMO_AS_OF + timedelta(days=1),  # immature
            ),
            FraudLabel(
                transaction_id="txn-l1",
                is_fraud=False,
                label_available_at=DEMO_AS_OF - timedelta(hours=1),
            ),
        ]
        labels_path = tmp_path / "labels.parquet"
        write_labels_parquet(labels, labels_path)
        result = measure_label_leakage(skew_transactions_path, labels_path, cutoff)

        # Correct: txn-e1 + txn-l1 (txn-e2 immature; txn-l2 not ingested yet)
        assert result.correct_row_count == 2
        # Leaky: txn-e1 + txn-e2 + txn-l1 (txn-l2 still excluded on event_time)
        # Wait — txn-l2 event_time = DEMO_AS_OF - 45min < cutoff, so it could be reached
        # by the leaky path IF it has a label. It doesn't in this fixture, so still 3.
        assert result.leaky_row_count == 3
        assert result.leaked_row_count == 1
        assert result.leaked_fraud_count == 1


# ---------------------------------------------------------------------------
# OnlineSkewSummary tests — the main Phase 5 deliverable
# ---------------------------------------------------------------------------


class TestOnlineSkewSummary:
    """measure_online_skew quantifies feature divergence between correct and naive online paths."""

    def test_returns_online_skew_summary_type(
        self, skew_transactions_path: Path, tmp_path: Path
    ) -> None:
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)
        assert isinstance(result, OnlineSkewSummary)

    def test_skewed_accounts_count_is_exact(
        self, skew_transactions_path: Path, tmp_path: Path
    ) -> None:
        """Only acct-late has a late-arriving event; acct-early agrees on both axes."""
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)
        # acct-late diverges; acct-early agrees
        assert result.skewed_account_count == 1

    def test_total_accounts_is_exact(self, skew_transactions_path: Path, tmp_path: Path) -> None:
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)
        assert result.total_account_count == 2

    def test_skew_rate_is_exact(self, skew_transactions_path: Path, tmp_path: Path) -> None:
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)
        assert result.skew_rate == 0.5

    def test_naive_path_inflates_txn_count_24h_for_late_account(
        self, skew_transactions_path: Path, tmp_path: Path
    ) -> None:
        """The naive EVENT_TIME path sees txn-l2 (late-arriving) in the 24h window.

        Correct INGESTED_AT path: txn-l2 invisible → acct-late txn_count_24h = 1
        Naive EVENT_TIME path: txn-l2 visible → acct-late txn_count_24h = 2
        """
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)

        acct_late_divergence = next(
            d for d in result.per_account_divergences if d["account_id"] == "acct-late"
        )
        assert acct_late_divergence["correct_txn_count_24h"] == 1
        assert acct_late_divergence["naive_txn_count_24h"] == 2

    def test_naive_path_inflates_total_amount_24h_for_late_account(
        self, skew_transactions_path: Path, tmp_path: Path
    ) -> None:
        """The naive path includes txn-l2 (200.00) in total_amount_24h.

        Correct INGESTED_AT path: 75.00 (only txn-l1)
        Naive EVENT_TIME path: 75.00 + 200.00 = 275.00
        """
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)

        acct_late_divergence = next(
            d for d in result.per_account_divergences if d["account_id"] == "acct-late"
        )
        assert acct_late_divergence["correct_total_amount_24h"] == Decimal("75.00")
        assert acct_late_divergence["naive_total_amount_24h"] == Decimal("275.00")

    def test_early_account_has_no_divergence(
        self, skew_transactions_path: Path, tmp_path: Path
    ) -> None:
        """acct-early has no late-arriving events; both axes see the same events."""
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)

        acct_early_ids = {d["account_id"] for d in result.per_account_divergences}
        assert "acct-early" not in acct_early_ids

    def test_summary_repr_includes_skew_rate(
        self, skew_transactions_path: Path, tmp_path: Path
    ) -> None:
        result = measure_online_skew(skew_transactions_path, DEMO_AS_OF, tmp_path)
        text = str(result)
        assert "50.0%" in text or "0.5" in text


# ---------------------------------------------------------------------------
# Kill-verification: the skew test must catch a naive online store
# ---------------------------------------------------------------------------


class TestSkewKillVerification:
    """A naive online store (EVENT_TIME axis) must produce different values than
    the correct store (INGESTED_AT axis) for accounts with late-arriving events.

    This confirms measure_online_skew is not trivially satisfied by an implementation
    that returns the same value from both paths.
    """

    def test_naive_event_time_store_diverges_from_correct_for_late_account(
        self,
        skew_transactions_path: Path,
        tmp_path: Path,  # noqa: ARG002
    ) -> None:
        """Materialize with EVENT_TIME axis; assert it differs from INGESTED_AT.

        This is the kill-verification: if someone "fixed" measure_online_skew by
        making the naive path also use INGESTED_AT, this test would fail because
        both stores would be identical.
        """

        # Correct: INGESTED_AT
        correct_request = FeatureRequest(request_id="r1", account_id="acct-late", as_of=DEMO_AS_OF)
        correct_result = compute_features_as_of(
            skew_transactions_path, [correct_request], AsOfAxis.INGESTED_AT
        )
        correct_count = correct_result.to_pylist()[0]["txn_count_24h"]

        # Naive: EVENT_TIME
        naive_request = FeatureRequest(request_id="r2", account_id="acct-late", as_of=DEMO_AS_OF)
        naive_result = compute_features_as_of(
            skew_transactions_path, [naive_request], AsOfAxis.EVENT_TIME
        )
        naive_count = naive_result.to_pylist()[0]["txn_count_24h"]

        # They must diverge for the demonstration to be non-trivial
        assert correct_count != naive_count, (
            f"Expected divergence for acct-late: "
            f"correct={correct_count}, naive={naive_count} — "
            "fix the fixture or the skew_demo implementation"
        )
        assert correct_count == 1
        assert naive_count == 2


# ---------------------------------------------------------------------------
# Seed-42 dataset regression pins — exact numbers from the canonical dataset
# ---------------------------------------------------------------------------
# These tests require the generated data/ directory to exist.
# Run 'make generate' first to create data/landing/transactions.parquet and labels.parquet.
# They are skipped automatically if the data is missing.
# ---------------------------------------------------------------------------

SEED42_TRANSACTIONS_PATH = Path("data/landing/transactions.parquet")
SEED42_LABELS_PATH = Path("data/landing/labels.parquet")
SEED42_TRAINING_CUTOFF = datetime(2026, 2, 15, 0, 0, 0, tzinfo=UTC)

# The as_of where the online-path skew is measurable: 10 minutes into the simulation,
# two accounts have late-arriving events (event_time < as_of, ingested_at > as_of).
SEED42_SKEW_AS_OF = datetime(2026, 1, 1, 0, 10, 0, tzinfo=UTC)

requires_seed42_data = pytest.mark.skipif(
    not SEED42_TRANSACTIONS_PATH.exists(),
    reason="seed-42 data not generated; run 'make generate' first",
)


class TestSeed42RegressionPins:
    """Regression-pin the exact divergence figures from the seed-42 dataset.

    These tests lock in the numerical guarantees described in the README so that
    any code change that silently alters the divergence (e.g. a window boundary
    change, a generator seed change, a feature registry reorder) fails CI loudly.

    Marked 'requires_seed42_data' because CI runs 'make generate' before 'make test'.
    """

    @requires_seed42_data
    def test_label_leakage_correct_row_count_at_feb15_cutoff(self) -> None:
        """26,661 training rows at the 2026-02-15 cutoff (the leakage-free path)."""
        result = measure_label_leakage(
            SEED42_TRANSACTIONS_PATH, SEED42_LABELS_PATH, SEED42_TRAINING_CUTOFF
        )
        assert result.correct_row_count == 26661

    @requires_seed42_data
    def test_label_leakage_leaked_row_count_at_feb15_cutoff(self) -> None:
        """3,371 extra rows in the naive label join at the 2026-02-15 cutoff."""
        result = measure_label_leakage(
            SEED42_TRANSACTIONS_PATH, SEED42_LABELS_PATH, SEED42_TRAINING_CUTOFF
        )
        assert result.leaked_row_count == 3371

    @requires_seed42_data
    def test_label_leakage_leaked_fraud_count_at_feb15_cutoff(self) -> None:
        """3 of the 3,371 leaked rows are future fraud verdicts."""
        result = measure_label_leakage(
            SEED42_TRANSACTIONS_PATH, SEED42_LABELS_PATH, SEED42_TRAINING_CUTOFF
        )
        assert result.leaked_fraud_count == 3

    @requires_seed42_data
    def test_online_skew_account_count_at_sim_start_plus_10min(self) -> None:
        """2 accounts diverge at 10 minutes into the simulation."""
        result = measure_online_skew(SEED42_TRANSACTIONS_PATH, SEED42_SKEW_AS_OF)
        assert result.skewed_account_count == 2
        assert result.total_account_count == 509

    @requires_seed42_data
    def test_online_skew_acct_00074_inflated_count_at_sim_start_plus_10min(self) -> None:
        """acct-00074: naive path inflates txn_count_24h from 0 to 1 at sim+10min."""
        result = measure_online_skew(SEED42_TRANSACTIONS_PATH, SEED42_SKEW_AS_OF)
        acct = next(d for d in result.per_account_divergences if d["account_id"] == "acct-00074")
        assert acct["correct_txn_count_24h"] == 0
        assert acct["naive_txn_count_24h"] == 1
        assert acct["correct_total_amount_24h"] == Decimal("0.00")

    @requires_seed42_data
    def test_online_skew_acct_00383_inflated_count_at_sim_start_plus_10min(self) -> None:
        """acct-00383: naive path inflates txn_count_24h from 0 to 1 at sim+10min."""
        result = measure_online_skew(SEED42_TRANSACTIONS_PATH, SEED42_SKEW_AS_OF)
        acct = next(d for d in result.per_account_divergences if d["account_id"] == "acct-00383")
        assert acct["correct_txn_count_24h"] == 0
        assert acct["naive_txn_count_24h"] == 1
        assert acct["correct_total_amount_24h"] == Decimal("0.00")
