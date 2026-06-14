"""Tests for the leakage-free training-set builder."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.labels import FraudLabel
from fraud_feature_store.landing import write_labels_parquet, write_transactions_parquet
from fraud_feature_store.training import build_leaky_training_set, build_training_set

TRAINING_RUN_CUTOFF = datetime(2026, 4, 1, 0, 0, 0, tzinfo=UTC)
INGESTION_LAG = timedelta(seconds=10)


def build_event(
    transaction_id: str,
    account_id: str,
    event_time: datetime,
    transaction_type: TransactionType = TransactionType.PAYMENT,
    amount: Decimal = Decimal("10.00"),
    ingested_at: datetime | None = None,
) -> TransactionEvent:
    return TransactionEvent(
        transaction_id=transaction_id,
        event_time=event_time,
        ingested_at=ingested_at if ingested_at is not None else event_time + INGESTION_LAG,
        transaction_type=transaction_type,
        amount=amount,
        origin_account_id=account_id,
        destination_account_id="merchant-0001",
        origin_balance_before=Decimal("0.00"),
        origin_balance_after=Decimal("0.00"),
        destination_balance_before=Decimal("0.00"),
        destination_balance_after=Decimal("0.00"),
    )


FIXTURE_TRANSACTIONS = [
    build_event(
        "txn-01",
        "acct-a",
        datetime(2026, 3, 1, 10, 30, tzinfo=UTC),
        transaction_type=TransactionType.CASH_OUT,
        amount=Decimal("100.00"),
    ),
    build_event(
        "txn-02", "acct-a", datetime(2026, 3, 1, 11, 0, tzinfo=UTC), amount=Decimal("50.00")
    ),
    build_event("txn-03", "acct-b", datetime(2026, 3, 1, 11, 30, tzinfo=UTC)),
    build_event(
        "txn-04", "acct-b", datetime(2026, 3, 5, 9, 0, tzinfo=UTC), amount=Decimal("20.00")
    ),
    build_event("txn-05", "acct-a", datetime(2026, 4, 2, 8, 0, tzinfo=UTC)),
    build_event(
        "txn-06",
        "acct-c",
        datetime(2026, 3, 20, 12, 0, tzinfo=UTC),
        ingested_at=datetime(2026, 4, 10, 12, 0, tzinfo=UTC),
    ),
    build_event("txn-07", "acct-d", datetime(2026, 3, 15, 10, 0, tzinfo=UTC)),
    build_event("txn-08", "acct-e", TRAINING_RUN_CUTOFF, ingested_at=TRAINING_RUN_CUTOFF),
]

FIXTURE_LABELS = [
    FraudLabel(
        transaction_id="txn-01",
        is_fraud=True,
        label_available_at=datetime(2026, 3, 10, tzinfo=UTC),
    ),
    FraudLabel(
        transaction_id="txn-02",
        is_fraud=False,
        label_available_at=datetime(2026, 3, 20, tzinfo=UTC),
    ),
    FraudLabel(
        transaction_id="txn-03",
        is_fraud=True,
        label_available_at=datetime(2026, 4, 15, tzinfo=UTC),
    ),
    FraudLabel(
        transaction_id="txn-04",
        is_fraud=False,
        label_available_at=datetime(2026, 3, 25, tzinfo=UTC),
    ),
    FraudLabel(
        transaction_id="txn-05",
        is_fraud=False,
        label_available_at=datetime(2026, 4, 20, tzinfo=UTC),
    ),
    FraudLabel(
        transaction_id="txn-06",
        is_fraud=True,
        label_available_at=datetime(2026, 3, 25, tzinfo=UTC),
    ),
    FraudLabel(
        transaction_id="txn-07",
        is_fraud=False,
        label_available_at=TRAINING_RUN_CUTOFF,
    ),
    FraudLabel(
        transaction_id="txn-08",
        is_fraud=False,
        label_available_at=TRAINING_RUN_CUTOFF,
    ),
]


@pytest.fixture(scope="module")
def landing_paths(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    landing_dir = tmp_path_factory.mktemp("landing")
    transactions_path = landing_dir / "transactions.parquet"
    labels_path = landing_dir / "labels.parquet"
    write_transactions_parquet(FIXTURE_TRANSACTIONS, transactions_path)
    write_labels_parquet(FIXTURE_LABELS, labels_path)
    return transactions_path, labels_path


def build_rows_by_transaction_id(landing_paths: tuple[Path, Path]) -> dict[str, dict[str, Any]]:
    transactions_path, labels_path = landing_paths
    frame = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)
    return {row["transaction_id"]: row for row in frame.to_pylist()}


def test_frame_contains_only_transactions_with_knowable_labels(
    landing_paths: tuple[Path, Path],
) -> None:
    rows = build_rows_by_transaction_id(landing_paths)

    assert sorted(rows) == ["txn-01", "txn-02", "txn-04", "txn-07", "txn-08"]


def test_a_label_available_exactly_at_the_cutoff_is_included(
    landing_paths: tuple[Path, Path],
) -> None:
    rows = build_rows_by_transaction_id(landing_paths)

    assert "txn-07" in rows


def test_a_transaction_at_exactly_the_cutoff_is_included(
    landing_paths: tuple[Path, Path],
) -> None:
    rows = build_rows_by_transaction_id(landing_paths)

    assert "txn-08" in rows


def test_labels_match_their_transactions(landing_paths: tuple[Path, Path]) -> None:
    rows = build_rows_by_transaction_id(landing_paths)

    assert rows["txn-01"]["is_fraud"] is True
    assert rows["txn-02"]["is_fraud"] is False
    assert rows["txn-04"]["is_fraud"] is False


def test_features_are_computed_as_of_each_transactions_event_time(
    landing_paths: tuple[Path, Path],
) -> None:
    rows = build_rows_by_transaction_id(landing_paths)

    assert rows["txn-02"]["txn_count_1h"] == 1
    assert rows["txn-02"]["total_amount_24h"] == Decimal("100.00")
    assert rows["txn-02"]["seconds_since_last_transaction"] == 1800.0
    assert rows["txn-04"]["txn_count_24h"] == 0
    assert rows["txn-04"]["txn_count_7d"] == 1
    assert rows["txn-04"]["seconds_since_last_transaction"] == 336600.0


def test_a_training_row_never_sees_its_own_transaction(landing_paths: tuple[Path, Path]) -> None:
    rows = build_rows_by_transaction_id(landing_paths)

    assert rows["txn-01"]["txn_count_24h"] == 0
    assert rows["txn-01"]["total_amount_24h"] == Decimal("0.00")
    assert rows["txn-01"]["seconds_since_last_transaction"] is None


def test_naive_label_join_yields_a_measurably_different_frame(
    landing_paths: tuple[Path, Path],
) -> None:
    transactions_path, labels_path = landing_paths

    correct = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)
    leaky = build_leaky_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)

    correct_ids = set(correct.column("transaction_id").to_pylist())
    leaky_ids = set(leaky.column("transaction_id").to_pylist())
    leaked_ids = leaky_ids - correct_ids

    assert correct.num_rows == 5
    assert leaky.num_rows == 6
    assert leaked_ids == {"txn-03"}

    leaked_row = next(row for row in leaky.to_pylist() if row["transaction_id"] == "txn-03")
    assert leaked_row["is_fraud"] is True
    assert leaked_row["label_available_at"] > TRAINING_RUN_CUTOFF


def test_frames_agree_exactly_on_rows_with_knowable_labels(
    landing_paths: tuple[Path, Path],
) -> None:
    transactions_path, labels_path = landing_paths

    correct = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)
    leaky = build_leaky_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)

    correct_rows = correct.to_pylist()
    leaky_rows_by_id = {row["transaction_id"]: row for row in leaky.to_pylist()}

    assert all(row == leaky_rows_by_id[row["transaction_id"]] for row in correct_rows)


def test_transactions_after_the_cutoff_never_enter_either_frame(
    landing_paths: tuple[Path, Path],
) -> None:
    transactions_path, labels_path = landing_paths

    correct = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)
    leaky = build_leaky_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)

    assert "txn-05" not in correct.column("transaction_id").to_pylist()
    assert "txn-05" not in leaky.column("transaction_id").to_pylist()


def test_a_transaction_not_yet_ingested_at_the_cutoff_never_enters_either_frame(
    landing_paths: tuple[Path, Path],
) -> None:
    transactions_path, labels_path = landing_paths

    correct = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)
    leaky = build_leaky_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)

    assert "txn-06" not in correct.column("transaction_id").to_pylist()
    assert "txn-06" not in leaky.column("transaction_id").to_pylist()


def test_rejects_naive_cutoff(landing_paths: tuple[Path, Path]) -> None:
    transactions_path, labels_path = landing_paths
    naive_cutoff = datetime(2026, 4, 1)

    with pytest.raises(ValueError, match="timezone-aware"):
        build_training_set(transactions_path, labels_path, naive_cutoff)
    with pytest.raises(ValueError, match="timezone-aware"):
        build_leaky_training_set(transactions_path, labels_path, naive_cutoff)


def test_builder_is_deterministic(landing_paths: tuple[Path, Path]) -> None:
    transactions_path, labels_path = landing_paths

    first_frame = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)
    second_frame = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)

    assert first_frame.equals(second_frame)


def test_training_frame_schema_is_pinned(landing_paths: tuple[Path, Path]) -> None:
    transactions_path, labels_path = landing_paths

    frame = build_training_set(transactions_path, labels_path, TRAINING_RUN_CUTOFF)

    schema_by_name = {field.name: str(field.type) for field in frame.schema}

    assert schema_by_name == {
        "transaction_id": "string",
        "account_id": "string",
        "event_time": "timestamp[us, tz=UTC]",
        "txn_count_1h": "int64",
        "txn_count_24h": "int64",
        "txn_count_7d": "int64",
        "total_amount_1h": "decimal128(18, 2)",
        "total_amount_24h": "decimal128(18, 2)",
        "total_amount_7d": "decimal128(18, 2)",
        "cash_out_share_24h": "double",
        "seconds_since_last_transaction": "double",
        "balance_volatility_24h": "double",
        "distinct_destinations_24h": "int64",
        "is_first_transaction": "int64",
        "is_fraud": "bool",
        "label_available_at": "timestamp[us, tz=UTC]",
    }
