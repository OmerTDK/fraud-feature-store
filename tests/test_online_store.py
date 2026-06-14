"""Tests for the online store — materialization, upsert, and keyed lookup."""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.landing import write_transactions_parquet
from fraud_feature_store.online_store import (
    OnlineStore,
    lookup,
    materialize,
    upsert,
)

AS_OF = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
INGESTION_LAG = timedelta(seconds=10)


def build_event(
    transaction_id: str,
    account_id: str,
    event_time: datetime,
    ingested_at: datetime | None = None,
    **overrides: object,
) -> TransactionEvent:
    parameters: dict[str, object] = {
        "transaction_id": transaction_id,
        "event_time": event_time,
        "ingested_at": ingested_at if ingested_at is not None else event_time + INGESTION_LAG,
        "transaction_type": TransactionType.PAYMENT,
        "amount": Decimal("10.00"),
        "origin_account_id": account_id,
        "destination_account_id": "merchant-0001",
        "origin_balance_before": Decimal("0.00"),
        "origin_balance_after": Decimal("0.00"),
        "destination_balance_before": Decimal("0.00"),
        "destination_balance_after": Decimal("0.00"),
    }
    parameters.update(overrides)
    return TransactionEvent(**parameters)


FIXTURE_EVENTS = [
    build_event(
        "txn-a1",
        "acct-a",
        AS_OF - timedelta(minutes=30),
        transaction_type=TransactionType.CASH_OUT,
        amount=Decimal("100.00"),
        origin_balance_before=Decimal("1000.00"),
        origin_balance_after=Decimal("900.00"),
    ),
    build_event(
        "txn-a2",
        "acct-a",
        AS_OF - timedelta(hours=2),
        amount=Decimal("50.00"),
        origin_balance_before=Decimal("1050.00"),
        origin_balance_after=Decimal("1000.00"),
    ),
    build_event(
        "txn-a3",
        "acct-a",
        AS_OF - timedelta(days=3),
        transaction_type=TransactionType.TRANSFER,
        amount=Decimal("200.00"),
        destination_account_id="acct-x",
    ),
    build_event("txn-b1", "acct-b", AS_OF - timedelta(hours=1)),
]


@pytest.fixture
def transactions_path(tmp_path: Path) -> Path:
    path = tmp_path / "transactions.parquet"
    write_transactions_parquet(FIXTURE_EVENTS, path)
    return path


@pytest.fixture
def store_path(tmp_path: Path) -> Path:
    return tmp_path / "online_store.duckdb"


class TestMaterialize:
    """The online store is populated by materializing current feature values."""

    def test_materialize_creates_a_duckdb_file(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        assert store_path.exists()

    def test_materialize_one_row_per_account(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        row_count = store.account_count()
        assert row_count == 2  # acct-a and acct-b

    def test_materialize_stores_feature_values(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        row = store.get_raw_row("acct-a")
        assert row is not None
        assert row["txn_count_1h"] == 1
        assert row["txn_count_24h"] == 2
        assert row["txn_count_7d"] == 3

    def test_materialize_stores_the_materialization_timestamp(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        materialized_at = store.materialized_at()
        assert materialized_at == AS_OF

    def test_materialize_records_decimal_amounts_exactly(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        row = store.get_raw_row("acct-a")
        assert row is not None
        assert row["total_amount_1h"] == Decimal("100.00")
        assert row["total_amount_24h"] == Decimal("150.00")

    def test_materialize_rejects_naive_as_of(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            materialize(transactions_path, store_path, as_of=datetime(2026, 3, 1, 12, 0, 0))

    def test_materialize_is_idempotent(self, transactions_path: Path, store_path: Path) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        assert store.account_count() == 2
        # Feature values must be stable after a second materialize, not accumulated.
        row = store.get_raw_row("acct-a")
        assert row is not None
        assert row["txn_count_1h"] == 1
        assert row["total_amount_1h"] == Decimal("100.00")


class TestUpsert:
    """New transactions incrementally refresh the online store."""

    def test_upsert_with_new_transactions_updates_feature_values(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        new_events = [
            build_event(
                "txn-a-new",
                "acct-a",
                AS_OF + timedelta(minutes=5),
                amount=Decimal("25.00"),
            ),
        ]
        new_as_of = AS_OF + timedelta(minutes=10)
        extended_path = transactions_path.parent / "transactions_extended.parquet"
        write_transactions_parquet(FIXTURE_EVENTS + new_events, extended_path)

        upsert(extended_path, store_path, as_of=new_as_of)

        store = OnlineStore(store_path)
        row = store.get_raw_row("acct-a")
        assert row is not None
        # New transaction is within the 1h window
        assert row["txn_count_1h"] == 2

    def test_upsert_adds_a_new_account(self, transactions_path: Path, store_path: Path) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        new_events = [
            build_event(
                "txn-c1",
                "acct-c",
                AS_OF + timedelta(minutes=5),
                amount=Decimal("30.00"),
            ),
        ]
        new_as_of = AS_OF + timedelta(minutes=10)
        extended_path = transactions_path.parent / "transactions_c.parquet"
        write_transactions_parquet(FIXTURE_EVENTS + new_events, extended_path)

        upsert(extended_path, store_path, as_of=new_as_of)

        store = OnlineStore(store_path)
        assert store.account_count() == 3

    def test_upsert_advances_the_materialization_timestamp(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        new_as_of = AS_OF + timedelta(hours=1)

        upsert(transactions_path, store_path, as_of=new_as_of)

        store = OnlineStore(store_path)
        assert store.materialized_at() == new_as_of

    def test_upsert_rejects_naive_as_of(self, transactions_path: Path, store_path: Path) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        with pytest.raises(ValueError, match="timezone-aware"):
            upsert(transactions_path, store_path, as_of=datetime(2026, 3, 1, 13, 0, 0))


class TestLookup:
    """The online lookup returns the current feature vector for an account."""

    def test_lookup_returns_a_feature_vector_for_a_known_account(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        result = lookup("acct-a", store_path)

        assert result is not None
        assert result["account_id"] == "acct-a"
        assert "txn_count_1h" in result
        assert "txn_count_24h" in result
        assert "txn_count_7d" in result
        assert "total_amount_1h" in result
        assert "seconds_since_last_transaction" in result

    def test_lookup_returns_none_for_an_unknown_account(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        result = lookup("acct-z", store_path)

        assert result is None

    def test_lookup_returns_exact_decimal_values(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        result = lookup("acct-a", store_path)

        assert result is not None
        assert result["total_amount_1h"] == Decimal("100.00")
        assert result["total_amount_24h"] == Decimal("150.00")

    def test_lookup_includes_materialized_at(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        result = lookup("acct-a", store_path)

        assert result is not None
        assert result["materialized_at"] == AS_OF

    def test_lookup_is_a_keyed_read_not_a_full_scan(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        """Lookup must return instantly; this is a structural test, not a timing test.
        It verifies that the online store is keyed on account_id so queries are O(1),
        not O(accounts)."""
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        assert store.is_indexed_on_account_id()


class TestOnlineStoreModule:
    """Module-level convenience functions — top-level API."""

    def test_lookup_convenience_function_uses_top_level_api(
        self, transactions_path: Path, store_path: Path
    ) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)

        result = lookup("acct-b", store_path)

        assert result is not None
        assert result["account_id"] == "acct-b"
        assert result["txn_count_24h"] == 1

    def test_online_store_schema_is_pinned(self, transactions_path: Path, store_path: Path) -> None:
        materialize(transactions_path, store_path, as_of=AS_OF)
        store = OnlineStore(store_path)

        schema = store.feature_schema()
        assert "account_id" in schema
        assert "materialized_at" in schema
        assert "txn_count_1h" in schema
        assert "txn_count_24h" in schema
        assert "txn_count_7d" in schema
        assert "total_amount_1h" in schema
        assert "total_amount_24h" in schema
        assert "total_amount_7d" in schema
        assert "cash_out_share_24h" in schema
        assert "seconds_since_last_transaction" in schema
        assert "balance_volatility_24h" in schema


def _compute_offline_features(
    transactions_path: Path, account_id: str, as_of: datetime
) -> dict[str, Any]:
    """Helper: compute the same features via the offline engine for a single account."""
    request = FeatureRequest(
        request_id="probe",
        account_id=account_id,
        as_of=as_of,
    )
    frame = compute_features_as_of(transactions_path, [request], AsOfAxis.INGESTED_AT)
    rows = frame.to_pylist()
    assert len(rows) == 1
    row = rows[0]
    return {k: v for k, v in row.items() if k not in ("request_id",)}
