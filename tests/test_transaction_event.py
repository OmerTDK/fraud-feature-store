"""Validation tests for the canonical transaction-event schema."""

from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fraud_feature_store.events import TransactionEvent, TransactionType

VALID_EVENT_TIME = datetime(2026, 1, 15, 12, 30, 0, tzinfo=UTC)
VALID_INGESTED_AT = datetime(2026, 1, 15, 12, 30, 5, tzinfo=UTC)


def build_event_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "transaction_id": "txn-0001",
        "event_time": VALID_EVENT_TIME,
        "ingested_at": VALID_INGESTED_AT,
        "transaction_type": "TRANSFER",
        "amount": Decimal("250.00"),
        "origin_account_id": "acct-origin-001",
        "destination_account_id": "acct-dest-001",
        "origin_balance_before": Decimal("1000.00"),
        "origin_balance_after": Decimal("750.00"),
        "destination_balance_before": Decimal("0.00"),
        "destination_balance_after": Decimal("250.00"),
    }
    payload.update(overrides)
    return payload


def test_valid_event_parses() -> None:
    event = TransactionEvent(**build_event_payload())

    assert event.transaction_id == "txn-0001"
    assert event.event_time == VALID_EVENT_TIME
    assert event.ingested_at == VALID_INGESTED_AT
    assert event.transaction_type is TransactionType.TRANSFER
    assert event.amount == Decimal("250.00")
    assert isinstance(event.amount, Decimal)
    assert event.origin_account_id == "acct-origin-001"
    assert event.destination_account_id == "acct-dest-001"
    assert event.origin_balance_before == Decimal("1000.00")
    assert event.origin_balance_after == Decimal("750.00")
    assert event.destination_balance_before == Decimal("0.00")
    assert event.destination_balance_after == Decimal("250.00")


@pytest.mark.parametrize(
    "missing_field",
    [
        "transaction_id",
        "event_time",
        "ingested_at",
        "transaction_type",
        "amount",
        "origin_account_id",
        "destination_account_id",
        "origin_balance_before",
        "origin_balance_after",
        "destination_balance_before",
        "destination_balance_after",
    ],
)
def test_rejects_missing_required_field(missing_field: str) -> None:
    payload = build_event_payload()
    payload.pop(missing_field)

    with pytest.raises(ValidationError, match=missing_field):
        TransactionEvent(**payload)


@pytest.mark.parametrize(
    ("field_name", "bad_value"),
    [
        ("transaction_id", 12345),
        ("event_time", "not-a-timestamp"),
        ("transaction_type", "WIRE"),
        ("amount", "not-a-number"),
        ("origin_account_id", ["acct-origin-001"]),
    ],
)
def test_rejects_bad_types(field_name: str, bad_value: object) -> None:
    with pytest.raises(ValidationError, match=field_name):
        TransactionEvent(**build_event_payload(**{field_name: bad_value}))


@pytest.mark.parametrize(
    "empty_field",
    ["transaction_id", "origin_account_id", "destination_account_id"],
)
def test_rejects_empty_identifier(empty_field: str) -> None:
    with pytest.raises(ValidationError, match=empty_field):
        TransactionEvent(**build_event_payload(**{empty_field: ""}))


def test_rejects_negative_amount() -> None:
    with pytest.raises(ValidationError, match="amount"):
        TransactionEvent(**build_event_payload(amount=Decimal("-250.00")))


def test_rejects_zero_amount() -> None:
    with pytest.raises(ValidationError, match="amount"):
        TransactionEvent(**build_event_payload(amount=Decimal("0.00")))


@pytest.mark.parametrize(
    "balance_field",
    [
        "origin_balance_before",
        "origin_balance_after",
        "destination_balance_before",
        "destination_balance_after",
    ],
)
def test_rejects_negative_balance(balance_field: str) -> None:
    with pytest.raises(ValidationError, match=balance_field):
        TransactionEvent(**build_event_payload(**{balance_field: Decimal("-0.01")}))


MONETARY_FIELDS = [
    "amount",
    "origin_balance_before",
    "origin_balance_after",
    "destination_balance_before",
    "destination_balance_after",
]


@pytest.mark.parametrize("monetary_field", MONETARY_FIELDS)
def test_rejects_more_than_two_decimal_places(monetary_field: str) -> None:
    with pytest.raises(ValidationError, match=monetary_field):
        TransactionEvent(**build_event_payload(**{monetary_field: Decimal("250.001")}))


@pytest.mark.parametrize("monetary_field", MONETARY_FIELDS)
def test_rejects_more_than_eighteen_total_digits(monetary_field: str) -> None:
    nineteen_digit_amount = Decimal("12345678901234567.89")

    with pytest.raises(ValidationError, match=monetary_field):
        TransactionEvent(**build_event_payload(**{monetary_field: nineteen_digit_amount}))


def test_accepts_amount_at_precision_boundary() -> None:
    eighteen_digit_amount = Decimal("9999999999999999.99")

    event = TransactionEvent(
        **build_event_payload(
            amount=eighteen_digit_amount,
            origin_balance_before=eighteen_digit_amount,
        )
    )

    assert event.amount == eighteen_digit_amount
    assert event.origin_balance_before == eighteen_digit_amount


@pytest.mark.parametrize("coarse_amount", [Decimal("250"), Decimal("250.5")])
def test_accepts_amounts_with_fewer_than_two_decimal_places(coarse_amount: Decimal) -> None:
    event = TransactionEvent(**build_event_payload(amount=coarse_amount))

    assert event.amount == coarse_amount


@pytest.mark.parametrize("timestamp_field", ["event_time", "ingested_at"])
def test_rejects_naive_timestamp(timestamp_field: str) -> None:
    naive_timestamp = datetime(2026, 1, 15, 12, 30, 0)

    with pytest.raises(ValidationError, match=timestamp_field):
        TransactionEvent(**build_event_payload(**{timestamp_field: naive_timestamp}))


def test_normalizes_aware_non_utc_timestamps_to_utc() -> None:
    plus_two_offset = timezone(timedelta(hours=2))
    event = TransactionEvent(
        **build_event_payload(
            event_time=datetime(2026, 1, 15, 14, 30, 0, tzinfo=plus_two_offset),
            ingested_at=datetime(2026, 1, 15, 14, 30, 5, tzinfo=plus_two_offset),
        )
    )

    assert event.event_time == VALID_EVENT_TIME
    assert event.event_time.tzinfo == UTC
    assert event.ingested_at == VALID_INGESTED_AT
    assert event.ingested_at.tzinfo == UTC


def test_rejects_ingestion_before_event_time() -> None:
    with pytest.raises(ValidationError, match="ingested_at"):
        TransactionEvent(**build_event_payload(ingested_at=VALID_EVENT_TIME - timedelta(seconds=1)))


def test_allows_ingestion_at_event_time() -> None:
    event = TransactionEvent(**build_event_payload(ingested_at=VALID_EVENT_TIME))

    assert event.ingested_at == event.event_time


def test_allows_late_arriving_ingestion() -> None:
    late_ingested_at = VALID_EVENT_TIME + timedelta(days=3)

    event = TransactionEvent(**build_event_payload(ingested_at=late_ingested_at))

    assert event.ingested_at == late_ingested_at


def test_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="unexpected_field"):
        TransactionEvent(**build_event_payload(unexpected_field="anything"))


def test_event_is_immutable() -> None:
    event = TransactionEvent(**build_event_payload())

    with pytest.raises(ValidationError, match="frozen"):
        event.transaction_id = "txn-0002"  # type: ignore[misc]


def test_json_round_trip_preserves_event() -> None:
    original = TransactionEvent(**build_event_payload())

    restored = TransactionEvent.model_validate_json(original.model_dump_json())

    assert restored == original
