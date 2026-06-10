"""Validation tests for the late-arriving fraud-label schema."""

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from fraud_feature_store.labels import FraudLabel

VALID_LABEL_AVAILABLE_AT = datetime(2026, 1, 22, 9, 0, 0, tzinfo=UTC)


def build_label_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "transaction_id": "txn-0001",
        "is_fraud": False,
        "label_available_at": VALID_LABEL_AVAILABLE_AT,
    }
    payload.update(overrides)
    return payload


def test_valid_label_parses() -> None:
    label = FraudLabel(**build_label_payload(is_fraud=True))

    assert label.transaction_id == "txn-0001"
    assert label.is_fraud is True
    assert label.label_available_at == VALID_LABEL_AVAILABLE_AT


@pytest.mark.parametrize("missing_field", ["transaction_id", "is_fraud", "label_available_at"])
def test_rejects_missing_required_field(missing_field: str) -> None:
    payload = build_label_payload()
    payload.pop(missing_field)

    with pytest.raises(ValidationError, match=missing_field):
        FraudLabel(**payload)


def test_rejects_empty_transaction_id() -> None:
    with pytest.raises(ValidationError, match="transaction_id"):
        FraudLabel(**build_label_payload(transaction_id=""))


def test_rejects_naive_label_available_at() -> None:
    naive_timestamp = datetime(2026, 1, 22, 9, 0, 0)

    with pytest.raises(ValidationError, match="label_available_at"):
        FraudLabel(**build_label_payload(label_available_at=naive_timestamp))


def test_normalizes_aware_non_utc_label_available_at_to_utc() -> None:
    plus_two_offset = timezone(timedelta(hours=2))

    label = FraudLabel(
        **build_label_payload(
            label_available_at=datetime(2026, 1, 22, 11, 0, 0, tzinfo=plus_two_offset)
        )
    )

    assert label.label_available_at == VALID_LABEL_AVAILABLE_AT
    assert label.label_available_at.tzinfo == UTC


def test_rejects_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="unexpected_field"):
        FraudLabel(**build_label_payload(unexpected_field="anything"))


def test_label_is_immutable() -> None:
    label = FraudLabel(**build_label_payload())

    with pytest.raises(ValidationError, match="frozen"):
        label.is_fraud = True  # type: ignore[misc]


def test_json_round_trip_preserves_label() -> None:
    original = FraudLabel(**build_label_payload(is_fraud=True))

    restored = FraudLabel.model_validate_json(original.model_dump_json())

    assert restored == original
