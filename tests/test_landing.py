"""Tests for the parquet landing-zone writer."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from fraud_feature_store.generator import GeneratedStream, GeneratorConfig, generate_stream
from fraud_feature_store.landing import (
    LABELS_FILENAME,
    TRANSACTIONS_FILENAME,
    write_stream_to_landing,
)


def build_config(**overrides: object) -> GeneratorConfig:
    parameters: dict[str, object] = {
        "seed": 42,
        "account_count": 50,
        "simulation_days": 7,
        "transactions_per_account_per_day": 2,
    }
    parameters.update(overrides)
    return GeneratorConfig(**parameters)


@pytest.fixture(scope="module")
def stream() -> GeneratedStream:
    return generate_stream(build_config())


def test_write_creates_both_parquet_files(stream: GeneratedStream, tmp_path: Path) -> None:
    transactions_path, labels_path = write_stream_to_landing(stream, tmp_path / "landing")

    assert transactions_path == tmp_path / "landing" / TRANSACTIONS_FILENAME
    assert labels_path == tmp_path / "landing" / LABELS_FILENAME
    assert transactions_path.is_file()
    assert labels_path.is_file()


def test_transactions_parquet_round_trips_values(stream: GeneratedStream, tmp_path: Path) -> None:
    transactions_path, _ = write_stream_to_landing(stream, tmp_path)

    rows = pq.read_table(transactions_path).to_pylist()

    assert len(rows) == len(stream.transactions)
    first_transaction = stream.transactions[0]
    assert rows[0]["transaction_id"] == first_transaction.transaction_id
    assert rows[0]["transaction_type"] == first_transaction.transaction_type.value
    assert rows[0]["amount"] == first_transaction.amount
    assert rows[0]["event_time"] == first_transaction.event_time
    assert rows[0]["ingested_at"] == first_transaction.ingested_at
    assert rows[0]["origin_balance_after"] == first_transaction.origin_balance_after


def test_labels_parquet_round_trips_values(stream: GeneratedStream, tmp_path: Path) -> None:
    _, labels_path = write_stream_to_landing(stream, tmp_path)

    rows = pq.read_table(labels_path).to_pylist()

    assert len(rows) == len(stream.labels)
    first_label = stream.labels[0]
    assert rows[0]["transaction_id"] == first_label.transaction_id
    assert rows[0]["is_fraud"] == first_label.is_fraud
    assert rows[0]["label_available_at"] == first_label.label_available_at


def test_transactions_schema_enforces_precision_contract(
    stream: GeneratedStream, tmp_path: Path
) -> None:
    transactions_path, labels_path = write_stream_to_landing(stream, tmp_path)

    transactions_schema = pq.read_schema(transactions_path)
    labels_schema = pq.read_schema(labels_path)

    assert str(transactions_schema.field("amount").type) == "decimal128(18, 2)"
    assert str(transactions_schema.field("origin_balance_before").type) == "decimal128(18, 2)"
    assert str(transactions_schema.field("event_time").type) == "timestamp[us, tz=UTC]"
    assert str(transactions_schema.field("ingested_at").type) == "timestamp[us, tz=UTC]"
    assert str(labels_schema.field("label_available_at").type) == "timestamp[us, tz=UTC]"


def test_same_seed_produces_byte_identical_parquet(tmp_path: Path) -> None:
    first_paths = write_stream_to_landing(generate_stream(build_config()), tmp_path / "first")
    second_paths = write_stream_to_landing(generate_stream(build_config()), tmp_path / "second")

    for first_path, second_path in zip(first_paths, second_paths, strict=True):
        assert first_path.read_bytes() == second_path.read_bytes()
