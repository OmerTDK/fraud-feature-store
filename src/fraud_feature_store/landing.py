"""Parquet landing-zone writer for the generated transaction and label streams."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from fraud_feature_store.events import (
    MONETARY_DECIMAL_PLACES,
    MONETARY_MAX_DIGITS,
    TransactionEvent,
)
from fraud_feature_store.generator import GeneratedStream
from fraud_feature_store.labels import FraudLabel

TRANSACTIONS_FILENAME = "transactions.parquet"
LABELS_FILENAME = "labels.parquet"
TIMESTAMP_UNIT = "us"

MONETARY_TYPE = pa.decimal128(MONETARY_MAX_DIGITS, MONETARY_DECIMAL_PLACES)
UTC_TIMESTAMP_TYPE = pa.timestamp(TIMESTAMP_UNIT, tz="UTC")

TRANSACTION_SCHEMA = pa.schema(
    [
        ("transaction_id", pa.string()),
        ("event_time", UTC_TIMESTAMP_TYPE),
        ("ingested_at", UTC_TIMESTAMP_TYPE),
        ("transaction_type", pa.string()),
        ("amount", MONETARY_TYPE),
        ("origin_account_id", pa.string()),
        ("destination_account_id", pa.string()),
        ("origin_balance_before", MONETARY_TYPE),
        ("origin_balance_after", MONETARY_TYPE),
        ("destination_balance_before", MONETARY_TYPE),
        ("destination_balance_after", MONETARY_TYPE),
    ]
)

LABEL_SCHEMA = pa.schema(
    [
        ("transaction_id", pa.string()),
        ("is_fraud", pa.bool_()),
        ("label_available_at", UTC_TIMESTAMP_TYPE),
    ]
)


def write_stream_to_landing(stream: GeneratedStream, landing_dir: Path) -> tuple[Path, Path]:
    """Write both streams as parquet files under the landing directory.

    Args:
        stream: Generated transactions and labels.
        landing_dir: Target directory; created if missing.

    Returns:
        Paths of the written transactions file and labels file, in that order.
    """
    landing_dir.mkdir(parents=True, exist_ok=True)
    transactions_path = landing_dir / TRANSACTIONS_FILENAME
    labels_path = landing_dir / LABELS_FILENAME
    write_transactions_parquet(stream.transactions, transactions_path)
    write_labels_parquet(stream.labels, labels_path)
    return transactions_path, labels_path


def write_transactions_parquet(transactions: list[TransactionEvent], path: Path) -> None:
    """Write transaction events to parquet with the decimal/UTC schema contract."""
    rows = [transaction.model_dump() for transaction in transactions]
    pq.write_table(pa.Table.from_pylist(rows, schema=TRANSACTION_SCHEMA), path)


def write_labels_parquet(labels: list[FraudLabel], path: Path) -> None:
    """Write fraud labels to parquet with the UTC timestamp schema contract."""
    rows = [label.model_dump() for label in labels]
    pq.write_table(pa.Table.from_pylist(rows, schema=LABEL_SCHEMA), path)
