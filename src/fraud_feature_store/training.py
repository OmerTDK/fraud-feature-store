"""Leakage-free training-set builder — features as of event time, labels gated by availability."""

from datetime import datetime
from pathlib import Path

import duckdb
import pyarrow as pa

from fraud_feature_store.engine import (
    SET_SESSION_TIMEZONE_UTC,
    AsOfAxis,
    FeatureRequest,
    compute_features_as_of,
)

LABELED_TRANSACTIONS_QUERY = """
SELECT
    transactions.transaction_id,
    transactions.origin_account_id AS account_id,
    transactions.event_time,
    labels.is_fraud,
    labels.label_available_at
FROM transactions
INNER JOIN labels
    ON labels.transaction_id = transactions.transaction_id
WHERE transactions.event_time <= $training_run_cutoff
    AND transactions.ingested_at <= $training_run_cutoff
{label_availability_filter}
ORDER BY transactions.transaction_id
"""

LABEL_AVAILABILITY_FILTER = "AND labels.label_available_at <= $training_run_cutoff"


def build_training_set(
    transactions_path: Path,
    labels_path: Path,
    training_run_cutoff: datetime,
) -> pa.Table:
    """Build the leakage-free training frame for one training run.

    A transaction becomes a training row only when the store could have
    enumerated it at the training-run cutoff (``event_time <= cutoff`` and
    ``ingested_at <= cutoff``) and its fraud verdict was knowable then
    (``label_available_at <= cutoff``); immature transactions are excluded
    rather than labeled early. Features are computed as of each transaction's
    ``event_time`` on the knowability axis: a row sees only events ingested by
    its own event time, which excludes its own transaction whenever its
    ingestion lag is positive (an event ingested at exactly its event time is
    knowable, per the engine's inclusive visibility boundary).

    Args:
        transactions_path: Landing-zone transactions parquet file.
        labels_path: Landing-zone labels parquet file.
        training_run_cutoff: Timezone-aware wall-clock time of the training
            run; transaction event time, transaction ingestion time, and label
            availability are all bounded by it.

    Returns:
        One row per labeled transaction, ordered by ``transaction_id``.

    Raises:
        ValueError: If the cutoff is timezone-naive.
    """
    return _build_frame(
        transactions_path, labels_path, training_run_cutoff, should_enforce_label_availability=True
    )


def build_leaky_training_set(
    transactions_path: Path,
    labels_path: Path,
    training_run_cutoff: datetime,
) -> pa.Table:
    """Build the deliberately leaky counter-example frame. Never train on this.

    Identical to :func:`build_training_set` except for one predicate: labels
    are joined by ``transaction_id`` alone, ignoring ``label_available_at``.
    This is the classic backtesting bug — the full label history sits in one
    file, so the join happily attaches verdicts that did not exist at the
    cutoff. The function exists so the leakage is measurable: the leakage
    tests and the skew demonstration diff this frame against the correct one.
    """
    return _build_frame(
        transactions_path, labels_path, training_run_cutoff, should_enforce_label_availability=False
    )


def _build_frame(
    transactions_path: Path,
    labels_path: Path,
    training_run_cutoff: datetime,
    should_enforce_label_availability: bool,
) -> pa.Table:
    if training_run_cutoff.tzinfo is None:
        raise ValueError(
            f"training_run_cutoff must be timezone-aware, got naive {training_run_cutoff}"
        )
    labeled_transactions = _query_labeled_transactions(
        transactions_path, labels_path, training_run_cutoff, should_enforce_label_availability
    )
    features = compute_features_as_of(
        transactions_path,
        _build_feature_requests(labeled_transactions),
        AsOfAxis.INGESTED_AT,
    )
    return _assemble_training_frame(features, labeled_transactions)


def _query_labeled_transactions(
    transactions_path: Path,
    labels_path: Path,
    training_run_cutoff: datetime,
    should_enforce_label_availability: bool,
) -> pa.Table:
    availability_filter = LABEL_AVAILABILITY_FILTER if should_enforce_label_availability else ""
    query = LABELED_TRANSACTIONS_QUERY.format(label_availability_filter=availability_filter)
    with duckdb.connect() as connection:
        connection.execute(SET_SESSION_TIMEZONE_UTC)
        connection.read_parquet(str(transactions_path)).create_view("transactions")
        connection.read_parquet(str(labels_path)).create_view("labels")
        return connection.execute(
            query, {"training_run_cutoff": training_run_cutoff}
        ).to_arrow_table()


def _build_feature_requests(labeled_transactions: pa.Table) -> list[FeatureRequest]:
    return [
        FeatureRequest(
            request_id=row["transaction_id"],
            account_id=row["account_id"],
            as_of=row["event_time"],
        )
        for row in labeled_transactions.to_pylist()
    ]


def _assemble_training_frame(features: pa.Table, labeled_transactions: pa.Table) -> pa.Table:
    feature_ids = features.column("request_id").to_pylist()
    label_ids = labeled_transactions.column("transaction_id").to_pylist()
    if feature_ids != label_ids:
        raise ValueError(
            f"feature rows and label rows are misaligned: "
            f"{len(feature_ids)} feature rows vs {len(label_ids)} label rows"
        )
    feature_value_names = [
        name for name in features.column_names if name not in ("request_id", "account_id", "as_of")
    ]
    columns: dict[str, pa.ChunkedArray] = {
        "transaction_id": features.column("request_id"),
        "account_id": features.column("account_id"),
        "event_time": features.column("as_of"),
    }
    for name in feature_value_names:
        columns[name] = features.column(name)
    columns["is_fraud"] = labeled_transactions.column("is_fraud")
    columns["label_available_at"] = labeled_transactions.column("label_available_at")
    return pa.table(columns)
