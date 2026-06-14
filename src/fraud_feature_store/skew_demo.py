"""Train/serve skew demonstration — naive vs. correct feature computation, side by side.

This module quantifies two distinct failure modes that the feature store is built to prevent:

1. **Label leakage** (training-time): a naive label join ignores ``label_available_at``
   and attaches any verdict that exists in the label file, even ones that were not yet
   known at the training cutoff.  The correct builder gates every label on
   ``label_available_at <= training_run_cutoff``.  The divergence is the set of rows
   whose fraud verdict did not exist at training time.

2. **Online path skew** (serving-time): the correct online store windows on
   ``ingested_at`` (knowability — what the store had actually received by as_of).
   A naive implementation windows on ``event_time`` (occurrence — every event that
   had happened by as_of, regardless of whether the store had received it).  For
   accounts with late-arriving events the two axes produce different feature values:
   the naive path sees events the trained model never saw, inflating velocity and
   amount features.

Both failure modes are computed via the same :mod:`fraud_feature_store.engine`
machinery so the comparison is apples-to-apples: the only variable is the axis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.training import build_leaky_training_set, build_training_set


@dataclass(frozen=True)
class LabelLeakageSummary:
    """Quantified divergence between the correct and naive training-set builders.

    All counts are exact for the supplied dataset and cutoff.
    """

    correct_row_count: int
    leaky_row_count: int
    leaked_row_count: int
    leaked_fraud_count: int
    cutoff: datetime

    def __str__(self) -> str:
        return (
            f"Label leakage at cutoff {self.cutoff.isoformat()}: "
            f"correct={self.correct_row_count} rows, "
            f"leaky={self.leaky_row_count} rows, "
            f"leaked={self.leaked_row_count} rows "
            f"({self.leaked_fraud_count} future fraud verdicts)"
        )


@dataclass(frozen=True)
class OnlineSkewSummary:
    """Quantified divergence between the correct (INGESTED_AT) and naive (EVENT_TIME) online paths.

    ``per_account_divergences`` contains one entry per account where the two axes
    disagree, with the concrete feature values for both paths.
    """

    total_account_count: int
    skewed_account_count: int
    skew_rate: float
    # Each entry: {"account_id": str, "correct_<feature>": value, "naive_<feature>": value, ...}
    per_account_divergences: list[dict[str, Any]] = field(default_factory=list)

    def __str__(self) -> str:
        return (
            f"Online skew: {self.skewed_account_count}/{self.total_account_count} accounts "
            f"diverge ({self.skew_rate * 100:.1f}%)"
        )


def measure_label_leakage(
    transactions_path: Path,
    labels_path: Path,
    training_run_cutoff: datetime,
) -> LabelLeakageSummary:
    """Compare the correct and leaky training-set builders at a given cutoff.

    Args:
        transactions_path: Landing-zone transactions parquet file.
        labels_path: Landing-zone labels parquet file.
        training_run_cutoff: Timezone-aware cutoff for the training run.

    Returns:
        A summary with exact row counts for both paths and the leaked subset.
    """
    correct = build_training_set(transactions_path, labels_path, training_run_cutoff)
    leaky = build_leaky_training_set(transactions_path, labels_path, training_run_cutoff)

    correct_ids = set(correct.column("transaction_id").to_pylist())
    leaky_rows = leaky.to_pylist()
    leaked_rows = [row for row in leaky_rows if row["transaction_id"] not in correct_ids]
    leaked_fraud_count = sum(1 for row in leaked_rows if row["is_fraud"])

    return LabelLeakageSummary(
        correct_row_count=correct.num_rows,
        leaky_row_count=leaky.num_rows,
        leaked_row_count=len(leaked_rows),
        leaked_fraud_count=leaked_fraud_count,
        cutoff=training_run_cutoff,
    )


def _read_account_ids(transactions_path: Path) -> list[str]:
    """Return the sorted list of distinct account IDs from the transaction parquet."""
    table = pq.read_table(str(transactions_path), columns=["origin_account_id"])
    return sorted({str(v) for v in table.column("origin_account_id").to_pylist()})


def _compute_feature_vectors(
    transactions_path: Path,
    account_ids: list[str],
    as_of: datetime,
    axis: AsOfAxis,
) -> dict[str, dict[str, Any]]:
    """Compute the full feature vector for every account at as_of using the given axis.

    Returns a dict keyed by account_id.
    """
    requests = [
        FeatureRequest(request_id=f"skew-{acct}", account_id=acct, as_of=as_of)
        for acct in account_ids
    ]
    frame = compute_features_as_of(transactions_path, requests, axis)
    rows = frame.to_pylist()
    return {row["account_id"]: row for row in rows}


def _diverges(correct_row: dict[str, Any], naive_row: dict[str, Any]) -> bool:
    """Return True if any feature value differs between the two rows."""
    from fraud_feature_store.features import FEATURE_REGISTRY

    return any(correct_row.get(f.name) != naive_row.get(f.name) for f in FEATURE_REGISTRY)


def _build_divergence_record(
    account_id: str,
    correct_row: dict[str, Any],
    naive_row: dict[str, Any],
) -> dict[str, Any]:
    """Build a per-account dict with correct and naive values for every diverging feature."""
    from fraud_feature_store.features import FEATURE_REGISTRY

    record: dict[str, Any] = {"account_id": account_id}
    for feature in FEATURE_REGISTRY:
        correct_val = correct_row.get(feature.name)
        naive_val = naive_row.get(feature.name)
        record[f"correct_{feature.name}"] = correct_val
        record[f"naive_{feature.name}"] = naive_val
    return record


def measure_online_skew(
    transactions_path: Path,
    as_of: datetime,
    tmp_dir: Path | None = None,
) -> OnlineSkewSummary:
    """Measure feature divergence between the correct (INGESTED_AT) and naive (EVENT_TIME) paths.

    The correct online path windows on ``ingested_at``: only events the store had
    received by ``as_of`` are visible.  The naive path windows on ``event_time``:
    any event that had occurred by ``as_of`` is visible, even if the store had not
    yet received it.  For accounts with late-arriving events the two axes diverge.

    Both paths use the same :func:`compute_features_as_of` engine and the same
    FEATURE_REGISTRY, so the only variable is the axis.

    Args:
        transactions_path: Landing-zone transactions parquet file.
        as_of: The timestamp to treat as "now" for both serving paths.
        tmp_dir: Unused; reserved for a future materialized-store comparison variant.

    Returns:
        An :class:`OnlineSkewSummary` with exact per-account divergences.
    """
    del tmp_dir  # reserved for future materialized-store comparison variant
    account_ids = _read_account_ids(transactions_path)
    correct_vectors = _compute_feature_vectors(
        transactions_path, account_ids, as_of, AsOfAxis.INGESTED_AT
    )
    naive_vectors = _compute_feature_vectors(
        transactions_path, account_ids, as_of, AsOfAxis.EVENT_TIME
    )

    divergences = []
    for account_id in account_ids:
        correct_row = correct_vectors[account_id]
        naive_row = naive_vectors[account_id]
        if _diverges(correct_row, naive_row):
            divergences.append(_build_divergence_record(account_id, correct_row, naive_row))

    total = len(account_ids)
    skewed = len(divergences)
    skew_rate = skewed / total if total > 0 else 0.0

    return OnlineSkewSummary(
        total_account_count=total,
        skewed_account_count=skewed,
        skew_rate=skew_rate,
        per_account_divergences=divergences,
    )
