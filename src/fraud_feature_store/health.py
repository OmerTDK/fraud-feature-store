"""Observability module — FeatureHealthReport surfaces null rates and range violations.

After materialize() builds the online store, build_health_report() scans every
feature column and produces a FeatureHealthReport: one FeatureStatRow per registry
feature carrying null_count, null_rate, min, max, and a has_range_violation flag
derived from the feature's declared value range (min_value/max_value on
FeatureDefinition).

This closes the 'observability' definition-of-done item: a caller can inspect the
health of the materialized store without querying DuckDB directly, and any feature
with out-of-range values or unexpectedly high null rates is immediately surfaced.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import duckdb

from fraud_feature_store._timestamps import str_to_timestamp
from fraud_feature_store.engine import SET_SESSION_TIMEZONE_UTC
from fraud_feature_store.features import FEATURE_REGISTRY
from fraud_feature_store.online_store import METADATA_TABLE, ONLINE_STORE_TABLE

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path


@dataclass(frozen=True)
class FeatureStatRow:
    """Observability summary for a single feature column in the online store.

    Attributes:
        feature_name: Registry feature name.
        null_count: Number of rows where this feature is NULL.
        null_rate: Fraction of rows where this feature is NULL (in [0, 1]).
        min_value: Minimum non-null value in the column; None if all rows are NULL.
        max_value: Maximum non-null value in the column; None if all rows are NULL.
        declared_min: The feature definition's declared minimum value, or None.
        declared_max: The feature definition's declared maximum value, or None.
    """

    feature_name: str
    null_count: int
    null_rate: float
    min_value: float | None
    max_value: float | None
    declared_min: float | None
    declared_max: float | None

    @property
    def has_range_violation(self) -> bool:
        """True if any observed value lies outside the declared range.

        A range violation means the store contains a value that the feature
        definition's declared bounds do not cover.  This can indicate a broken
        aggregation expression, a data quality issue upstream, or a registry
        misconfiguration.

        Returns False when no declared range exists (declared_min and
        declared_max are both None), or when min_value/max_value are None
        (all rows NULL — checked separately via null_rate).
        """
        if self.min_value is None or self.max_value is None:
            return False
        return (self.declared_min is not None and float(self.min_value) < self.declared_min) or (
            self.declared_max is not None and float(self.max_value) > self.declared_max
        )

    def is_high_null(self, threshold: float = 0.5) -> bool:
        """True if null_rate exceeds ``threshold`` (default 50%).

        A high null rate may indicate that a feature's aggregation expression
        produces NULL for most accounts — for instance, a CASE expression that
        never matches, or a window whose lower bound is never satisfied.
        """
        return self.null_rate > threshold


@dataclass
class FeatureHealthReport:
    """Observability snapshot of the online store after materialization.

    Attributes:
        materialized_at: The as_of timestamp of the last materialize() call.
        account_count: Number of accounts currently in the online store.
        feature_stats: One FeatureStatRow per registry feature, in registry order.
    """

    materialized_at: datetime
    account_count: int
    feature_stats: list[FeatureStatRow] = field(default_factory=list)

    def stat(self, feature_name: str) -> FeatureStatRow:
        """Return the FeatureStatRow for a given feature name.

        Raises:
            KeyError: If no stat exists for the given name.
        """
        for s in self.feature_stats:
            if s.feature_name == feature_name:
                return s
        raise KeyError(f"No stat for feature {feature_name!r}")

    def violations(self) -> list[FeatureStatRow]:
        """Return all feature stats that have a range violation."""
        return [s for s in self.feature_stats if s.has_range_violation]


def build_health_report(store_path: Path) -> FeatureHealthReport:
    """Scan the online store and return a FeatureHealthReport.

    Opens the DuckDB store at ``store_path`` (read-only semantics; no writes),
    reads the materialization metadata, then queries each feature column for
    null_count, null_rate, min, and max.  Declared value ranges are pulled from
    FeatureDefinition.min_value / max_value.

    Args:
        store_path: Path to an existing online store DuckDB file.

    Returns:
        A FeatureHealthReport with one FeatureStatRow per registry feature.

    Raises:
        LookupError: If the store has no materialization metadata.
        FileNotFoundError: If store_path does not exist.
    """
    with duckdb.connect(str(store_path)) as conn:
        conn.execute(SET_SESSION_TIMEZONE_UTC)

        # Read materialized_at from metadata table.
        meta = conn.execute(
            f"SELECT value FROM {METADATA_TABLE} WHERE key = 'materialized_at'"
        ).fetchone()
        if meta is None:
            raise LookupError("Online store has no materialization metadata")
        materialized_at = str_to_timestamp(meta[0])

        # Count accounts.
        account_count_row = conn.execute(f"SELECT COUNT(*) FROM {ONLINE_STORE_TABLE}").fetchone()
        account_count = int(account_count_row[0])  # type: ignore[index]

        feature_stats: list[FeatureStatRow] = []

        # Build a registry lookup for declared ranges.
        declared_ranges: dict[str, tuple[float | None, float | None]] = {
            f.name: (f.min_value, f.max_value) for f in FEATURE_REGISTRY
        }

        for feat in FEATURE_REGISTRY:
            stat = _compute_feature_stat(conn, feat.name, account_count, declared_ranges)
            feature_stats.append(stat)

    return FeatureHealthReport(
        materialized_at=materialized_at,
        account_count=account_count,
        feature_stats=feature_stats,
    )


def _compute_feature_stat(
    conn: duckdb.DuckDBPyConnection,
    feature_name: str,
    account_count: int,
    declared_ranges: dict[str, tuple[float | None, float | None]],
) -> FeatureStatRow:
    """Query one feature column for null count, min, and max."""
    row = conn.execute(
        f"SELECT "
        f"  COUNT(*) FILTER (WHERE {feature_name} IS NULL) AS null_count, "
        f"  MIN(CAST({feature_name} AS DOUBLE)) AS min_val, "
        f"  MAX(CAST({feature_name} AS DOUBLE)) AS max_val "
        f"FROM {ONLINE_STORE_TABLE}"
    ).fetchone()

    null_count: int = int(row[0])  # type: ignore[index]
    raw_min: Any = row[1]  # type: ignore[index]
    raw_max: Any = row[2]  # type: ignore[index]

    min_value: float | None = float(raw_min) if raw_min is not None else None
    max_value: float | None = float(raw_max) if raw_max is not None else None

    null_rate = null_count / account_count if account_count > 0 else 0.0
    declared_min, declared_max = declared_ranges.get(feature_name, (None, None))

    return FeatureStatRow(
        feature_name=feature_name,
        null_count=null_count,
        null_rate=null_rate,
        min_value=min_value,
        max_value=max_value,
        declared_min=declared_min,
        declared_max=declared_max,
    )
