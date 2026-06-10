"""Offline as-of feature engine — one DuckDB query over the landing parquet."""

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

import duckdb
import pyarrow as pa
from pydantic import AwareDatetime, BaseModel, ConfigDict, field_validator

from fraud_feature_store.events import NonEmptyId
from fraud_feature_store.features import FEATURE_REGISTRY, FeatureDefinition

# DuckDB renders TIMESTAMPTZ in the session timezone, which defaults to the
# host timezone; pinning it keeps the output schema host-independent.
SET_SESSION_TIMEZONE_UTC = "SET TimeZone = 'UTC'"

REQUEST_SCHEMA = pa.schema(
    [
        ("request_id", pa.string()),
        ("account_id", pa.string()),
        ("as_of", pa.timestamp("us", tz="UTC")),
    ]
)


class AsOfAxis(StrEnum):
    """Which timestamp axis "as of T" filters the event stream on.

    - ``INGESTED_AT`` — knowability: only events the store had received by T.
      This is the correct axis for any training or scoring computation; it is
      what the online path would have seen at T.
    - ``EVENT_TIME`` — occurrence: every event that had happened by T, even if
      the store had not received it yet. This axis leaks late-arriving events
      into the past. It exists only so the leakage is measurable — the skew
      demonstration and the leakage tests compute both axes and assert they
      diverge.

    The engine takes the axis as a mandatory argument with no default: a
    default would silently decide the single question point-in-time
    correctness hinges on.
    """

    INGESTED_AT = "ingested_at"
    EVENT_TIME = "event_time"


class FeatureRequest(BaseModel):
    """One feature lookup: an account and the timestamp to compute as of."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    request_id: NonEmptyId
    account_id: NonEmptyId
    as_of: AwareDatetime

    @field_validator("as_of", mode="after")
    @classmethod
    def normalize_timestamp_to_utc(cls, timestamp: datetime) -> datetime:
        """Convert any timezone-aware timestamp to UTC."""
        return timestamp.astimezone(UTC)


def compute_features_as_of(
    transactions_path: Path,
    requests: Sequence[FeatureRequest],
    as_of_axis: AsOfAxis,
    features: Sequence[FeatureDefinition] = FEATURE_REGISTRY,
) -> pa.Table:
    """Compute registry features for each request, as of its timestamp.

    ``as_of_axis`` is mandatory because it is the correctness decision:
    ``AsOfAxis.INGESTED_AT`` computes what was knowable at each ``as_of``
    (use this for training and scoring), while ``AsOfAxis.EVENT_TIME``
    reproduces the classic leakage bug for measurement. See :class:`AsOfAxis`.

    Args:
        transactions_path: Landing-zone transactions parquet file.
        requests: Lookups to compute; ``request_id`` keys the output rows.
        as_of_axis: The timestamp axis that bounds which events are visible.
        features: Feature definitions to compute; defaults to the registry.

    Returns:
        One row per request, ordered by ``request_id``, with one column per
        feature cast to its declared dtype.

    Raises:
        ValueError: If two requests share a ``request_id``.
    """
    _validate_request_ids_unique(requests)
    request_rows = [request.model_dump() for request in requests]
    request_table = pa.Table.from_pylist(request_rows, schema=REQUEST_SCHEMA)
    with duckdb.connect() as connection:
        connection.execute(SET_SESSION_TIMEZONE_UTC)
        connection.register("feature_requests", request_table)
        connection.read_parquet(str(transactions_path)).create_view("events")
        return connection.execute(_build_feature_query(as_of_axis, features)).to_arrow_table()


def _validate_request_ids_unique(requests: Sequence[FeatureRequest]) -> None:
    request_ids = [request.request_id for request in requests]
    if len(request_ids) != len(set(request_ids)):
        duplicates = sorted({rid for rid in request_ids if request_ids.count(rid) > 1})
        raise ValueError(f"request_id values must be unique; duplicated: {duplicates}")


def _build_feature_query(as_of_axis: AsOfAxis, features: Sequence[FeatureDefinition]) -> str:
    # The occurrence bound (event_time <= as_of) is implied by the pydantic
    # invariant ingested_at >= event_time, but the engine accepts arbitrary
    # parquet; emitting it in the join keeps clock-skewed producers from
    # leaking future-of-as_of events into any aggregate.
    feature_columns = ",\n    ".join(_feature_column_sql(feature) for feature in features)
    return f"""
SELECT
    feature_requests.request_id,
    feature_requests.account_id,
    feature_requests.as_of,
    {feature_columns}
FROM feature_requests
LEFT JOIN events
    ON events.origin_account_id = feature_requests.account_id
    AND events.{as_of_axis.value} <= feature_requests.as_of
    AND events.event_time <= feature_requests.as_of
GROUP BY feature_requests.request_id, feature_requests.account_id, feature_requests.as_of
ORDER BY feature_requests.request_id
"""


def _feature_column_sql(feature: FeatureDefinition) -> str:
    expression = feature.aggregation_sql.format(
        in_window=_window_predicate_sql(feature),
        as_of="feature_requests.as_of",
    )
    return f"CAST({expression} AS {feature.dtype}) AS {feature.name}"


def _window_predicate_sql(feature: FeatureDefinition) -> str:
    if feature.window is None:
        return ""
    window_seconds = int(feature.window.total_seconds())
    return (
        f"events.event_time > feature_requests.as_of - INTERVAL {window_seconds} SECOND"
        " AND events.event_time <= feature_requests.as_of"
    )
