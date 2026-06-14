"""Typed registry of account-level features — defined once, windows and semantics explicit."""

import re
from datetime import timedelta
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

WINDOW_PREDICATE_PLACEHOLDER = "{in_window}"
AS_OF_PLACEHOLDER = "{as_of}"

ALLOWED_OUTPUT_DTYPES = frozenset({"BIGINT", "DOUBLE", "DECIMAL(18,2)"})

SNAKE_CASE_PATTERN = r"^[a-z][a-z0-9_]*$"

# Keywords that signal a subquery bypassing the engine's visibility JOIN.
# Matched at word boundaries, case-insensitive.
_SUBQUERY_INJECTION_KEYWORDS = frozenset({"SELECT", "FROM", "JOIN", "UNION"})
_SUBQUERY_PATTERN = re.compile(
    r"\b(" + "|".join(_SUBQUERY_INJECTION_KEYWORDS) + r")\b",
    re.IGNORECASE,
)

# DuckDB DDL type for each allowed output dtype — single authoritative mapping
# consumed by the offline schema pin and the online store DDL generator.
DTYPE_TO_DDL: dict[str, str] = {
    "BIGINT": "BIGINT",
    "DOUBLE": "DOUBLE",
    "DECIMAL(18,2)": "DECIMAL(18,2)",
}


class FeatureDefinition(BaseModel):
    """One account-level feature over the transaction stream.

    The definition is the single source of truth both serving paths consume:

    - ``name`` — output column name, snake_case.
    - ``window`` — trailing window over the ``event_time`` axis, or ``None``
      for features defined over the full knowable history.
    - ``dtype`` — DuckDB type the output column is cast to; the offline frame
      pins its schema against it.
    - ``aggregation_sql`` — DuckDB aggregate expression over ``events`` rows.
      Windowed features must reference the ``{in_window}`` placeholder so the
      window predicate is injected by the engine, never hand-copied per
      feature; windowless features may reference ``{as_of}`` instead.
    - ``as_of_semantics`` — a human-readable statement of what "the value as
      of T" means for this feature, including the knowability contract. Every
      feature must state it explicitly; correctness reviews read this field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=SNAKE_CASE_PATTERN)
    window: timedelta | None
    dtype: str
    aggregation_sql: str = Field(min_length=1)
    as_of_semantics: str = Field(min_length=1)

    # Optional declared value range for health reporting.
    # The engine does not enforce this at query time; health.py surfaces violations.
    min_value: float | None = None
    max_value: float | None = None

    @model_validator(mode="after")
    def validate_aggregation_sql_no_subquery(self) -> Self:
        """Reject aggregation_sql containing subquery keywords.

        A subquery (SELECT/FROM/JOIN/UNION) inside aggregation_sql bypasses the
        engine's visibility JOIN — the structural firewall that enforces knowability.
        An expression like ``(SELECT ... FROM events WHERE ...)`` can read rows
        outside the bounded window and silently leak future events.

        This validator rejects subquery expressions at definition time for all normal
        ``FeatureDefinition(**kwargs)`` construction paths, including every entry in
        FEATURE_REGISTRY.  Note: pydantic's ``model_construct()`` bypasses validators;
        the guard is effective in practice but is not an absolute compile-time invariant.
        """
        match = _SUBQUERY_PATTERN.search(self.aggregation_sql)
        if match:
            raise ValueError(
                f"aggregation_sql for feature {self.name!r} contains the keyword "
                f"{match.group(0)!r}, which would introduce a subquery that bypasses "
                "the engine's visibility JOIN. Express the aggregation as a DuckDB "
                "aggregate expression over the 'events' alias only."
            )
        return self

    @model_validator(mode="after")
    def validate_window_is_positive(self) -> Self:
        """Reject zero or negative windows; a trailing window must have extent."""
        if self.window is not None and self.window <= timedelta(0):
            raise ValueError(f"window must be positive, got {self.window}")
        return self

    @model_validator(mode="after")
    def validate_window_is_whole_seconds(self) -> Self:
        """Reject sub-second windows; the engine renders windows as whole-second INTERVALs,
        so a sub-second remainder would silently truncate to an empty window."""
        if self.window is not None and self.window.microseconds != 0:
            raise ValueError(f"window must be a whole number of seconds, got {self.window}")
        return self

    @model_validator(mode="after")
    def validate_window_placeholder_consistency(self) -> Self:
        """Tie the window declaration to its use inside the aggregation SQL."""
        has_placeholder = WINDOW_PREDICATE_PLACEHOLDER in self.aggregation_sql
        if self.window is not None and not has_placeholder:
            raise ValueError(
                f"windowed feature {self.name!r} must reference {WINDOW_PREDICATE_PLACEHOLDER} "
                "in aggregation_sql"
            )
        if self.window is None and has_placeholder:
            raise ValueError(
                f"windowless feature {self.name!r} must not reference "
                f"{WINDOW_PREDICATE_PLACEHOLDER} in aggregation_sql"
            )
        return self

    @model_validator(mode="after")
    def validate_dtype_is_allowed(self) -> Self:
        """Restrict output dtypes to the set the offline schema pin understands."""
        if self.dtype not in ALLOWED_OUTPUT_DTYPES:
            raise ValueError(
                f"dtype {self.dtype!r} is not allowed; expected one of "
                f"{sorted(ALLOWED_OUTPUT_DTYPES)}"
            )
        return self


def _transaction_count_feature(
    name: str, window: timedelta, window_label: str
) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        window=window,
        dtype="BIGINT",
        aggregation_sql="count(events.transaction_id) FILTER (WHERE {in_window})",
        as_of_semantics=(
            f"Number of transactions the account originated with event_time in "
            f"(as_of - {window_label}, as_of], using only events knowable at as_of."
        ),
    )


def _total_amount_feature(name: str, window: timedelta, window_label: str) -> FeatureDefinition:
    return FeatureDefinition(
        name=name,
        window=window,
        dtype="DECIMAL(18,2)",
        aggregation_sql="coalesce(sum(events.amount) FILTER (WHERE {in_window}), 0)",
        as_of_semantics=(
            f"Total amount the account originated with event_time in "
            f"(as_of - {window_label}, as_of], using only events knowable at as_of; "
            f"an empty window totals 0.00 by the empty-sum convention."
        ),
    )


MICROSECONDS_PER_SECOND = 1_000_000

SECONDS_SINCE_LAST_TRANSACTION = FeatureDefinition(
    name="seconds_since_last_transaction",
    window=None,
    dtype="DOUBLE",
    aggregation_sql=(
        f"date_diff('microsecond', max(events.event_time), {{as_of}}) / {MICROSECONDS_PER_SECOND}.0"
    ),
    as_of_semantics=(
        "Seconds between as_of and the event_time of the account's most recent transaction "
        "knowable at as_of, over the full history; NULL when the account has no knowable "
        "transactions."
    ),
)

CASH_OUT_SHARE_24H = FeatureDefinition(
    name="cash_out_share_24h",
    window=timedelta(hours=24),
    dtype="DOUBLE",
    aggregation_sql=(
        "CASE"
        " WHEN sum(events.amount) FILTER (WHERE {in_window}) IS NULL THEN NULL"
        " ELSE coalesce(sum(events.amount)"
        " FILTER (WHERE {in_window} AND events.transaction_type = 'CASH_OUT'), 0)"
        " / sum(events.amount) FILTER (WHERE {in_window})"
        " END"
    ),
    as_of_semantics=(
        "Share of the account's originated amount that was CASH_OUT, over event_time in "
        "(as_of - 24 hours, as_of], using only events knowable at as_of; "
        "NULL when the window has no knowable transactions."
    ),
)

BALANCE_VOLATILITY_24H = FeatureDefinition(
    name="balance_volatility_24h",
    window=timedelta(hours=24),
    dtype="DOUBLE",
    aggregation_sql="stddev_pop(events.origin_balance_after) FILTER (WHERE {in_window})",
    as_of_semantics=(
        "Population standard deviation of the account's post-transaction origin balance over "
        "event_time in (as_of - 24 hours, as_of], using only events knowable at as_of; "
        "0.0 for a single knowable transaction, NULL when the window has none."
    ),
)

DISTINCT_DESTINATIONS_24H = FeatureDefinition(
    name="distinct_destinations_24h",
    window=timedelta(hours=24),
    dtype="BIGINT",
    aggregation_sql=("count(DISTINCT events.destination_account_id) FILTER (WHERE {in_window})"),
    as_of_semantics=(
        "Number of distinct destination accounts the origin account sent to with "
        "event_time in (as_of - 24 hours, as_of], using only events knowable at as_of. "
        "Fan-out to many destinations is a velocity signal for account-takeover fraud."
    ),
    min_value=0.0,
)

IS_FIRST_TRANSACTION = FeatureDefinition(
    name="is_first_transaction",
    window=None,
    dtype="BIGINT",
    aggregation_sql=("CASE WHEN count(events.transaction_id) = 1 THEN 1 ELSE 0 END"),
    as_of_semantics=(
        "1 if this is the account's first and only knowable transaction at as_of "
        "(exactly one event with ingested_at <= as_of across the full history), "
        "0 otherwise. An account with no knowable transactions returns 0 (LEFT JOIN "
        "produces count=0, which is not equal to 1). "
        "Computed over the same knowable history as all other features; both paths "
        "apply the same visibility predicate so parity is structural."
    ),
    min_value=0.0,
    max_value=1.0,
)

FEATURE_REGISTRY: tuple[FeatureDefinition, ...] = (
    _transaction_count_feature("txn_count_1h", timedelta(hours=1), "1 hour"),
    _transaction_count_feature("txn_count_24h", timedelta(hours=24), "24 hours"),
    _transaction_count_feature("txn_count_7d", timedelta(days=7), "7 days"),
    _total_amount_feature("total_amount_1h", timedelta(hours=1), "1 hour"),
    _total_amount_feature("total_amount_24h", timedelta(hours=24), "24 hours"),
    _total_amount_feature("total_amount_7d", timedelta(days=7), "7 days"),
    CASH_OUT_SHARE_24H,
    SECONDS_SINCE_LAST_TRANSACTION,
    BALANCE_VOLATILITY_24H,
    DISTINCT_DESTINATIONS_24H,
    IS_FIRST_TRANSACTION,
)
