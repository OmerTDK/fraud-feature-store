"""Typed registry of account-level features — defined once, windows and semantics explicit."""

from datetime import timedelta
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

WINDOW_PREDICATE_PLACEHOLDER = "{in_window}"
AS_OF_PLACEHOLDER = "{as_of}"

ALLOWED_OUTPUT_DTYPES = frozenset({"BIGINT", "DOUBLE", "DECIMAL(18,2)"})

SNAKE_CASE_PATTERN = r"^[a-z][a-z0-9_]*$"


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
)
