"""Canonical transaction-event schema — the single contract both serving paths consume."""

from datetime import UTC, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

MONETARY_MAX_DIGITS = 18
MONETARY_DECIMAL_PLACES = 2

NonEmptyId = Annotated[str, Field(min_length=1)]
PositiveAmount = Annotated[
    Decimal,
    Field(gt=0, max_digits=MONETARY_MAX_DIGITS, decimal_places=MONETARY_DECIMAL_PLACES),
]
NonNegativeAmount = Annotated[
    Decimal,
    Field(ge=0, max_digits=MONETARY_MAX_DIGITS, decimal_places=MONETARY_DECIMAL_PLACES),
]


class TransactionType(StrEnum):
    """Payment transaction categories, following the PaySim transaction taxonomy."""

    CASH_IN = "CASH_IN"
    CASH_OUT = "CASH_OUT"
    DEBIT = "DEBIT"
    PAYMENT = "PAYMENT"
    TRANSFER = "TRANSFER"


class TransactionEvent(BaseModel):
    """A single payment transaction as observed by the feature store.

    The two timestamps carry distinct meanings, and their separation is the seed
    of point-in-time correctness:

    - ``event_time`` — when the transaction happened in the world. Feature
      windows (rolling counts, amounts, velocity) are defined over this axis.
    - ``ingested_at`` — when the feature store learned about the transaction.
      Knowability is defined over this axis: a feature computed as of time T may
      only use events with ``ingested_at <= T``, never merely ``event_time <= T``.

    Conflating the two is the classic leakage bug: a backfill that windows on
    ``event_time`` alone silently uses late-arriving events the online path could
    never have seen at scoring time. Carrying both timestamps on every event is
    what makes that leakage testable.

    Timestamps are stored timezone-aware in UTC. Aware non-UTC inputs are
    converted (lossless); naive inputs are rejected, because guessing a timezone
    would corrupt the event ordering that point-in-time correctness depends on.

    Balance consistency (``before - amount == after``) is deliberately not
    enforced: PaySim-shaped data legitimately violates it (merchant accounts
    report zero balances), and the inconsistency is itself fraud signal.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    transaction_id: NonEmptyId
    event_time: AwareDatetime
    ingested_at: AwareDatetime
    transaction_type: TransactionType
    amount: PositiveAmount
    origin_account_id: NonEmptyId
    destination_account_id: NonEmptyId
    origin_balance_before: NonNegativeAmount
    origin_balance_after: NonNegativeAmount
    destination_balance_before: NonNegativeAmount
    destination_balance_after: NonNegativeAmount

    @field_validator("event_time", "ingested_at", mode="after")
    @classmethod
    def normalize_timestamp_to_utc(cls, timestamp: datetime) -> datetime:
        """Convert any timezone-aware timestamp to UTC."""
        return timestamp.astimezone(UTC)

    @model_validator(mode="after")
    def validate_ingestion_follows_event(self) -> Self:
        """Reject events claiming to be ingested before they occurred."""
        if self.ingested_at < self.event_time:
            raise ValueError(
                f"ingested_at ({self.ingested_at.isoformat()}) precedes "
                f"event_time ({self.event_time.isoformat()}); an event cannot be "
                "known before it occurred"
            )
        return self
