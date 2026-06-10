"""Late-arriving fraud-label schema — labels are a separate stream from transactions."""

from datetime import UTC, datetime

from pydantic import AwareDatetime, BaseModel, ConfigDict, field_validator

from fraud_feature_store.events import NonEmptyId


class FraudLabel(BaseModel):
    """The investigated fraud verdict for one transaction.

    Labels deliberately live outside :class:`TransactionEvent`. In the real
    world a fraud verdict is the outcome of an investigation that concludes
    days after the transaction; at scoring time the label does not exist yet.
    ``label_available_at`` records when the verdict became knowable, which is
    the timestamp point-in-time joins must respect: a training row built as of
    time T may only use labels with ``label_available_at <= T``. Joining labels
    on the transaction reference alone — ignoring this gap — is exactly the
    leakage this project demonstrates.

    Timestamps follow the same convention as the event schema: timezone-aware,
    normalized to UTC, naive inputs rejected.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    transaction_id: NonEmptyId
    is_fraud: bool
    label_available_at: AwareDatetime

    @field_validator("label_available_at", mode="after")
    @classmethod
    def normalize_timestamp_to_utc(cls, timestamp: datetime) -> datetime:
        """Convert any timezone-aware timestamp to UTC."""
        return timestamp.astimezone(UTC)
