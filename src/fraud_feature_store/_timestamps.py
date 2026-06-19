"""Shared timestamp serialization helpers for the online store.

Both online_store.py and health.py need to convert between UTC-aware datetimes
and the VARCHAR ISO strings used for metadata storage in DuckDB.  Placing the
helpers here avoids importing a private symbol across module boundaries.
"""

from datetime import UTC, datetime

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S+00:00"


def timestamp_to_str(ts: datetime) -> str:
    """Serialize a UTC-aware datetime to a stable ISO string for VARCHAR storage."""
    utc = ts.astimezone(UTC)
    return utc.strftime(_TIMESTAMP_FORMAT)


def str_to_timestamp(s: str) -> datetime:
    """Parse the VARCHAR ISO string back to a UTC-aware datetime.

    Uses astimezone(UTC) rather than replace(tzinfo=UTC): replace() forcibly
    relabels the tzinfo field without converting wall-clock time, so a non-UTC
    offset string (e.g. '2026-03-01T07:00:00-05:00') would produce 07:00+00:00
    instead of 12:00+00:00.  astimezone() handles any valid ISO offset correctly.
    In practice timestamp_to_str always writes '+00:00' strings so fromisoformat
    already returns a UTC-aware datetime, but astimezone is correct for all inputs.
    """
    return datetime.fromisoformat(s).astimezone(UTC)
