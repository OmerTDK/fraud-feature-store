"""Online store — materialized keyed feature snapshot for low-latency scoring lookups.

The online store is the second serving path.  The offline engine (engine.py) computes
features via a DuckDB as-of join at arbitrary historical timestamps; this module
materializes current feature values into a keyed DuckDB table so that a scoring
request for a single account is a primary-key read, not a full scan.

Both paths are driven from the same FEATURE_REGISTRY.  Parity is therefore a
structural property: the online store is populated by running the same engine query
at the current as_of, then writing the result into the keyed store.  The parity
harness (test_parity.py) verifies value-for-value equality for a fixed set of
(account, timestamp) pairs.

Materialization form chosen (ADR-0004): run the registry's generated aggregation
as-of the given timestamp into a keyed DuckDB table.  The online lookup is a keyed
read — a genuinely different code path from the offline as-of join.  See ADR-0004
for the full tradeoff against the alternative (re-running the offline engine on
every scoring request).

Implementation note on timestamp storage: DuckDB's Python fetchall/fetchone trigger
a pytz import when returning TIMESTAMPTZ values.  To avoid this optional dependency,
the online store stores the materialized_at timestamp as a VARCHAR ISO string and
parses it on read.  Feature timestamps (from Arrow) never touch fetchall, so they
are unaffected.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

from fraud_feature_store.engine import (
    SET_SESSION_TIMEZONE_UTC,
    AsOfAxis,
    FeatureRequest,
    compute_features_as_of,
)
from fraud_feature_store.features import DTYPE_TO_DDL, FEATURE_REGISTRY, FeatureDefinition

# The online store holds exactly one row per account: its current feature vector.
ONLINE_STORE_TABLE = "online_features"

# Metadata table: materialized_at is stored as ISO-8601 VARCHAR to avoid
# DuckDB's pytz requirement when reading TIMESTAMPTZ via Python fetchone.
METADATA_TABLE = "materialization_metadata"

CREATE_METADATA_TABLE_SQL = f"""
CREATE TABLE IF NOT EXISTS {METADATA_TABLE} (
    key     VARCHAR PRIMARY KEY,
    value   VARCHAR NOT NULL
)
"""

CREATE_FEATURES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table} (
    account_id          VARCHAR PRIMARY KEY,
    materialized_at     VARCHAR NOT NULL,
    {feature_columns}
)
"""

UPSERT_METADATA_SQL = f"""
INSERT INTO {METADATA_TABLE} (key, value)
VALUES ('materialized_at', ?)
ON CONFLICT (key) DO UPDATE SET value = excluded.value
"""

UPSERT_FEATURES_SQL = """
INSERT INTO {table} (account_id, materialized_at, {col_names})
VALUES ({placeholders})
ON CONFLICT (account_id) DO UPDATE SET
    materialized_at = excluded.materialized_at,
    {col_updates}
"""

_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%S+00:00"


def _timestamp_to_str(ts: datetime) -> str:
    """Serialize a UTC-aware datetime to a stable ISO string for VARCHAR storage."""
    utc = ts.astimezone(UTC)
    return utc.strftime(_TIMESTAMP_FORMAT)


def _str_to_timestamp(s: str) -> datetime:
    """Parse the VARCHAR ISO string back to a UTC-aware datetime.

    Uses astimezone(UTC) rather than replace(tzinfo=UTC): replace() forcibly
    relabels the tzinfo field without converting wall-clock time, so a non-UTC
    offset string (e.g. '2026-03-01T07:00:00-05:00') would produce 07:00+00:00
    instead of 12:00+00:00.  astimezone() handles any valid ISO offset correctly.
    In practice _timestamp_to_str always writes '+00:00' strings so fromisoformat
    already returns a UTC-aware datetime, but astimezone is correct for all inputs.
    """
    return datetime.fromisoformat(s).astimezone(UTC)


def _feature_column_ddl(features: tuple[FeatureDefinition, ...]) -> str:
    """Render CREATE TABLE column definitions for the feature set.

    Uses the authoritative DTYPE_TO_DDL mapping from features.py so that
    adding a new dtype to the registry is a single-site change.
    """
    return ",\n    ".join(f"{f.name} {DTYPE_TO_DDL[f.dtype]}" for f in features)


def _ensure_schema(connection: duckdb.DuckDBPyConnection) -> None:
    """Create the online store tables if they do not yet exist."""
    col_ddl = _feature_column_ddl(FEATURE_REGISTRY)
    create_sql = CREATE_FEATURES_TABLE_SQL.format(
        table=ONLINE_STORE_TABLE,
        feature_columns=col_ddl,
    )
    connection.execute(create_sql)
    connection.execute(CREATE_METADATA_TABLE_SQL)


def _upsert_rows(
    connection: duckdb.DuckDBPyConnection,
    rows: list[dict[str, Any]],
    materialized_at: datetime,
) -> None:
    """Write feature rows into the online store via a single bulk Arrow INSERT.

    The previous row-by-row loop executed one DuckDB statement per account.
    This implementation registers the full result set as an Arrow relation and
    issues a single INSERT ... SELECT, cutting round-trip overhead at 500+ accounts.
    Parity and idempotency semantics are unchanged: the ON CONFLICT clause still
    replaces every column for an existing account_id.
    """
    import pyarrow as pa

    feature_names = [f.name for f in FEATURE_REGISTRY]
    ts_str = _timestamp_to_str(materialized_at)

    # Build an Arrow table from the rows dict list; preserve dtypes via cast.
    account_ids = pa.array([r["account_id"] for r in rows], type=pa.string())
    mat_at_col = pa.array([ts_str] * len(rows), type=pa.string())
    cols: dict[str, pa.Array] = {"account_id": account_ids, "materialized_at": mat_at_col}
    for feat in FEATURE_REGISTRY:
        raw = [r[feat.name] for r in rows]
        if feat.dtype == "BIGINT":
            cols[feat.name] = pa.array(raw, type=pa.int64())
        elif feat.dtype == "DECIMAL(18,2)":
            cols[feat.name] = pa.array(raw, type=pa.decimal128(18, 2))
        else:  # DOUBLE
            cols[feat.name] = pa.array(raw, type=pa.float64())

    arrow_table = pa.table(cols)
    connection.register("_upsert_staging", arrow_table)

    col_names = ", ".join(feature_names)
    col_updates = ",\n    ".join(f"{n} = excluded.{n}" for n in feature_names)
    bulk_sql = f"""
INSERT INTO {ONLINE_STORE_TABLE} (account_id, materialized_at, {col_names})
SELECT account_id, materialized_at, {col_names} FROM _upsert_staging
ON CONFLICT (account_id) DO UPDATE SET
    materialized_at = excluded.materialized_at,
    {col_updates}
"""
    connection.execute(bulk_sql)
    connection.unregister("_upsert_staging")
    connection.execute(UPSERT_METADATA_SQL, [ts_str])


def _compute_all_account_features(
    transactions_path: Path,
    as_of: datetime,
) -> list[dict[str, Any]]:
    """Run the offline engine for every distinct account in the transaction parquet."""
    import pyarrow.parquet as pq

    txn_table = pq.read_table(str(transactions_path), columns=["origin_account_id"])
    account_ids = list({str(v) for v in txn_table.column("origin_account_id").to_pylist()})
    if not account_ids:
        return []

    requests = [
        FeatureRequest(request_id=f"online-{acct}", account_id=acct, as_of=as_of)
        for acct in account_ids
    ]
    frame = compute_features_as_of(
        transactions_path, requests, AsOfAxis.INGESTED_AT, FEATURE_REGISTRY
    )
    result = []
    for row in frame.to_pylist():
        # Rename request_id field; the store key is account_id (already present)
        result.append({k: v for k, v in row.items() if k != "request_id" and k != "as_of"})
    return result


def materialize(
    transactions_path: Path,
    store_path: Path,
    as_of: datetime,
) -> None:
    """Populate the online store with current feature values for every account.

    Runs the feature registry's generated aggregation query as-of ``as_of``
    (knowability axis: INGESTED_AT) for every account in the transaction parquet,
    then writes the result into a keyed DuckDB table at ``store_path``.

    This is a full rebuild: every account's row is replaced.  For incremental
    updates (new transactions arriving), use :func:`upsert`.

    Args:
        transactions_path: Landing-zone transactions parquet file.
        store_path: Path for the online store DuckDB file; created if missing.
        as_of: The timestamp to treat as "now"; features reflect what was
            knowable at this moment.  Must be timezone-aware.

    Raises:
        ValueError: If ``as_of`` is timezone-naive.
    """
    if as_of.tzinfo is None:
        raise ValueError(f"as_of must be timezone-aware, got naive {as_of!r}")
    rows = _compute_all_account_features(transactions_path, as_of)
    with duckdb.connect(str(store_path)) as connection:
        connection.execute(SET_SESSION_TIMEZONE_UTC)
        _ensure_schema(connection)
        _upsert_rows(connection, rows, as_of)


def upsert(
    transactions_path: Path,
    store_path: Path,
    as_of: datetime,
) -> None:
    """Incrementally refresh the online store as new transactions arrive.

    Re-runs the full registry query as-of ``as_of`` for every account and
    upserts the results, replacing stale values.  The store must already exist
    (call :func:`materialize` first).

    At portfolio scale (tens-of-thousands of accounts) a full re-scan is fast
    enough that a smart delta is not worth the complexity.  See ADR-0004.

    Args:
        transactions_path: Landing-zone transactions parquet (may include new events).
        store_path: Existing online store DuckDB file to update.
        as_of: The new "now" timestamp; replaces the previous materialized_at.
            Must be timezone-aware.

    Raises:
        ValueError: If ``as_of`` is timezone-naive.
    """
    # Reuse materialize — full-rebuild upsert at this scale is justified in ADR-0004.
    materialize(transactions_path, store_path, as_of=as_of)


def _build_lookup_sql() -> str:
    """Build the lookup SELECT with an explicit column list from FEATURE_REGISTRY.

    Using SELECT * would silently omit columns if the schema changed without a
    corresponding registry update.  An explicit list fails at the SQL level if a
    column is missing, making schema drift immediately visible.
    """
    feature_cols = ", ".join(f.name for f in FEATURE_REGISTRY)
    return (
        f"SELECT account_id, materialized_at, {feature_cols} "
        f"FROM {ONLINE_STORE_TABLE} WHERE account_id = ?"
    )


def lookup(
    account_id: str,
    store_path: Path,
) -> dict[str, Any] | None:
    """Return the current feature vector for an account, or None if unknown.

    This is the online scoring path: a single primary-key read from the
    materialized store.  It does not touch the transaction parquet.

    Numeric feature values are returned via Arrow to avoid DuckDB's pytz
    requirement for TIMESTAMPTZ; the materialized_at VARCHAR is parsed back
    to a UTC datetime here.

    Args:
        account_id: The account to look up.
        store_path: Path to the online store DuckDB file.

    Returns:
        A dict with ``account_id``, ``materialized_at``, and one key per
        feature in FEATURE_REGISTRY; or None if the account is not in the store.
    """
    with duckdb.connect(str(store_path)) as connection:
        table = connection.execute(
            _build_lookup_sql(),
            [account_id],
        ).to_arrow_table()

    if table.num_rows == 0:
        return None

    row = table.to_pylist()[0]
    # Parse the VARCHAR ISO timestamp back to a UTC-aware datetime.
    if isinstance(row.get("materialized_at"), str):
        row["materialized_at"] = _str_to_timestamp(row["materialized_at"])
    return row


class OnlineStore:
    """Thin wrapper around a materialized online store DuckDB file.

    Used by tests and the parity harness for inspection beyond the top-level
    API (:func:`materialize`, :func:`upsert`, :func:`lookup`).
    """

    def __init__(self, store_path: Path) -> None:
        self._store_path = store_path

    def account_count(self) -> int:
        """Return the number of accounts in the store."""
        with duckdb.connect(str(self._store_path)) as connection:
            result = connection.execute(f"SELECT COUNT(*) FROM {ONLINE_STORE_TABLE}").fetchone()
            return int(result[0])  # type: ignore[index]

    def materialized_at(self) -> datetime:
        """Return the as_of timestamp of the last materialization."""
        with duckdb.connect(str(self._store_path)) as connection:
            # metadata value is VARCHAR; fetchone is safe with string columns.
            result = connection.execute(
                f"SELECT value FROM {METADATA_TABLE} WHERE key = 'materialized_at'"
            ).fetchone()
            if result is None:
                raise LookupError("Online store has no materialization metadata")
            return _str_to_timestamp(result[0])

    def get_raw_row(self, account_id: str) -> dict[str, Any] | None:
        """Return the raw stored row for an account, or None if absent."""
        return lookup(account_id, self._store_path)

    def feature_schema(self) -> list[str]:
        """Return the column names of the feature table."""
        with duckdb.connect(str(self._store_path)) as connection:
            result = connection.execute(
                f"SELECT column_name FROM information_schema.columns "
                f"WHERE table_name = '{ONLINE_STORE_TABLE}' "
                f"ORDER BY ordinal_position"
            ).fetchall()
            return [row[0] for row in result]

    def is_indexed_on_account_id(self) -> bool:
        """Return True if the feature table has a primary key on account_id.

        DuckDB primary keys create a unique constraint that enables keyed
        point-lookup semantics, distinguishing the online path from a full scan.
        """
        with duckdb.connect(str(self._store_path)) as connection:
            constraints = connection.execute(
                "SELECT constraint_type, constraint_column_names "
                "FROM duckdb_constraints() "
                f"WHERE table_name = '{ONLINE_STORE_TABLE}'"
            ).fetchall()
            for constraint_type, column_names in constraints:
                if constraint_type in ("PRIMARY KEY", "UNIQUE") and "account_id" in column_names:
                    return True
            return False
