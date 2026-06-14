"""Tests for the offline as-of feature engine."""

import inspect
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import ValidationError

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.landing import TRANSACTION_SCHEMA, write_transactions_parquet

AS_OF = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
INGESTION_LAG = timedelta(seconds=10)


def build_event(
    transaction_id: str,
    account_id: str,
    event_time: datetime,
    ingested_at: datetime | None = None,
    **overrides: object,
) -> TransactionEvent:
    parameters: dict[str, object] = {
        "transaction_id": transaction_id,
        "event_time": event_time,
        "ingested_at": ingested_at if ingested_at is not None else event_time + INGESTION_LAG,
        "transaction_type": TransactionType.PAYMENT,
        "amount": Decimal("10.00"),
        "origin_account_id": account_id,
        "destination_account_id": "merchant-0001",
        "origin_balance_before": Decimal("0.00"),
        "origin_balance_after": Decimal("0.00"),
        "destination_balance_before": Decimal("0.00"),
        "destination_balance_after": Decimal("0.00"),
    }
    parameters.update(overrides)
    return TransactionEvent(**parameters)


FIXTURE_EVENTS = [
    build_event(
        "txn-a1",
        "acct-a",
        AS_OF - timedelta(minutes=30),
        transaction_type=TransactionType.CASH_OUT,
        amount=Decimal("100.00"),
        origin_balance_before=Decimal("1000.00"),
        origin_balance_after=Decimal("900.00"),
    ),
    build_event(
        "txn-a2",
        "acct-a",
        AS_OF - timedelta(hours=2),
        amount=Decimal("50.00"),
        origin_balance_before=Decimal("1050.00"),
        origin_balance_after=Decimal("1000.00"),
    ),
    build_event(
        "txn-a3",
        "acct-a",
        AS_OF - timedelta(days=3),
        transaction_type=TransactionType.TRANSFER,
        amount=Decimal("200.00"),
        destination_account_id="acct-x",
    ),
    build_event(
        "txn-a4",
        "acct-a",
        AS_OF - timedelta(days=10),
        transaction_type=TransactionType.CASH_OUT,
        amount=Decimal("400.00"),
    ),
    build_event(
        "txn-a5",
        "acct-a",
        AS_OF - timedelta(minutes=5),
        ingested_at=AS_OF + timedelta(minutes=25),
        amount=Decimal("70.00"),
    ),
    build_event("txn-b1", "acct-b", AS_OF - timedelta(hours=1)),
    build_event("txn-c1", "acct-c", AS_OF - timedelta(minutes=10), ingested_at=AS_OF),
]


@pytest.fixture(scope="module")
def transactions_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("landing") / "transactions.parquet"
    write_transactions_parquet(FIXTURE_EVENTS, path)
    return path


def compute_rows_by_request_id(
    transactions_path: Path,
    requests: list[FeatureRequest],
    as_of_axis: AsOfAxis,
) -> dict[str, dict[str, Any]]:
    frame = compute_features_as_of(transactions_path, requests, as_of_axis)
    return {row["request_id"]: row for row in frame.to_pylist()}


def build_request(request_id: str, account_id: str, as_of: datetime = AS_OF) -> FeatureRequest:
    return FeatureRequest(request_id=request_id, account_id=account_id, as_of=as_of)


def test_transaction_counts_match_hand_computed_values(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-a")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["txn_count_1h"] == 1
    assert rows["r1"]["txn_count_24h"] == 2
    assert rows["r1"]["txn_count_7d"] == 3


def test_window_lower_bound_is_exclusive(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-b")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["txn_count_1h"] == 0
    assert rows["r1"]["txn_count_24h"] == 1


def test_event_ingested_exactly_at_as_of_is_knowable(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-c")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["txn_count_1h"] == 1


def test_late_ingested_event_is_excluded_on_the_knowability_axis(transactions_path: Path) -> None:
    request = [build_request("r1", "acct-a")]

    knowable = compute_rows_by_request_id(transactions_path, request, AsOfAxis.INGESTED_AT)
    naive = compute_rows_by_request_id(transactions_path, request, AsOfAxis.EVENT_TIME)

    assert knowable["r1"]["txn_count_1h"] == 1
    assert naive["r1"]["txn_count_1h"] == 2
    assert knowable["r1"]["txn_count_7d"] == 3
    assert naive["r1"]["txn_count_7d"] == 4


def test_unknown_account_yields_zero_counts(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-z")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["txn_count_1h"] == 0
    assert rows["r1"]["txn_count_24h"] == 0
    assert rows["r1"]["txn_count_7d"] == 0


def test_output_is_ordered_by_request_id(transactions_path: Path) -> None:
    requests = [
        build_request("r2", "acct-b"),
        build_request("r1", "acct-a"),
        build_request("r3", "acct-z"),
    ]

    frame = compute_features_as_of(transactions_path, requests, AsOfAxis.INGESTED_AT)

    assert frame.column("request_id").to_pylist() == ["r1", "r2", "r3"]
    assert frame.column("account_id").to_pylist() == ["acct-a", "acct-b", "acct-z"]


def test_empty_request_list_yields_empty_frame_with_full_schema(transactions_path: Path) -> None:
    frame = compute_features_as_of(transactions_path, [], AsOfAxis.INGESTED_AT)

    assert frame.num_rows == 0
    assert "txn_count_1h" in frame.column_names


def test_duplicate_request_ids_are_rejected(transactions_path: Path) -> None:
    requests = [build_request("r1", "acct-a"), build_request("r1", "acct-b")]

    with pytest.raises(ValueError, match="request_id"):
        compute_features_as_of(transactions_path, requests, AsOfAxis.INGESTED_AT)


def test_as_of_axis_must_be_chosen_explicitly() -> None:
    signature = inspect.signature(compute_features_as_of)

    assert signature.parameters["as_of_axis"].default is inspect.Parameter.empty


def test_feature_request_rejects_naive_as_of() -> None:
    with pytest.raises(ValidationError):
        FeatureRequest(request_id="r1", account_id="acct-a", as_of=datetime(2026, 3, 1))


def test_feature_request_normalizes_as_of_to_utc() -> None:
    berlin_offset = timezone(timedelta(hours=1))

    request = FeatureRequest(
        request_id="r1",
        account_id="acct-a",
        as_of=datetime(2026, 3, 1, 13, 0, 0, tzinfo=berlin_offset),
    )

    assert request.as_of == AS_OF
    assert request.as_of.tzinfo == UTC


@pytest.mark.parametrize("empty_field", ["request_id", "account_id"])
def test_feature_request_rejects_empty_ids(empty_field: str) -> None:
    parameters = {"request_id": "r1", "account_id": "acct-a", "as_of": AS_OF}
    parameters[empty_field] = ""

    with pytest.raises(ValidationError):
        FeatureRequest(**parameters)  # type: ignore[arg-type]


def test_total_amounts_match_hand_computed_values(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-a")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["total_amount_1h"] == Decimal("100.00")
    assert rows["r1"]["total_amount_24h"] == Decimal("150.00")
    assert rows["r1"]["total_amount_7d"] == Decimal("350.00")


def test_total_amount_includes_late_event_only_on_the_naive_axis(transactions_path: Path) -> None:
    request = [build_request("r1", "acct-a")]

    knowable = compute_rows_by_request_id(transactions_path, request, AsOfAxis.INGESTED_AT)
    naive = compute_rows_by_request_id(transactions_path, request, AsOfAxis.EVENT_TIME)

    assert knowable["r1"]["total_amount_1h"] == Decimal("100.00")
    assert naive["r1"]["total_amount_1h"] == Decimal("170.00")


def test_total_amount_over_an_empty_window_is_zero(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-z")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["total_amount_24h"] == Decimal("0.00")


def test_cash_out_share_is_the_amount_share_of_cash_outs(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-a")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["cash_out_share_24h"] == pytest.approx(100.0 / 150.0)


def test_cash_out_share_is_zero_when_window_has_no_cash_outs(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-b")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["cash_out_share_24h"] == 0.0


def test_cash_out_share_is_null_when_window_is_empty(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-z")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["cash_out_share_24h"] is None


def test_cash_out_share_dilutes_only_on_the_naive_axis(transactions_path: Path) -> None:
    request = [build_request("r1", "acct-a")]

    knowable = compute_rows_by_request_id(transactions_path, request, AsOfAxis.INGESTED_AT)
    naive = compute_rows_by_request_id(transactions_path, request, AsOfAxis.EVENT_TIME)

    assert knowable["r1"]["cash_out_share_24h"] == pytest.approx(100.0 / 150.0)
    assert naive["r1"]["cash_out_share_24h"] == pytest.approx(100.0 / 220.0)


def test_seconds_since_last_transaction_uses_the_latest_knowable_event(
    transactions_path: Path,
) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-a")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["seconds_since_last_transaction"] == 1800.0


def test_seconds_since_last_transaction_shrinks_on_the_naive_axis(
    transactions_path: Path,
) -> None:
    request = [build_request("r1", "acct-a")]

    knowable = compute_rows_by_request_id(transactions_path, request, AsOfAxis.INGESTED_AT)
    naive = compute_rows_by_request_id(transactions_path, request, AsOfAxis.EVENT_TIME)

    assert knowable["r1"]["seconds_since_last_transaction"] == 1800.0
    assert naive["r1"]["seconds_since_last_transaction"] == 300.0


def test_seconds_since_last_transaction_is_null_without_history(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-z")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["seconds_since_last_transaction"] is None


def test_balance_volatility_is_the_population_stddev_of_balances(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-a")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["balance_volatility_24h"] == pytest.approx(50.0)


def test_balance_volatility_is_zero_for_a_single_knowable_event(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-b")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["balance_volatility_24h"] == 0.0


def test_balance_volatility_is_null_when_window_is_empty(transactions_path: Path) -> None:
    rows = compute_rows_by_request_id(
        transactions_path, [build_request("r1", "acct-z")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["balance_volatility_24h"] is None


def test_clock_skewed_event_occurring_after_as_of_is_excluded(tmp_path: Path) -> None:
    """Parquet from a producer with clock skew can violate the pydantic
    invariant ingested_at >= event_time; the engine must still never count an
    event whose event_time postdates as_of."""
    skewed_row = {
        "transaction_id": "txn-skew",
        "event_time": AS_OF + timedelta(minutes=10),
        "ingested_at": AS_OF - timedelta(minutes=5),
        "transaction_type": "PAYMENT",
        "amount": Decimal("100.00"),
        "origin_account_id": "acct-skew",
        "destination_account_id": "merchant-0001",
        "origin_balance_before": Decimal("0.00"),
        "origin_balance_after": Decimal("0.00"),
        "destination_balance_before": Decimal("0.00"),
        "destination_balance_after": Decimal("0.00"),
    }
    skewed_path = tmp_path / "transactions.parquet"
    pq.write_table(pa.Table.from_pylist([skewed_row], schema=TRANSACTION_SCHEMA), skewed_path)

    rows = compute_rows_by_request_id(
        skewed_path, [build_request("r1", "acct-skew")], AsOfAxis.INGESTED_AT
    )

    assert rows["r1"]["txn_count_1h"] == 0
    assert rows["r1"]["total_amount_1h"] == Decimal("0.00")
    assert rows["r1"]["seconds_since_last_transaction"] is None


def test_engine_is_deterministic_across_runs(transactions_path: Path) -> None:
    requests = [build_request("r1", "acct-a"), build_request("r2", "acct-b")]

    first_frame = compute_features_as_of(transactions_path, requests, AsOfAxis.INGESTED_AT)
    second_frame = compute_features_as_of(transactions_path, requests, AsOfAxis.INGESTED_AT)

    assert first_frame.equals(second_frame)


SCHEMA_PROBE_SCRIPT = """
import sys
from datetime import UTC, datetime
from pathlib import Path

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of

frame = compute_features_as_of(
    Path(sys.argv[1]),
    [
        FeatureRequest(
            request_id="r1",
            account_id="acct-a",
            as_of=datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC),
        )
    ],
    AsOfAxis.INGESTED_AT,
)
print(frame.schema.field("as_of").type)
"""


def test_session_timezone_pin_holds_on_a_non_utc_host(
    transactions_path: Path, tmp_path: Path
) -> None:
    """CI hosts run UTC, where a missing session-timezone pin is invisible;
    force a non-UTC host timezone in a subprocess so the pin is load-bearing."""
    probe_script_path = tmp_path / "schema_probe.py"
    probe_script_path.write_text(SCHEMA_PROBE_SCRIPT)

    probe = subprocess.run(
        [sys.executable, str(probe_script_path), str(transactions_path)],
        env={**os.environ, "TZ": "America/New_York"},
        capture_output=True,
        text=True,
        check=True,
    )

    assert probe.stdout.strip() == "timestamp[us, tz=UTC]"


def test_output_schema_is_pinned(transactions_path: Path) -> None:
    frame = compute_features_as_of(
        transactions_path, [build_request("r1", "acct-a")], AsOfAxis.INGESTED_AT
    )

    schema_by_name = {field.name: str(field.type) for field in frame.schema}

    assert schema_by_name == {
        "request_id": "string",
        "account_id": "string",
        "as_of": "timestamp[us, tz=UTC]",
        "txn_count_1h": "int64",
        "txn_count_24h": "int64",
        "txn_count_7d": "int64",
        "total_amount_1h": "decimal128(18, 2)",
        "total_amount_24h": "decimal128(18, 2)",
        "total_amount_7d": "decimal128(18, 2)",
        "cash_out_share_24h": "double",
        "seconds_since_last_transaction": "double",
        "balance_volatility_24h": "double",
        "distinct_destinations_24h": "int64",
        "is_first_transaction": "int64",
    }
