"""Online/offline parity harness — the headline artifact.

For a fixed set of (entity, timestamp) pairs this module asserts that the offline
as-of path (compute_features_as_of with INGESTED_AT axis) and the online path
(materialize + lookup) return value-for-value identical feature vectors.

Parity is a non-trivial property here:
- The offline path runs a DuckDB as-of join over the full transaction parquet on
  every call, returning arbitrary-timestamp feature values.
- The online path materializes feature values as of a fixed "now" into a keyed
  DuckDB table, and the lookup is a primary-key read — a genuinely different code
  path that never re-runs the join.

A one-line mutant in the materialization (e.g. computing as-of a different
timestamp) must cause at least one parity assertion to fail.  The kill verification
is in ``test_parity_harness_catches_mutant_materialization``.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.features import FEATURE_REGISTRY
from fraud_feature_store.landing import write_transactions_parquet
from fraud_feature_store.online_store import lookup, materialize

# The fixed "now" at which the online store is materialized.
PARITY_AS_OF = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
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


# Fixed event fixture with enough history to exercise all 11 registry features.
# Four accounts at PARITY_AS_OF; acct-future has its sole event ingested after
# PARITY_AS_OF, so all features are zero/null at that timestamp.
FIXTURE_EVENTS = [
    # acct-a: 3 transactions, diverse types, one late-ingested (excluded on knowability axis)
    build_event(
        "txn-a1",
        "acct-a",
        PARITY_AS_OF - timedelta(minutes=30),
        transaction_type=TransactionType.CASH_OUT,
        amount=Decimal("100.00"),
        origin_balance_before=Decimal("1000.00"),
        origin_balance_after=Decimal("900.00"),
    ),
    build_event(
        "txn-a2",
        "acct-a",
        PARITY_AS_OF - timedelta(hours=2),
        amount=Decimal("50.00"),
        origin_balance_before=Decimal("1050.00"),
        origin_balance_after=Decimal("1000.00"),
    ),
    build_event(
        "txn-a3",
        "acct-a",
        PARITY_AS_OF - timedelta(days=3),
        transaction_type=TransactionType.TRANSFER,
        amount=Decimal("200.00"),
        destination_account_id="acct-x",
    ),
    # Late-ingested: excluded on INGESTED_AT axis at PARITY_AS_OF
    build_event(
        "txn-a4",
        "acct-a",
        PARITY_AS_OF - timedelta(minutes=5),
        ingested_at=PARITY_AS_OF + timedelta(minutes=25),
        amount=Decimal("70.00"),
    ),
    # acct-b: 1 transaction at the 1h boundary (exclusive)
    build_event("txn-b1", "acct-b", PARITY_AS_OF - timedelta(hours=1)),
    # acct-c: 1 transaction ingested exactly at PARITY_AS_OF (boundary-inclusive)
    build_event(
        "txn-c1",
        "acct-c",
        PARITY_AS_OF - timedelta(minutes=10),
        ingested_at=PARITY_AS_OF,
    ),
    # acct-future: event occurred before PARITY_AS_OF but ingested 1 h after —
    # invisible on the INGESTED_AT axis at PARITY_AS_OF, so all features are zero/null.
    build_event(
        "txn-f1",
        "acct-future",
        PARITY_AS_OF - timedelta(minutes=15),
        ingested_at=PARITY_AS_OF + timedelta(hours=1),
    ),
]

# The fixed set of (account, as_of) pairs the parity harness probes.
PARITY_PROBES = [
    ("acct-a", PARITY_AS_OF),
    ("acct-b", PARITY_AS_OF),
    ("acct-c", PARITY_AS_OF),
    ("acct-future", PARITY_AS_OF),
]


@pytest.fixture(scope="module")
def transactions_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("parity_landing") / "transactions.parquet"
    write_transactions_parquet(FIXTURE_EVENTS, path)
    return path


@pytest.fixture(scope="module")
def online_store_path(tmp_path_factory: pytest.TempPathFactory, transactions_path: Path) -> Path:
    store_path = tmp_path_factory.mktemp("parity_store") / "online_store.duckdb"
    materialize(transactions_path, store_path, as_of=PARITY_AS_OF)
    return store_path


def _offline_feature_vector(
    transactions_path: Path,
    account_id: str,
    as_of: datetime,
) -> dict[str, Any]:
    """Compute the offline feature vector for one (account, as_of) via the engine."""
    request = FeatureRequest(request_id="probe", account_id=account_id, as_of=as_of)
    frame = compute_features_as_of(transactions_path, [request], AsOfAxis.INGESTED_AT)
    row = frame.to_pylist()[0]
    # Return only feature columns (exclude request metadata)
    return {name: row[name] for name in (f.name for f in FEATURE_REGISTRY)}


def _online_feature_vector(store_path: Path, account_id: str) -> dict[str, Any]:
    """Retrieve the online feature vector for one account via keyed lookup."""
    row = lookup(account_id, store_path)
    if row is None:
        raise LookupError(f"Account not found in online store: {account_id!r}")
    return {name: row[name] for name in (f.name for f in FEATURE_REGISTRY)}


class TestOnlineOfflineParity:
    """For a fixed set of (entity, as_of) pairs, the two paths return identical vectors."""

    @pytest.mark.parametrize("account_id,as_of", PARITY_PROBES)
    def test_integer_feature_values_are_identical(
        self,
        transactions_path: Path,
        online_store_path: Path,
        account_id: str,
        as_of: datetime,
    ) -> None:
        offline = _offline_feature_vector(transactions_path, account_id, as_of)
        online = _online_feature_vector(online_store_path, account_id)

        integer_features = [f.name for f in FEATURE_REGISTRY if f.dtype == "BIGINT"]
        for feature_name in integer_features:
            assert offline[feature_name] == online[feature_name], (
                f"Parity failure for {feature_name!r} on account {account_id!r} "
                f"at {as_of.isoformat()}: offline={offline[feature_name]!r}, "
                f"online={online[feature_name]!r}"
            )

    @pytest.mark.parametrize("account_id,as_of", PARITY_PROBES)
    def test_decimal_feature_values_are_exactly_equal(
        self,
        transactions_path: Path,
        online_store_path: Path,
        account_id: str,
        as_of: datetime,
    ) -> None:
        offline = _offline_feature_vector(transactions_path, account_id, as_of)
        online = _online_feature_vector(online_store_path, account_id)

        decimal_features = [f.name for f in FEATURE_REGISTRY if f.dtype == "DECIMAL(18,2)"]
        for feature_name in decimal_features:
            assert offline[feature_name] == online[feature_name], (
                f"Decimal parity failure for {feature_name!r} on account {account_id!r}: "
                f"offline={offline[feature_name]!r}, online={online[feature_name]!r}"
            )

    @pytest.mark.parametrize("account_id,as_of", PARITY_PROBES)
    def test_float_feature_values_are_exactly_equal(
        self,
        transactions_path: Path,
        online_store_path: Path,
        account_id: str,
        as_of: datetime,
    ) -> None:
        offline = _offline_feature_vector(transactions_path, account_id, as_of)
        online = _online_feature_vector(online_store_path, account_id)

        float_features = [f.name for f in FEATURE_REGISTRY if f.dtype == "DOUBLE"]
        for feature_name in float_features:
            # Both paths produce the same DuckDB result via the same aggregation;
            # exact equality (not approx) is the parity contract.
            assert offline[feature_name] == online[feature_name], (
                f"Float parity failure for {feature_name!r} on account {account_id!r}: "
                f"offline={offline[feature_name]!r}, online={online[feature_name]!r}"
            )

    @pytest.mark.parametrize("account_id,as_of", PARITY_PROBES)
    def test_all_features_are_present_in_online_vector(
        self,
        transactions_path: Path,  # noqa: ARG002
        online_store_path: Path,
        account_id: str,
        as_of: datetime,  # noqa: ARG002
    ) -> None:
        online = _online_feature_vector(online_store_path, account_id)

        for feature in FEATURE_REGISTRY:
            assert feature.name in online, (
                f"Feature {feature.name!r} missing from online vector for {account_id!r}"
            )

    def test_parity_covers_all_registry_features(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """Ensure the harness probes every feature in the registry, not a subset."""
        offline = _offline_feature_vector(transactions_path, "acct-a", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-a")

        assert set(offline.keys()) == {f.name for f in FEATURE_REGISTRY}
        assert set(online.keys()) == {f.name for f in FEATURE_REGISTRY}
        assert len(FEATURE_REGISTRY) == 11

    def test_late_ingested_event_excluded_consistently_on_both_paths(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """txn-a4 is ingested 25 minutes after PARITY_AS_OF; both paths must exclude it."""
        offline = _offline_feature_vector(transactions_path, "acct-a", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-a")

        # With txn-a4 excluded: 1-hour window has only txn-a1 (30 min ago)
        assert offline["txn_count_1h"] == 1
        assert online["txn_count_1h"] == 1

    def test_boundary_ingested_event_included_consistently_on_both_paths(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """txn-c1 is ingested exactly at PARITY_AS_OF; both paths must include it."""
        offline = _offline_feature_vector(transactions_path, "acct-c", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-c")

        assert offline["txn_count_1h"] == 1
        assert online["txn_count_1h"] == 1

    def test_exclusive_window_boundary_excludes_event_at_exactly_one_hour(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """txn-b1 is at exactly PARITY_AS_OF - 1h; the lower bound is exclusive so it must
        be excluded from the 1h window but included in the 24h window.

        This pins the > vs >= boundary semantics independently of whether both paths agree —
        a symmetric change to >= on both paths would fail this test.
        """
        offline = _offline_feature_vector(transactions_path, "acct-b", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-b")

        # At exactly as_of - 1h the event is excluded (exclusive lower bound).
        assert offline["txn_count_1h"] == 0
        assert online["txn_count_1h"] == 0
        # Within the 24h window the event is included.
        assert offline["txn_count_24h"] == 1
        assert online["txn_count_24h"] == 1

    def test_all_feature_values_are_pinned_for_acct_a(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """Pin concrete expected values for ALL 11 features on acct-a on both paths.

        Symmetric parity tests (offline == online) cannot catch a bug that produces
        the same wrong value on both paths. Absolute-value pins are the second line of
        defence: they fail when the parity harness would silently pass.
        """
        offline = _offline_feature_vector(transactions_path, "acct-a", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-a")

        # Counts: txn-a1 (30min ago, knowable), txn-a2 (2h ago, knowable),
        # txn-a3 (3 days ago, knowable), txn-a4 (late-ingested, excluded).
        for v in (offline, online):
            assert v["txn_count_1h"] == 1  # only txn-a1 in last 1h
            assert v["txn_count_24h"] == 2  # txn-a1 + txn-a2
            assert v["txn_count_7d"] == 3  # txn-a1 + txn-a2 + txn-a3

        # Amounts
        for v in (offline, online):
            assert v["total_amount_1h"] == Decimal("100.00")  # txn-a1 only
            assert v["total_amount_24h"] == Decimal("150.00")  # txn-a1 + txn-a2
            assert v["total_amount_7d"] == Decimal("350.00")  # 100 + 50 + 200

        # DOUBLE features
        for v in (offline, online):
            assert v["seconds_since_last_transaction"] == 1800.0  # txn-a1 at -30min
            assert v["cash_out_share_24h"] == 100.0 / 150.0  # CASH_OUT 100 / total 150
            assert v["balance_volatility_24h"] == 50.0  # stddev_pop([900, 1000])

        # Novelty features
        for v in (offline, online):
            # 24h window: txn-a1 (dest=merchant-0001) + txn-a2 (dest=merchant-0001) = 1 distinct
            assert v["distinct_destinations_24h"] == 1
            # acct-a has 3 knowable events in full history, so is_first_transaction = 0
            assert v["is_first_transaction"] == 0

    def test_all_feature_values_are_pinned_for_acct_b(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """Pin concrete expected values for ALL 11 features on acct-b on both paths.

        acct-b has one event at exactly PARITY_AS_OF - 1h (exclusive lower bound).
        """
        offline = _offline_feature_vector(transactions_path, "acct-b", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-b")

        # Counts: txn-b1 at exactly as_of - 1h is EXCLUDED from 1h window (exclusive bound)
        # but INCLUDED in 24h and 7d windows.
        for v in (offline, online):
            assert v["txn_count_1h"] == 0
            assert v["txn_count_24h"] == 1
            assert v["txn_count_7d"] == 1

        # Amounts mirror counts
        for v in (offline, online):
            assert v["total_amount_1h"] == Decimal("0.00")
            assert v["total_amount_24h"] == Decimal("10.00")
            assert v["total_amount_7d"] == Decimal("10.00")

        # DOUBLE features
        for v in (offline, online):
            # Most recent knowable event is txn-b1, exactly 1 hour (3600 s) before as_of.
            assert v["seconds_since_last_transaction"] == 3600.0
            # PAYMENT (not CASH_OUT): share = 0 / 10 = 0.0
            assert v["cash_out_share_24h"] == 0.0
            # stddev_pop of a single balance_after value (0.00) = 0.0
            assert v["balance_volatility_24h"] == 0.0

        # Novelty features
        for v in (offline, online):
            # txn-b1 destination is merchant-0001 (default in build_event); 1 distinct
            assert v["distinct_destinations_24h"] == 1
            # acct-b has exactly 1 knowable event in history → is_first_transaction = 1
            assert v["is_first_transaction"] == 1

    def test_all_feature_values_are_pinned_for_acct_c(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """Pin concrete expected values for ALL 11 features on acct-c on both paths.

        acct-c has one event (txn-c1) with event_time = PARITY_AS_OF - 10min and
        ingested_at = PARITY_AS_OF exactly (boundary-inclusive on the knowability axis).
        """
        offline = _offline_feature_vector(transactions_path, "acct-c", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-c")

        # Counts: txn-c1 is within all windows and knowable (ingested_at == PARITY_AS_OF).
        for v in (offline, online):
            assert v["txn_count_1h"] == 1
            assert v["txn_count_24h"] == 1
            assert v["txn_count_7d"] == 1

        # Amounts
        for v in (offline, online):
            assert v["total_amount_1h"] == Decimal("10.00")
            assert v["total_amount_24h"] == Decimal("10.00")
            assert v["total_amount_7d"] == Decimal("10.00")

        # DOUBLE features
        for v in (offline, online):
            # txn-c1 event_time is 10 minutes (600 s) before PARITY_AS_OF.
            assert v["seconds_since_last_transaction"] == 600.0
            # PAYMENT: cash_out_share_24h = 0.0
            assert v["cash_out_share_24h"] == 0.0
            # stddev_pop of a single value = 0.0
            assert v["balance_volatility_24h"] == 0.0

        # Novelty features
        for v in (offline, online):
            assert v["distinct_destinations_24h"] == 1
            assert v["is_first_transaction"] == 1

    def test_zero_knowable_events_produces_null_feature_vector_on_both_paths(
        self,
        transactions_path: Path,
        online_store_path: Path,
    ) -> None:
        """acct-future has its only event ingested after PARITY_AS_OF.

        At PARITY_AS_OF the INGESTED_AT axis sees no events for this account.
        Count features must be 0, NULL-aggregate features (cash_out_share_24h,
        seconds_since_last_transaction, balance_volatility_24h) must be None.
        Both paths must agree.  A bug that drops all-null-feature rows from the
        online store would cause a LookupError here before any assertion.
        """
        offline = _offline_feature_vector(transactions_path, "acct-future", PARITY_AS_OF)
        online = _online_feature_vector(online_store_path, "acct-future")

        assert offline["txn_count_1h"] == 0
        assert online["txn_count_1h"] == 0
        assert offline["cash_out_share_24h"] is None
        assert online["cash_out_share_24h"] is None
        assert offline["seconds_since_last_transaction"] is None
        assert online["seconds_since_last_transaction"] is None


class TestParityHarnessKillVerification:
    """The parity harness must catch a materialization divergence.

    This test applies a one-line mutant (materialize at a wrong timestamp), verifies
    that the parity assertion fails, then reverts.  The mutant is injected at the
    fixture level rather than by mutating source code, so it runs in the same process
    without patching.
    """

    def test_parity_harness_catches_mutant_materialization(
        self,
        transactions_path: Path,
        tmp_path: Path,
    ) -> None:
        """A store materialized at a different timestamp diverges from the offline path.

        This exercises the actual parity assertion code path (==) by confirming that
        the assertion raises AssertionError against the mutant store, not merely that
        the values differ.
        """
        mutant_as_of = PARITY_AS_OF + timedelta(hours=12)
        mutant_store_path = tmp_path / "mutant_online_store.duckdb"
        materialize(transactions_path, mutant_store_path, as_of=mutant_as_of)

        # acct-a: offline at PARITY_AS_OF sees txn-a1 in 1h window (1 txn).
        # The mutant store is 12 hours later, so txn-a1 is no longer in the 1h window.
        offline = _offline_feature_vector(transactions_path, "acct-a", PARITY_AS_OF)
        mutant_online = _online_feature_vector(mutant_store_path, "acct-a")

        # Exercise the exact parity assertion: assert offline == online must fail.
        with pytest.raises(AssertionError):
            assert offline["txn_count_1h"] == mutant_online["txn_count_1h"]

    def test_parity_harness_catches_stale_total_amount_for_account_a(
        self,
        transactions_path: Path,
        tmp_path: Path,
    ) -> None:
        """A store materialized 3 hours earlier misses txn-a1 in its 1h window.

        This exercises the actual parity assertion code path (==) by confirming that
        the assertion raises AssertionError against the stale store, not merely that
        the values differ.
        """
        # At PARITY_AS_OF - 3h: txn-a1 (event_time = PARITY_AS_OF - 30min) has
        # not happened yet, so the 1h window total_amount_1h is 0.
        # At PARITY_AS_OF: txn-a1 is in the 1h window, giving total_amount_1h = 100.00.
        mutant_as_of = PARITY_AS_OF - timedelta(hours=3)
        mutant_store_path = tmp_path / "mutant_stale_store.duckdb"
        materialize(transactions_path, mutant_store_path, as_of=mutant_as_of)

        offline_at_parity = _offline_feature_vector(transactions_path, "acct-a", PARITY_AS_OF)
        mutant_online = _online_feature_vector(mutant_store_path, "acct-a")

        # Anchor the offline side to a concrete expected value.
        assert offline_at_parity["total_amount_1h"] == Decimal("100.00")
        # Anchor the stale online side to its concrete expected value.
        assert mutant_online["total_amount_1h"] == Decimal("0.00")
        # Exercise the exact parity assertion: assert offline == online must fail.
        with pytest.raises(AssertionError):
            assert offline_at_parity["total_amount_1h"] == mutant_online["total_amount_1h"]
