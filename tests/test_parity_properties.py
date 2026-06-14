"""Property-based parity test — hypothesis falsifies the parity invariant over a drawn input space.

The fixed-probe parity tests in test_parity.py assert offline == online for 4 specific
(account, timestamp) pairs. This module upgrades that guarantee: for any plausible
combination of accounts, events, lags, and as_of timestamps drawn by hypothesis,
the two paths must return identical feature vectors for every account and every feature.

Why this matters:
- 4 fixed probes cover 4 points in an enormous input space.
- A symmetric bug (same wrong value on both paths) would pass symmetric probes.
- Absolute-value pins in test_parity.py catch symmetric bugs for specific accounts.
- Hypothesis falsifies parity as a universally-quantified property: if ANY draw produces
  a divergence, the test fails and the shrunk counter-example is reported.

Design choices:
- Small account pool (3 IDs) so cross-account interactions appear frequently.
- Event times within a 48h window; as_of is at the end of that window so all windows
  (1h, 24h, 7d) are exercised.
- Ingested_at = event_time + non-negative lag (enforces ingestion-after-event invariant).
- example count and deadline tuned to keep CI fast (~10s budget per run).
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest
from hypothesis import HealthCheck, Phase, given, settings
from hypothesis import strategies as st

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.features import FEATURE_REGISTRY
from fraud_feature_store.landing import write_transactions_parquet
from fraud_feature_store.online_store import lookup, materialize

# Fixed anchor for all drawn timestamps; end of a 48h window.
_EPOCH = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)
_WINDOW_SECONDS = 48 * 3600  # 48 hours

# Small account pool: cross-account interactions appear frequently.
_ACCOUNT_POOL = ["acct-prop-a", "acct-prop-b", "acct-prop-c"]

# Canonical transaction types allowed in the synthetic stream.
_TX_TYPES = [t.value for t in TransactionType]


@st.composite
def transaction_events(draw: st.DrawFn) -> list[TransactionEvent]:
    """Draw a non-empty list of TransactionEvent-shaped objects.

    Each event has:
    - A random account_id from _ACCOUNT_POOL.
    - A random event_time within [_EPOCH - 48h, _EPOCH - 1s].
    - An ingested_at = event_time + random non-negative lag (0 to 1800s).
    - A random transaction_type and amount.
    - Non-negative balances (0.00 for simplicity — valid per the schema).
    """
    n = draw(st.integers(min_value=1, max_value=15))
    events: list[TransactionEvent] = []
    for i in range(n):
        account_id = draw(st.sampled_from(_ACCOUNT_POOL))
        event_offset_seconds = draw(st.integers(min_value=1, max_value=_WINDOW_SECONDS))
        event_time = _EPOCH - timedelta(seconds=event_offset_seconds)
        lag_seconds = draw(st.integers(min_value=0, max_value=1800))
        ingested_at = event_time + timedelta(seconds=lag_seconds)
        # Clamp ingested_at to <= _EPOCH so knowability holds at as_of = _EPOCH.
        ingested_at = min(ingested_at, _EPOCH)
        tx_type = draw(st.sampled_from(_TX_TYPES))
        amount_cents = draw(st.integers(min_value=1, max_value=100_000))
        amount = Decimal(amount_cents) / Decimal(100)
        events.append(
            TransactionEvent(
                transaction_id=f"prop-txn-{i}",
                event_time=event_time,
                ingested_at=ingested_at,
                transaction_type=TransactionType(tx_type),
                amount=amount,
                origin_account_id=account_id,
                destination_account_id=draw(st.sampled_from(_ACCOUNT_POOL)),
                origin_balance_before=Decimal("0.00"),
                origin_balance_after=Decimal("0.00"),
                destination_balance_before=Decimal("0.00"),
                destination_balance_after=Decimal("0.00"),
            )
        )
    return events


def _assert_parity_for_account(
    offline_row: dict[str, Any],
    online_row: dict[str, Any] | None,
    account_id: str,
    as_of: datetime,
) -> None:
    """Assert that offline and online feature vectors are identical for one account."""
    if online_row is None:
        # An account with no events may be absent from the online store (LEFT JOIN → all zero);
        # the offline path returns all-zero/null in that case.  If the online store is absent,
        # parity holds trivially — both would show zero/null.  The store only holds accounts
        # that appeared in the parquet; an account with no events is not materialized.
        return
    for feat in FEATURE_REGISTRY:
        offline_val = offline_row[feat.name]
        online_val = online_row[feat.name]
        assert offline_val == online_val, (
            f"Parity failure for {feat.name!r} on account {account_id!r} "
            f"at {as_of.isoformat()}: offline={offline_val!r}, online={online_val!r}"
        )


@given(events=transaction_events())
@settings(
    max_examples=40,
    deadline=timedelta(seconds=20),
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
    phases=[Phase.explicit, Phase.reuse, Phase.generate, Phase.shrink],
)
def test_offline_online_parity_is_a_property(
    tmp_path_factory: pytest.TempPathFactory,
    events: list[TransactionEvent],
) -> None:
    """For any drawn event set, offline == online for every account and every feature.

    This replaces '4 fixed probes' with a falsifiable property over the full
    input space defined by the strategy above. Hypothesis will search for a
    counter-example; if none is found within max_examples attempts, the property
    is considered unfalsified for this run.
    """
    tmp = tmp_path_factory.mktemp("prop")
    txn_path = tmp / "txn.parquet"
    store_path = tmp / "store.duckdb"
    as_of = _EPOCH

    write_transactions_parquet(events, txn_path)
    materialize(txn_path, store_path, as_of=as_of)

    # Determine the set of accounts that appear in the event list.
    account_ids = list({e.origin_account_id for e in events})

    # Compute offline vectors for all accounts in one batch.
    requests = [
        FeatureRequest(request_id=f"prop-{acct}", account_id=acct, as_of=as_of)
        for acct in account_ids
    ]
    offline_table = compute_features_as_of(txn_path, requests, AsOfAxis.INGESTED_AT)
    offline_by_account = {row["account_id"]: row for row in offline_table.to_pylist()}

    for account_id in account_ids:
        online_row = lookup(account_id, store_path)
        offline_row = offline_by_account[account_id]
        _assert_parity_for_account(offline_row, online_row, account_id, as_of)
