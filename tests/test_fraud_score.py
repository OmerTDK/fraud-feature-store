"""Tests for the fraud-scoring demo consumer.

Verifies both-path end-to-end execution, parity detection, heuristic score
range, and CLI argument parsing.  Uses module-scope fixtures so the online
store is materialized once per test session.
"""

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.fraud_score import (
    _heuristic_fraud_score,
    _parity_check,
    score_account,
)
from fraud_feature_store.landing import write_transactions_parquet
from fraud_feature_store.online_store import materialize

SCORE_AS_OF = datetime(2026, 3, 1, 12, 0, 0, tzinfo=UTC)
INGESTION_LAG = timedelta(seconds=10)

# Stale-store as_of: 3 hours before SCORE_AS_OF, before any fixture events are ingested.
# The store at this timestamp sees 0 transactions; scoring at SCORE_AS_OF sees 2.
STORE_STALE_AS_OF = SCORE_AS_OF - timedelta(hours=3)


def build_event(
    transaction_id: str,
    account_id: str,
    event_time: datetime,
    amount: Decimal = Decimal("50.00"),
    transaction_type: TransactionType = TransactionType.PAYMENT,
) -> TransactionEvent:
    return TransactionEvent(
        transaction_id=transaction_id,
        event_time=event_time,
        ingested_at=event_time + INGESTION_LAG,
        transaction_type=transaction_type,
        amount=amount,
        origin_account_id=account_id,
        destination_account_id="merchant-0001",
        origin_balance_before=Decimal("0.00"),
        origin_balance_after=Decimal("0.00"),
        destination_balance_before=Decimal("0.00"),
        destination_balance_after=Decimal("0.00"),
    )


SCORE_FIXTURE_EVENTS = [
    build_event("txn-s1", "acct-score", SCORE_AS_OF - timedelta(hours=2), amount=Decimal("100.00")),
    build_event(
        "txn-s2",
        "acct-score",
        SCORE_AS_OF - timedelta(minutes=30),
        amount=Decimal("200.00"),
        transaction_type=TransactionType.CASH_OUT,
    ),
]


@pytest.fixture(scope="module")
def score_transactions_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("score_landing") / "transactions.parquet"
    write_transactions_parquet(SCORE_FIXTURE_EVENTS, path)
    return path


@pytest.fixture(scope="module")
def score_store_path(
    tmp_path_factory: pytest.TempPathFactory, score_transactions_path: Path
) -> Path:
    store_path = tmp_path_factory.mktemp("score_store") / "online_store.duckdb"
    materialize(score_transactions_path, store_path, as_of=SCORE_AS_OF)
    return store_path


@pytest.fixture(scope="module")
def stale_store_path(
    tmp_path_factory: pytest.TempPathFactory, score_transactions_path: Path
) -> Path:
    """Online store materialized 3 hours before SCORE_AS_OF.

    At STORE_STALE_AS_OF neither fixture event has been ingested (both have
    ingested_at = event_time + 10s, and event_times are -2h and -30min relative
    to SCORE_AS_OF, so they are all after STORE_STALE_AS_OF).  The store sees 0
    transactions.  Scoring with the offline engine at SCORE_AS_OF sees 2
    transactions, producing a guaranteed parity violation.
    """
    store_path = tmp_path_factory.mktemp("stale_store") / "online_store.duckdb"
    materialize(score_transactions_path, store_path, as_of=STORE_STALE_AS_OF)
    return store_path


class TestHeuristicFraudScore:
    """_heuristic_fraud_score returns a float in (0, 1) and tracks CASH_OUT share."""

    def test_score_is_in_unit_interval(self) -> None:
        features = {"cash_out_share_24h": 0.5, "txn_count_24h": 3}
        score = _heuristic_fraud_score(features)
        assert 0.0 < score < 1.0

    def test_zero_cash_out_yields_lower_score_than_full_cash_out(self) -> None:
        low_risk = {"cash_out_share_24h": 0.0, "txn_count_24h": 1}
        high_risk = {"cash_out_share_24h": 1.0, "txn_count_24h": 1}
        assert _heuristic_fraud_score(low_risk) < _heuristic_fraud_score(high_risk)

    def test_none_cash_out_share_does_not_raise(self) -> None:
        features = {"cash_out_share_24h": None, "txn_count_24h": 0}
        score = _heuristic_fraud_score(features)
        assert 0.0 < score < 1.0


class TestParityCheck:
    """_parity_check detects feature-value divergences between two paths."""

    def test_identical_vectors_produce_empty_divergence_list(self) -> None:
        features = {"txn_count_24h": 2, "total_amount_24h": Decimal("150.00")}
        assert _parity_check(features, features, list(features)) == []

    def test_diverging_feature_appears_in_result(self) -> None:
        online = {"txn_count_24h": 2, "total_amount_24h": Decimal("150.00")}
        offline = {"txn_count_24h": 1, "total_amount_24h": Decimal("150.00")}
        divergences = _parity_check(online, offline, list(online))
        assert "txn_count_24h" in divergences
        assert "total_amount_24h" not in divergences


class TestScoreAccount:
    """score_account exercises both paths and returns 0 on parity, 1 on divergence."""

    def test_returns_zero_on_parity(
        self, score_transactions_path: Path, score_store_path: Path
    ) -> None:
        exit_code = score_account(
            account_id="acct-score",
            store_path=score_store_path,
            transactions_path=score_transactions_path,
            as_of=SCORE_AS_OF,
        )
        assert exit_code == 0

    def test_returns_one_for_unknown_account(
        self, score_transactions_path: Path, score_store_path: Path
    ) -> None:
        exit_code = score_account(
            account_id="acct-unknown",
            store_path=score_store_path,
            transactions_path=score_transactions_path,
            as_of=SCORE_AS_OF,
        )
        assert exit_code == 1

    def test_returns_one_on_feature_divergence(
        self, score_transactions_path: Path, stale_store_path: Path
    ) -> None:
        """score_account returns 1 when online and offline feature vectors disagree.

        The stale store was materialized before any fixture events were ingested, so
        it records 0 transactions for acct-score.  The offline engine run at SCORE_AS_OF
        sees 2 transactions, producing a guaranteed divergence on txn_count_24h (and
        other features), exercising the exit_code=1 branch in score_account.
        """
        exit_code = score_account(
            account_id="acct-score",
            store_path=stale_store_path,
            transactions_path=score_transactions_path,
            as_of=SCORE_AS_OF,
        )
        assert exit_code == 1


class TestFraudScoreCli:
    """The fraud-score CLI parses arguments and dispatches to score_account."""

    def test_rejects_naive_timestamp(self) -> None:
        import subprocess
        import sys

        cli_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "fraud_feature_store.fraud_score",
                "--account",
                "acct-x",
                "--as-of",
                "2026-02-20T00:00:00",  # no timezone
            ],
            capture_output=True,
            text=True,
        )
        assert cli_result.returncode != 0

    def test_missing_account_argument_fails(self) -> None:
        import subprocess
        import sys

        cli_result = subprocess.run(
            [
                sys.executable,
                "-m",
                "fraud_feature_store.fraud_score",
                "--as-of",
                "2026-02-20T00:00:00+00:00",
            ],
            capture_output=True,
            text=True,
        )
        assert cli_result.returncode != 0
