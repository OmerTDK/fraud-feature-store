"""Behavioral tests for the PaySim-shaped synthetic transaction generator."""

import random
from collections import defaultdict
from datetime import timedelta
from decimal import Decimal
from statistics import median

import pytest
from pydantic import ValidationError

from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.generator import (
    MERCHANT_ACCOUNT_PREFIX,
    GeneratedStream,
    GeneratorConfig,
    _draw_ingestion_lag_seconds,
    _draw_label_delay_days,
    generate_stream,
)

# Published Table 1 shares from Lopez-Rojas, Elmir & Axelsson (2016), dataset
# PS41840 — pinned independently of the implementation constant so that a
# corrupted PAYSIM_TYPE_MIX fails this suite instead of redefining "expected".
PUBLISHED_PAYSIM_TYPE_SHARES: dict[TransactionType, float] = {
    TransactionType.CASH_OUT: 0.3659,
    TransactionType.PAYMENT: 0.3630,
    TransactionType.CASH_IN: 0.1833,
    TransactionType.TRANSFER: 0.0825,
    TransactionType.DEBIT: 0.0057,
}

TYPE_MIX_ABSOLUTE_TOLERANCE = 0.04
MAX_INGESTION_LAG = timedelta(minutes=30)
MIN_INGESTION_LAG = timedelta(seconds=5)
MIN_LABEL_DELAY = timedelta(days=1)
MAX_LABEL_DELAY = timedelta(days=90)
INGESTION_LAG_UPPER_CLAMP_SECONDS = 1800.0
LABEL_DELAY_UPPER_CLAMP_DAYS = 90.0
LABEL_DELAY_LOWER_CLAMP_DAYS = 1.0
EXTREME_DRAW = 1e12
HIGH_FRAUD_RATE_FOR_EPISODE_SAMPLING = 0.01
FRAUD_TRANSFER_MIN_DRAIN_SHARE = Decimal("0.75")
FRAUD_TRANSFER_MAX_DRAIN_SHARE = Decimal("0.95")
CENT_ROUNDING_TOLERANCE = Decimal("0.01")
MAX_CASH_OUT_CHAIN_GAP = timedelta(hours=1)
MIN_REALISTIC_FRAUD_RATE = 0.0005
MAX_REALISTIC_FRAUD_RATE = 0.002


def build_config(**overrides: object) -> GeneratorConfig:
    parameters: dict[str, object] = {
        "seed": 42,
        "account_count": 100,
        "simulation_days": 14,
        "transactions_per_account_per_day": 2,
    }
    parameters.update(overrides)
    return GeneratorConfig(**parameters)


@pytest.fixture(scope="module")
def stream() -> GeneratedStream:
    return generate_stream(build_config())


@pytest.fixture(scope="module")
def high_fraud_stream() -> GeneratedStream:
    return generate_stream(build_config(fraud_rate=HIGH_FRAUD_RATE_FOR_EPISODE_SAMPLING))


def expected_legitimate_count(config: GeneratorConfig) -> int:
    return config.account_count * config.simulation_days * config.transactions_per_account_per_day


def test_config_requires_seed() -> None:
    with pytest.raises(ValidationError, match="seed"):
        GeneratorConfig(account_count=100, simulation_days=14)


def test_config_rejects_unrealistic_fraud_rate() -> None:
    with pytest.raises(ValidationError, match="fraud_rate"):
        build_config(fraud_rate=0.5)


def test_generates_legitimate_count_plus_injected_fraud(stream: GeneratedStream) -> None:
    fraud_label_count = sum(label.is_fraud for label in stream.labels)

    assert len(stream.transactions) == expected_legitimate_count(build_config()) + fraud_label_count
    assert fraud_label_count > 0


def test_transactions_sorted_by_event_time(stream: GeneratedStream) -> None:
    event_times = [transaction.event_time for transaction in stream.transactions]

    assert event_times == sorted(event_times)


def test_transaction_ids_unique(stream: GeneratedStream) -> None:
    transaction_ids = [transaction.transaction_id for transaction in stream.transactions]

    assert len(set(transaction_ids)) == len(transaction_ids)


def test_same_seed_produces_identical_stream(stream: GeneratedStream) -> None:
    rerun = generate_stream(build_config())

    assert rerun.transactions == stream.transactions
    assert rerun.labels == stream.labels


def test_different_seed_produces_different_stream(stream: GeneratedStream) -> None:
    other_seed_stream = generate_stream(build_config(seed=43))

    assert other_seed_stream.transactions != stream.transactions


def test_ingestion_lag_is_minutes_scale(stream: GeneratedStream) -> None:
    for transaction in stream.transactions:
        ingestion_lag = transaction.ingested_at - transaction.event_time

        assert MIN_INGESTION_LAG <= ingestion_lag <= MAX_INGESTION_LAG


class ForcedDrawRandom(random.Random):
    """Test double whose continuous draws always return one forced value."""

    def __init__(self, forced_value: float) -> None:
        super().__init__()
        self.forced_value = forced_value

    def expovariate(self, _lambd: float = 1.0) -> float:
        return self.forced_value

    def lognormvariate(self, _mu: float, _sigma: float) -> float:
        return self.forced_value


def test_ingestion_lag_clamped_at_upper_bound_for_extreme_draws() -> None:
    lag_seconds = _draw_ingestion_lag_seconds(ForcedDrawRandom(EXTREME_DRAW))

    assert lag_seconds == INGESTION_LAG_UPPER_CLAMP_SECONDS


def test_label_delay_clamped_at_upper_bound_for_extreme_draws() -> None:
    delay_days = _draw_label_delay_days(ForcedDrawRandom(EXTREME_DRAW))

    assert delay_days == LABEL_DELAY_UPPER_CLAMP_DAYS


def test_label_delay_clamped_at_lower_bound_for_tiny_draws() -> None:
    delay_days = _draw_label_delay_days(ForcedDrawRandom(0.0))

    assert delay_days == LABEL_DELAY_LOWER_CLAMP_DAYS


def test_type_mix_matches_paysim_shape(stream: GeneratedStream) -> None:
    total = len(stream.transactions)
    counts: dict[TransactionType, int] = defaultdict(int)
    for transaction in stream.transactions:
        counts[transaction.transaction_type] += 1

    for transaction_type, expected_share in PUBLISHED_PAYSIM_TYPE_SHARES.items():
        observed_share = counts[transaction_type] / total

        assert observed_share == pytest.approx(expected_share, abs=TYPE_MIX_ABSOLUTE_TOLERANCE)


def test_amount_scale_ordering_follows_paysim_per_type_means(stream: GeneratedStream) -> None:
    amounts_by_type: dict[TransactionType, list[Decimal]] = defaultdict(list)
    for transaction in stream.transactions:
        amounts_by_type[transaction.transaction_type].append(transaction.amount)

    assert median(amounts_by_type[TransactionType.PAYMENT]) < median(
        amounts_by_type[TransactionType.CASH_OUT]
    )
    assert median(amounts_by_type[TransactionType.CASH_OUT]) < median(
        amounts_by_type[TransactionType.TRANSFER]
    )
    assert median(amounts_by_type[TransactionType.DEBIT]) < median(
        amounts_by_type[TransactionType.CASH_IN]
    )


def is_merchant(account_id: str) -> bool:
    return account_id.startswith(MERCHANT_ACCOUNT_PREFIX)


def balance_observations(transaction: TransactionEvent) -> list[tuple[str, Decimal, Decimal]]:
    observations = [
        (
            transaction.origin_account_id,
            transaction.origin_balance_before,
            transaction.origin_balance_after,
        )
    ]
    if not is_merchant(transaction.destination_account_id):
        observations.append(
            (
                transaction.destination_account_id,
                transaction.destination_balance_before,
                transaction.destination_balance_after,
            )
        )
    return observations


def test_balances_chain_per_account(stream: GeneratedStream) -> None:
    last_seen_balance: dict[str, Decimal] = {}
    for transaction in stream.transactions:
        for account_id, balance_before, balance_after in balance_observations(transaction):
            if account_id in last_seen_balance:
                assert balance_before == last_seen_balance[account_id]
            last_seen_balance[account_id] = balance_after


def assert_outflow_balance_arithmetic(transaction: TransactionEvent) -> None:
    has_sufficient_funds = transaction.amount <= transaction.origin_balance_before
    if has_sufficient_funds:
        expected_after = transaction.origin_balance_before - transaction.amount
        assert transaction.origin_balance_after == expected_after
    else:
        assert transaction.origin_balance_after == transaction.origin_balance_before


def test_balance_arithmetic_consistent(stream: GeneratedStream) -> None:
    for transaction in stream.transactions:
        if transaction.transaction_type is TransactionType.CASH_IN:
            expected_after = transaction.origin_balance_before + transaction.amount
            assert transaction.origin_balance_after == expected_after
        else:
            assert_outflow_balance_arithmetic(transaction)


def customer_destination_transactions(stream: GeneratedStream) -> list[TransactionEvent]:
    return [
        transaction
        for transaction in stream.transactions
        if not is_merchant(transaction.destination_account_id)
    ]


def test_destination_credited_exactly_when_money_moves(stream: GeneratedStream) -> None:
    transactions = customer_destination_transactions(stream)
    moved_transactions = [
        transaction
        for transaction in transactions
        if transaction.origin_balance_after
        == transaction.origin_balance_before - transaction.amount
    ]
    blocked_transactions = [
        transaction
        for transaction in transactions
        if transaction.origin_balance_after == transaction.origin_balance_before
    ]

    assert moved_transactions
    assert blocked_transactions
    assert len(moved_transactions) + len(blocked_transactions) == len(transactions)
    for transaction in moved_transactions:
        expected_destination_after = transaction.destination_balance_before + transaction.amount
        assert transaction.destination_balance_after == expected_destination_after
    for transaction in blocked_transactions:
        assert transaction.destination_balance_after == transaction.destination_balance_before


def test_every_destination_credit_matches_the_origin_debit(stream: GeneratedStream) -> None:
    for transaction in customer_destination_transactions(stream):
        origin_debit = transaction.origin_balance_before - transaction.origin_balance_after
        destination_credit = (
            transaction.destination_balance_after - transaction.destination_balance_before
        )

        assert destination_credit == origin_debit


def test_merchant_destinations_report_zero_balances(stream: GeneratedStream) -> None:
    merchant_destination_transactions = [
        transaction
        for transaction in stream.transactions
        if is_merchant(transaction.destination_account_id)
    ]

    assert merchant_destination_transactions
    for transaction in merchant_destination_transactions:
        assert transaction.destination_balance_before == Decimal("0")
        assert transaction.destination_balance_after == Decimal("0")


def test_fraud_rate_within_realistic_bounds(stream: GeneratedStream) -> None:
    fraud_count = sum(label.is_fraud for label in stream.labels)
    fraud_rate = fraud_count / len(stream.transactions)

    assert MIN_REALISTIC_FRAUD_RATE <= fraud_rate <= MAX_REALISTIC_FRAUD_RATE


def fraud_transactions(stream: GeneratedStream) -> list[TransactionEvent]:
    fraud_transaction_ids = {label.transaction_id for label in stream.labels if label.is_fraud}
    return [
        transaction
        for transaction in stream.transactions
        if transaction.transaction_id in fraud_transaction_ids
    ]


def test_fraud_follows_transfer_then_rapid_cash_out_pattern(stream: GeneratedStream) -> None:
    injected = fraud_transactions(stream)
    fraud_transfers = [t for t in injected if t.transaction_type is TransactionType.TRANSFER]
    fraud_cash_outs = [t for t in injected if t.transaction_type is TransactionType.CASH_OUT]

    assert len(fraud_transfers) + len(fraud_cash_outs) == len(injected)
    assert fraud_transfers
    for transfer in fraud_transfers:
        chained_cash_outs = [
            cash_out
            for cash_out in fraud_cash_outs
            if cash_out.origin_account_id == transfer.destination_account_id
            and transfer.event_time
            < cash_out.event_time
            <= transfer.event_time + MAX_CASH_OUT_CHAIN_GAP
        ]

        assert chained_cash_outs


def test_fraud_transfer_drains_75_to_95_percent_of_victim_balance(
    high_fraud_stream: GeneratedStream,
) -> None:
    fraud_transfers = [
        transaction
        for transaction in fraud_transactions(high_fraud_stream)
        if transaction.transaction_type is TransactionType.TRANSFER
    ]

    assert fraud_transfers
    for transfer in fraud_transfers:
        assert transfer.origin_balance_before > 0
        minimum_drain = (
            FRAUD_TRANSFER_MIN_DRAIN_SHARE * transfer.origin_balance_before
            - CENT_ROUNDING_TOLERANCE
        )
        maximum_drain = FRAUD_TRANSFER_MAX_DRAIN_SHARE * transfer.origin_balance_before

        assert minimum_drain <= transfer.amount <= maximum_drain


def test_fraud_cash_out_chain_empties_the_mule(high_fraud_stream: GeneratedStream) -> None:
    cash_outs_by_mule: dict[str, list[TransactionEvent]] = defaultdict(list)
    for transaction in fraud_transactions(high_fraud_stream):
        if transaction.transaction_type is TransactionType.CASH_OUT:
            cash_outs_by_mule[transaction.origin_account_id].append(transaction)

    assert cash_outs_by_mule
    for chain in cash_outs_by_mule.values():
        chain.sort(key=lambda transaction: transaction.event_time)

        assert chain[0].origin_balance_before > 0
        assert chain[-1].origin_balance_after == Decimal("0.00")


def test_every_transaction_has_exactly_one_label(stream: GeneratedStream) -> None:
    label_transaction_ids = [label.transaction_id for label in stream.labels]

    assert len(label_transaction_ids) == len(set(label_transaction_ids))
    assert set(label_transaction_ids) == {
        transaction.transaction_id for transaction in stream.transactions
    }


def test_labels_sorted_by_availability(stream: GeneratedStream) -> None:
    availability_times = [label.label_available_at for label in stream.labels]

    assert availability_times == sorted(availability_times)


def test_label_delay_is_days_scale(stream: GeneratedStream) -> None:
    event_time_by_transaction_id = {
        transaction.transaction_id: transaction.event_time for transaction in stream.transactions
    }

    for label in stream.labels:
        label_delay = label.label_available_at - event_time_by_transaction_id[label.transaction_id]

        assert MIN_LABEL_DELAY <= label_delay <= MAX_LABEL_DELAY
