"""Seeded PaySim-shaped synthetic transaction generator with injected account-takeover fraud."""

import math
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_DOWN, Decimal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from fraud_feature_store.events import TransactionEvent, TransactionType
from fraud_feature_store.labels import FraudLabel

# Type mix and per-type mean amounts follow Table 1 of Lopez-Rojas, Elmir &
# Axelsson (2016), "PaySim: a financial mobile money simulator for fraud
# detection" (EMSS 2016), dataset PS41840. Mean amounts are scaled 1:100 from
# the paper's undisclosed currency into a euro-like range; the ratios between
# types are preserved.
PAYSIM_TYPE_MIX: dict[TransactionType, float] = {
    TransactionType.CASH_OUT: 0.3659,
    TransactionType.PAYMENT: 0.3635,
    TransactionType.CASH_IN: 0.1825,
    TransactionType.TRANSFER: 0.0824,
    TransactionType.DEBIT: 0.0057,
}
MEAN_AMOUNT_BY_TYPE: dict[TransactionType, float] = {
    TransactionType.CASH_IN: 1530.19,
    TransactionType.CASH_OUT: 1559.89,
    TransactionType.TRANSFER: 6308.10,
    TransactionType.PAYMENT: 107.93,
    TransactionType.DEBIT: 50.16,
}
AMOUNT_LOGNORMAL_SIGMA = 1.0
INITIAL_BALANCE_MEAN = 10_000.0
INITIAL_BALANCE_LOGNORMAL_SIGMA = 1.0

CUSTOMER_ACCOUNT_PREFIX = "acct-"
MERCHANT_ACCOUNT_PREFIX = "merchant-"
MULE_ACCOUNT_PREFIX = "mule-"
CUSTOMERS_PER_MERCHANT = 10

INGESTION_LAG_MIN_SECONDS = 5.0
INGESTION_LAG_MEAN_SECONDS = 180.0
INGESTION_LAG_MAX_SECONDS = 1800.0

LABEL_DELAY_MEDIAN_DAYS = 14.0
LABEL_DELAY_LOGNORMAL_SIGMA = 0.5
LABEL_DELAY_MIN_DAYS = 1.0
LABEL_DELAY_MAX_DAYS = 90.0

FRAUD_TRANSFER_DRAIN_RANGE = (0.75, 0.95)
FRAUD_CASH_OUT_DRAIN_RANGE = (0.4, 0.9)
FRAUD_CASH_OUT_CHAIN_RANGE = (2, 4)
FRAUD_CHAIN_GAP_SECONDS_RANGE = (30.0, 300.0)
FRAUD_EPISODE_HEADROOM = timedelta(hours=1)

SECONDS_PER_DAY = 86_400
ZERO_BALANCE = Decimal("0.00")
ONE_CENT = Decimal("0.01")
FULL_DRAIN_FRACTION = 1.0

DEFAULT_START_TIME = datetime(2026, 1, 1, tzinfo=UTC)


class GeneratorConfig(BaseModel):
    """Parameters of one simulation run; the seed fully determines the output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    account_count: int = Field(default=500, ge=2)
    simulation_days: int = Field(default=30, ge=1)
    transactions_per_account_per_day: int = Field(default=2, ge=1)
    fraud_rate: float = Field(default=0.001, ge=0, le=0.05)
    start_time: AwareDatetime = DEFAULT_START_TIME


@dataclass(frozen=True)
class GeneratedStream:
    """One simulation output: transactions ordered by event time, labels by availability."""

    transactions: list[TransactionEvent]
    labels: list[FraudLabel]


@dataclass(frozen=True)
class _AccountPool:
    customer_account_ids: list[str]
    merchant_account_ids: list[str]


@dataclass(frozen=True)
class _TransactionDraft:
    """A planned transaction whose balance effects resolve in the chronological pass.

    Exactly one of ``fixed_amount`` (drawn at draft time) and ``drain_fraction``
    (a share of the origin balance, resolvable only once balances are known)
    is set.
    """

    occurred_at: datetime
    transaction_type: TransactionType
    origin_account_id: str
    destination_account_id: str
    fixed_amount: Decimal | None
    drain_fraction: float | None
    is_fraud: bool


def generate_stream(config: GeneratorConfig) -> GeneratedStream:
    """Generate a seeded PaySim-shaped transaction stream with its label stream.

    Args:
        config: Simulation parameters; identical configs yield identical streams.

    Returns:
        Transactions sorted by event time and one label per transaction sorted
        by label availability.
    """
    random_generator = random.Random(config.seed)
    account_pool = _build_account_pool(config)
    balances = _draw_initial_balances(random_generator, account_pool)
    drafts = _draft_legitimate_transactions(random_generator, config, account_pool)
    drafts += _draft_fraud_episodes(random_generator, config, account_pool, len(drafts))
    drafts.sort(key=lambda draft: draft.occurred_at)
    return _resolve_drafts(random_generator, drafts, balances)


def _build_account_pool(config: GeneratorConfig) -> _AccountPool:
    merchant_count = max(config.account_count // CUSTOMERS_PER_MERCHANT, 1)
    return _AccountPool(
        customer_account_ids=[
            f"{CUSTOMER_ACCOUNT_PREFIX}{index:05d}" for index in range(config.account_count)
        ],
        merchant_account_ids=[
            f"{MERCHANT_ACCOUNT_PREFIX}{index:04d}" for index in range(merchant_count)
        ],
    )


def _draw_initial_balances(
    random_generator: random.Random, account_pool: _AccountPool
) -> dict[str, Decimal]:
    location = math.log(INITIAL_BALANCE_MEAN) - INITIAL_BALANCE_LOGNORMAL_SIGMA**2 / 2
    return {
        account_id: _quantize_cents(
            random_generator.lognormvariate(location, INITIAL_BALANCE_LOGNORMAL_SIGMA)
        )
        for account_id in account_pool.customer_account_ids
    }


def _draft_legitimate_transactions(
    random_generator: random.Random, config: GeneratorConfig, account_pool: _AccountPool
) -> list[_TransactionDraft]:
    horizon_seconds = config.simulation_days * SECONDS_PER_DAY
    legitimate_count = (
        config.account_count * config.simulation_days * config.transactions_per_account_per_day
    )
    return [
        _draft_one_legitimate(random_generator, config.start_time, horizon_seconds, account_pool)
        for _ in range(legitimate_count)
    ]


def _draft_one_legitimate(
    random_generator: random.Random,
    start_time: datetime,
    horizon_seconds: float,
    account_pool: _AccountPool,
) -> _TransactionDraft:
    occurred_at = start_time + timedelta(seconds=random_generator.uniform(0, horizon_seconds))
    transaction_type = random_generator.choices(
        list(PAYSIM_TYPE_MIX), weights=list(PAYSIM_TYPE_MIX.values())
    )[0]
    origin_account_id = random_generator.choice(account_pool.customer_account_ids)
    return _TransactionDraft(
        occurred_at=occurred_at,
        transaction_type=transaction_type,
        origin_account_id=origin_account_id,
        destination_account_id=_choose_destination(
            random_generator, transaction_type, origin_account_id, account_pool
        ),
        fixed_amount=_draw_amount(random_generator, transaction_type),
        drain_fraction=None,
        is_fraud=False,
    )


def _choose_destination(
    random_generator: random.Random,
    transaction_type: TransactionType,
    origin_account_id: str,
    account_pool: _AccountPool,
) -> str:
    if transaction_type is not TransactionType.TRANSFER:
        return random_generator.choice(account_pool.merchant_account_ids)
    candidates = account_pool.customer_account_ids
    chosen = random_generator.choice(candidates)
    if chosen != origin_account_id:
        return chosen
    return candidates[(candidates.index(chosen) + 1) % len(candidates)]


def _draw_amount(random_generator: random.Random, transaction_type: TransactionType) -> Decimal:
    mean_amount = MEAN_AMOUNT_BY_TYPE[transaction_type]
    location = math.log(mean_amount) - AMOUNT_LOGNORMAL_SIGMA**2 / 2
    drawn = random_generator.lognormvariate(location, AMOUNT_LOGNORMAL_SIGMA)
    return max(_quantize_cents(drawn), ONE_CENT)


def _draft_fraud_episodes(
    random_generator: random.Random,
    config: GeneratorConfig,
    account_pool: _AccountPool,
    legitimate_count: int,
) -> list[_TransactionDraft]:
    target_count = _target_fraud_count(legitimate_count, config.fraud_rate)
    drafts: list[_TransactionDraft] = []
    episode_index = 0
    while len(drafts) < target_count:
        drafts.extend(_draft_fraud_episode(random_generator, config, account_pool, episode_index))
        episode_index += 1
    return drafts


def _target_fraud_count(legitimate_count: int, fraud_rate: float) -> int:
    if fraud_rate == 0:
        return 0
    return round(legitimate_count * fraud_rate / (1 - fraud_rate))


def _draft_fraud_episode(
    random_generator: random.Random,
    config: GeneratorConfig,
    account_pool: _AccountPool,
    episode_index: int,
) -> list[_TransactionDraft]:
    """One account takeover: drain the victim by TRANSFER, then cash the mule out fast.

    The pattern follows the PaySim dataset's fraud scenario: the fraudster
    takes control of a customer account and empties it by transferring to
    another account and then cashing out of the system.
    """
    latest_start_seconds = max(
        config.simulation_days * SECONDS_PER_DAY - FRAUD_EPISODE_HEADROOM.total_seconds(), 0
    )
    takeover_at = config.start_time + timedelta(
        seconds=random_generator.uniform(0, latest_start_seconds)
    )
    mule_account_id = f"{MULE_ACCOUNT_PREFIX}{episode_index:04d}"
    episode = [
        _TransactionDraft(
            occurred_at=takeover_at,
            transaction_type=TransactionType.TRANSFER,
            origin_account_id=random_generator.choice(account_pool.customer_account_ids),
            destination_account_id=mule_account_id,
            fixed_amount=None,
            drain_fraction=random_generator.uniform(*FRAUD_TRANSFER_DRAIN_RANGE),
            is_fraud=True,
        )
    ]
    episode.extend(
        _draft_cash_out_chain(random_generator, takeover_at, mule_account_id, account_pool)
    )
    return episode


def _draft_cash_out_chain(
    random_generator: random.Random,
    takeover_at: datetime,
    mule_account_id: str,
    account_pool: _AccountPool,
) -> list[_TransactionDraft]:
    chain_length = random_generator.randint(*FRAUD_CASH_OUT_CHAIN_RANGE)
    cash_outs: list[_TransactionDraft] = []
    occurred_at = takeover_at
    for chain_position in range(chain_length):
        occurred_at += timedelta(seconds=random_generator.uniform(*FRAUD_CHAIN_GAP_SECONDS_RANGE))
        is_last_in_chain = chain_position == chain_length - 1
        cash_outs.append(
            _TransactionDraft(
                occurred_at=occurred_at,
                transaction_type=TransactionType.CASH_OUT,
                origin_account_id=mule_account_id,
                destination_account_id=random_generator.choice(account_pool.merchant_account_ids),
                fixed_amount=None,
                drain_fraction=FULL_DRAIN_FRACTION
                if is_last_in_chain
                else random_generator.uniform(*FRAUD_CASH_OUT_DRAIN_RANGE),
                is_fraud=True,
            )
        )
    return cash_outs


def _resolve_drafts(
    random_generator: random.Random,
    drafts: list[_TransactionDraft],
    balances: dict[str, Decimal],
) -> GeneratedStream:
    transactions: list[TransactionEvent] = []
    labels: list[FraudLabel] = []
    for index, draft in enumerate(drafts):
        transaction = _resolve_one_draft(random_generator, draft, balances, f"txn-{index:08d}")
        transactions.append(transaction)
        labels.append(_draw_label(random_generator, transaction, draft.is_fraud))
    labels.sort(key=lambda label: (label.label_available_at, label.transaction_id))
    return GeneratedStream(transactions=transactions, labels=labels)


def _resolve_one_draft(
    random_generator: random.Random,
    draft: _TransactionDraft,
    balances: dict[str, Decimal],
    transaction_id: str,
) -> TransactionEvent:
    amount = _resolve_amount(draft, balances.get(draft.origin_account_id, ZERO_BALANCE))
    origin_before, origin_after, destination_before, destination_after = _apply_balance_change(
        balances, draft, amount
    )
    ingestion_lag = timedelta(seconds=_draw_ingestion_lag_seconds(random_generator))
    return TransactionEvent(
        transaction_id=transaction_id,
        event_time=draft.occurred_at,
        ingested_at=draft.occurred_at + ingestion_lag,
        transaction_type=draft.transaction_type,
        amount=amount,
        origin_account_id=draft.origin_account_id,
        destination_account_id=draft.destination_account_id,
        origin_balance_before=origin_before,
        origin_balance_after=origin_after,
        destination_balance_before=destination_before,
        destination_balance_after=destination_after,
    )


def _resolve_amount(draft: _TransactionDraft, origin_balance_before: Decimal) -> Decimal:
    if draft.fixed_amount is not None:
        return draft.fixed_amount
    if draft.drain_fraction is None:
        raise ValueError(
            f"Draft for {draft.origin_account_id} at {draft.occurred_at.isoformat()} "
            "carries neither a fixed amount nor a drain fraction"
        )
    drained = (origin_balance_before * Decimal(str(draft.drain_fraction))).quantize(
        ONE_CENT, rounding=ROUND_DOWN
    )
    return max(drained, ONE_CENT)


def _apply_balance_change(
    balances: dict[str, Decimal], draft: _TransactionDraft, amount: Decimal
) -> tuple[Decimal, Decimal, Decimal, Decimal]:
    """Apply the draft to the balance ledger; insufficient funds leave balances unchanged.

    The unchanged-balance case mirrors the PaySim dataset, where attempted
    amounts coexist with untouched balances; the inconsistency is fraud signal,
    not an error.
    """
    origin_before = balances.get(draft.origin_account_id, ZERO_BALANCE)
    if draft.transaction_type is TransactionType.CASH_IN:
        origin_after = origin_before + amount
    elif amount <= origin_before:
        origin_after = origin_before - amount
    else:
        origin_after = origin_before
    balances[draft.origin_account_id] = origin_after

    if draft.destination_account_id.startswith(MERCHANT_ACCOUNT_PREFIX):
        return origin_before, origin_after, ZERO_BALANCE, ZERO_BALANCE
    destination_before = balances.get(draft.destination_account_id, ZERO_BALANCE)
    has_money_moved = origin_after == origin_before - amount
    destination_after = destination_before + amount if has_money_moved else destination_before
    balances[draft.destination_account_id] = destination_after
    return origin_before, origin_after, destination_before, destination_after


def _draw_ingestion_lag_seconds(random_generator: random.Random) -> float:
    drawn = INGESTION_LAG_MIN_SECONDS + random_generator.expovariate(1 / INGESTION_LAG_MEAN_SECONDS)
    return min(drawn, INGESTION_LAG_MAX_SECONDS)


def _draw_label(
    random_generator: random.Random, transaction: TransactionEvent, is_fraud: bool
) -> FraudLabel:
    return FraudLabel(
        transaction_id=transaction.transaction_id,
        is_fraud=is_fraud,
        label_available_at=transaction.event_time
        + timedelta(days=_draw_label_delay_days(random_generator)),
    )


def _draw_label_delay_days(random_generator: random.Random) -> float:
    drawn = random_generator.lognormvariate(
        math.log(LABEL_DELAY_MEDIAN_DAYS), LABEL_DELAY_LOGNORMAL_SIGMA
    )
    return min(max(drawn, LABEL_DELAY_MIN_DAYS), LABEL_DELAY_MAX_DAYS)


def _quantize_cents(value: float) -> Decimal:
    return Decimal(f"{value:.2f}")
