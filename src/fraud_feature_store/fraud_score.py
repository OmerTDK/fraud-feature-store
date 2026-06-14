"""Thin fraud-scoring demo consumer — exercises both serving paths end to end.

This script is the proof-of-concept consumer described in the brief.  It is
deliberately thin: the point is to show that a fraud-scoring caller can get a
feature vector from *either* path using the same feature definitions, and that
the two vectors are identical (parity).  Model quality is explicitly not the
goal.

Usage::

    uv run fraud-score \\
        --account acct-00042 \\
        --transactions data/landing/transactions.parquet \\
        --store data/online_store.duckdb \\
        --as-of 2026-02-20T00:00:00+00:00

The script:
1. Loads the feature vector from the **online store** (keyed read, ~3ms).
2. Computes the same feature vector via the **offline engine** at the same
   as-of timestamp.
3. Computes a trivial rule-based "fraud score" (log-odds of CASH_OUT share
   and 24h transaction count) from the online vector — not a trained model.
4. Prints a side-by-side comparison and flags any parity violation.
"""

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from fraud_feature_store.engine import AsOfAxis, FeatureRequest, compute_features_as_of
from fraud_feature_store.online_store import lookup

# Coefficients for the heuristic log-odds rule: lean on cash_out share, mild count boost.
_CASH_OUT_SHARE_WEIGHT = 3.0
_TXN_COUNT_WEIGHT = 0.1
_LOG_ODDS_INTERCEPT = -2.0


def _heuristic_fraud_score(features: dict[str, Any]) -> float:
    """Compute a heuristic fraud score from the feature vector.

    Not a trained model — a simple rule for demonstration.  The score is
    higher when CASH_OUT share is high and 24h transaction count is elevated.
    Returns a float in (0, 1).
    """
    cash_out_share = features.get("cash_out_share_24h") or 0.0
    txn_count_24h = features.get("txn_count_24h") or 0
    log_odds = (
        (_CASH_OUT_SHARE_WEIGHT * float(cash_out_share))
        + (_TXN_COUNT_WEIGHT * float(txn_count_24h))
        + _LOG_ODDS_INTERCEPT
    )
    return 1.0 / (1.0 + math.exp(-log_odds))


def _feature_names_from_registry() -> list[str]:
    """Return the feature column names from FEATURE_REGISTRY.

    Deriving the parity scope from the registry (not the online store row) ensures
    that a schema drift — where the store was materialized with an older registry —
    is immediately visible as a KeyError rather than a silently truncated comparison.
    """
    from fraud_feature_store.features import FEATURE_REGISTRY

    return [f.name for f in FEATURE_REGISTRY]


def _parity_check(
    online_features: dict[str, Any],
    offline_features: dict[str, Any],
    feature_names: list[str],
) -> list[str]:
    """Return a list of feature names where the two paths disagree."""
    return [
        name for name in feature_names if online_features.get(name) != offline_features.get(name)
    ]


def score_account(
    account_id: str,
    store_path: Path,
    transactions_path: Path,
    as_of: datetime,
) -> int:
    """Score one account and return an exit code (0 = parity OK, 1 = divergence).

    Args:
        account_id: The account to score.
        store_path: Path to the materialized online store DuckDB file.
        transactions_path: Landing-zone transactions parquet file.
        as_of: The timestamp to compute features as of (must match the online
            store's materialization timestamp for a parity-clean comparison).

    Returns:
        0 if online and offline feature vectors agree, 1 if they diverge.
    """
    # --- Online path: keyed read ---
    online_row = lookup(account_id, store_path)
    if online_row is None:
        print(f"Account {account_id!r} not found in online store.", file=sys.stderr)
        return 1

    store_materialized_at = online_row.get("materialized_at")
    if store_materialized_at is not None and store_materialized_at != as_of:
        print(
            f"WARNING: store materialized at {store_materialized_at.isoformat()} "
            f"but scoring as-of {as_of.isoformat()} — "
            "parity comparison may be misleading (stale store)",
            file=sys.stderr,
        )

    feature_names = _feature_names_from_registry()
    online_features = {name: online_row[name] for name in feature_names}

    # --- Offline path: as-of engine ---
    request = FeatureRequest(request_id="demo", account_id=account_id, as_of=as_of)
    offline_frame = compute_features_as_of(transactions_path, [request], AsOfAxis.INGESTED_AT)
    offline_row = offline_frame.to_pylist()[0]
    offline_features = {name: offline_row[name] for name in feature_names}

    # --- Heuristic score from the online vector ---
    score = _heuristic_fraud_score(online_features)

    # --- Side-by-side comparison ---
    print(f"Account: {account_id}")
    print(f"As-of:   {as_of.isoformat()}")
    print(f"Store:   {store_path}")
    print()
    print(f"{'Feature':<35} {'Online':>20} {'Offline':>20} {'Match':>6}")
    print("-" * 85)
    divergences = _parity_check(online_features, offline_features, feature_names)
    for name in feature_names:
        online_val = online_features.get(name)
        offline_val = offline_features.get(name)
        match_flag = "OK" if name not in divergences else "DIVERGE"
        print(f"{name:<35} {online_val!s:>20} {offline_val!s:>20} {match_flag:>6}")

    print()
    print(f"Heuristic fraud score (online features): {score:.4f}")

    if divergences:
        print(f"\nPARITY VIOLATION: {len(divergences)} feature(s) diverge — {divergences}")
        return 1

    print("Parity: OK — online and offline feature vectors are identical.")
    return 0


def _parse_aware_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp and require an explicit timezone."""
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid ISO-8601 timestamp: {raw!r}") from error
    if parsed.tzinfo is None:
        raise argparse.ArgumentTypeError(
            f"timestamp must carry an explicit timezone offset, got naive {raw!r}"
        )
    return parsed


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the fraud-score command."""
    parser = argparse.ArgumentParser(
        prog="fraud-score",
        description=(
            "Score one account via both online and offline serving paths, "
            "compare feature vectors for parity, and report a heuristic fraud score."
        ),
    )
    parser.add_argument(
        "--account",
        required=True,
        help="account ID to score",
    )
    parser.add_argument(
        "--transactions",
        type=Path,
        default=Path("data/landing/transactions.parquet"),
        help="path to the transaction parquet (default: data/landing/transactions.parquet)",
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=Path("data/online_store.duckdb"),
        help="path to the online store DuckDB file (default: data/online_store.duckdb)",
    )
    parser.add_argument(
        "--as-of",
        type=_parse_aware_timestamp,
        required=True,
        dest="as_of",
        help="scoring timestamp as ISO-8601 with timezone (required)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Entry point for the fraud-score command."""
    arguments = build_argument_parser().parse_args(argv)
    exit_code = score_account(
        account_id=arguments.account,
        store_path=arguments.store,
        transactions_path=arguments.transactions,
        as_of=arguments.as_of,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
