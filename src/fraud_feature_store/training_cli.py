"""Command-line interface for building the leakage-free training set."""

import argparse
import time
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

from fraud_feature_store.landing import LABELS_FILENAME, TRANSACTIONS_FILENAME
from fraud_feature_store.training import build_leaky_training_set, build_training_set

DEFAULT_LANDING_DIR = Path("data/landing")
DEFAULT_OUTPUT_PATH = Path("data/training/training_set.parquet")


def parse_aware_cutoff(raw_cutoff: str) -> datetime:
    """Parse an ISO-8601 cutoff and require an explicit timezone."""
    try:
        cutoff = datetime.fromisoformat(raw_cutoff)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid ISO-8601 timestamp: {raw_cutoff!r}") from error
    if cutoff.tzinfo is None:
        raise argparse.ArgumentTypeError(
            f"cutoff must carry an explicit timezone offset, got naive {raw_cutoff!r}"
        )
    return cutoff


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the build-training-set command."""
    parser = argparse.ArgumentParser(
        prog="build-training-set",
        description=(
            "Build the leakage-free training frame: features as of each transaction's "
            "event_time on the knowability axis, labels joined only where "
            "label_available_at <= the training-run cutoff."
        ),
    )
    parser.add_argument(
        "--cutoff",
        type=parse_aware_cutoff,
        required=True,
        help="training-run cutoff as ISO-8601 with timezone (required)",
    )
    parser.add_argument(
        "--landing-dir",
        type=Path,
        default=DEFAULT_LANDING_DIR,
        help=f"landing directory with the parquet streams (default {DEFAULT_LANDING_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"output parquet path for the training frame (default {DEFAULT_OUTPUT_PATH})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Build the training frame, write it, and report the leakage delta."""
    arguments = build_argument_parser().parse_args(argv)
    transactions_path = arguments.landing_dir / TRANSACTIONS_FILENAME
    labels_path = arguments.landing_dir / LABELS_FILENAME

    build_started_at = time.perf_counter()
    frame = build_training_set(transactions_path, labels_path, arguments.cutoff)
    build_seconds = time.perf_counter() - build_started_at

    leaky_frame = build_leaky_training_set(transactions_path, labels_path, arguments.cutoff)
    leaked_row_count = leaky_frame.num_rows - frame.num_rows
    leaked_ids = set(leaky_frame.column("transaction_id").to_pylist()) - set(
        frame.column("transaction_id").to_pylist()
    )
    leaked_fraud_count = sum(
        row["is_fraud"] for row in leaky_frame.to_pylist() if row["transaction_id"] in leaked_ids
    )

    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(frame, arguments.output)

    feature_count = len(frame.column_names) - len(
        ("transaction_id", "account_id", "event_time", "is_fraud", "label_available_at")
    )
    print(f"Wrote {frame.num_rows} training rows to {arguments.output}")
    print(
        f"Leakage check at cutoff {arguments.cutoff.isoformat()}: naive label join "
        f"would add {leaked_row_count} rows whose labels were not yet available "
        f"({leaked_fraud_count} fraud verdicts from the future)"
    )
    print(f"Computed {feature_count} features per row in {build_seconds:.2f}s")


if __name__ == "__main__":
    main()
