"""Command-line interface for generating the synthetic transaction landing zone."""

import argparse
from pathlib import Path

from fraud_feature_store.generator import GeneratorConfig, generate_stream
from fraud_feature_store.landing import write_stream_to_landing

DEFAULT_OUTPUT_DIR = Path("data/landing")
DEFAULT_CONFIG = GeneratorConfig(seed=0)


def build_argument_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the generate command."""
    parser = argparse.ArgumentParser(
        prog="generate-transactions",
        description=(
            "Generate a seeded PaySim-shaped synthetic transaction stream with a "
            "late-arriving fraud-label stream and write both to parquet."
        ),
    )
    parser.add_argument("--seed", type=int, required=True, help="random seed (required)")
    parser.add_argument(
        "--accounts",
        type=int,
        default=DEFAULT_CONFIG.account_count,
        help=f"number of customer accounts (default {DEFAULT_CONFIG.account_count})",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_CONFIG.simulation_days,
        help=f"number of simulated days (default {DEFAULT_CONFIG.simulation_days})",
    )
    parser.add_argument(
        "--transactions-per-account-per-day",
        type=int,
        default=DEFAULT_CONFIG.transactions_per_account_per_day,
        help=(
            "legitimate transactions per account per day "
            f"(default {DEFAULT_CONFIG.transactions_per_account_per_day})"
        ),
    )
    parser.add_argument(
        "--fraud-rate",
        type=float,
        default=DEFAULT_CONFIG.fraud_rate,
        help=f"share of fraudulent transactions (default {DEFAULT_CONFIG.fraud_rate})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"landing directory for the parquet files (default {DEFAULT_OUTPUT_DIR})",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    """Generate the streams and write them to the landing directory."""
    arguments = build_argument_parser().parse_args(argv)
    config = GeneratorConfig(
        seed=arguments.seed,
        account_count=arguments.accounts,
        simulation_days=arguments.days,
        transactions_per_account_per_day=arguments.transactions_per_account_per_day,
        fraud_rate=arguments.fraud_rate,
    )
    stream = generate_stream(config)
    transactions_path, labels_path = write_stream_to_landing(stream, arguments.output_dir)
    fraud_count = sum(label.is_fraud for label in stream.labels)
    print(f"Wrote {len(stream.transactions)} transactions to {transactions_path}")
    print(f"Wrote {len(stream.labels)} labels to {labels_path} ({fraud_count} fraud)")


if __name__ == "__main__":
    main()
