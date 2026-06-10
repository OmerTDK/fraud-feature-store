"""Tests for the transaction-generator command-line interface."""

from pathlib import Path

import pytest

from fraud_feature_store.cli import main
from fraud_feature_store.landing import LABELS_FILENAME, TRANSACTIONS_FILENAME

EXPECTED_ROW_COUNT = 123
EXPECTED_FRAUD_COUNT = 3


def test_cli_writes_parquet_files_to_output_dir(tmp_path: Path) -> None:
    output_dir = tmp_path / "landing"

    main(
        [
            "--seed",
            "7",
            "--accounts",
            "20",
            "--days",
            "3",
            "--output-dir",
            str(output_dir),
        ]
    )

    assert (output_dir / TRANSACTIONS_FILENAME).is_file()
    assert (output_dir / LABELS_FILENAME).is_file()


def test_cli_reports_row_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    main(
        [
            "--seed",
            "7",
            "--accounts",
            "20",
            "--days",
            "3",
            "--fraud-rate",
            "0.01",
            "--output-dir",
            str(tmp_path),
        ]
    )

    output_lines = capsys.readouterr().out.splitlines()

    assert output_lines == [
        f"Wrote {EXPECTED_ROW_COUNT} transactions to {tmp_path / TRANSACTIONS_FILENAME}",
        f"Wrote {EXPECTED_ROW_COUNT} labels to {tmp_path / LABELS_FILENAME} "
        f"({EXPECTED_FRAUD_COUNT} fraud)",
    ]


def test_cli_requires_seed(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--output-dir", str(tmp_path)])
