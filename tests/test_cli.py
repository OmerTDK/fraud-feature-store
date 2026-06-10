"""Tests for the transaction-generator command-line interface."""

from pathlib import Path

import pytest

from fraud_feature_store.cli import main
from fraud_feature_store.landing import LABELS_FILENAME, TRANSACTIONS_FILENAME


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
    main(["--seed", "7", "--accounts", "20", "--days", "3", "--output-dir", str(tmp_path)])

    captured_output = capsys.readouterr().out

    assert "transactions" in captured_output
    assert "labels" in captured_output
    assert "fraud" in captured_output


def test_cli_requires_seed(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["--output-dir", str(tmp_path)])
