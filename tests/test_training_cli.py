"""Tests for the training-set builder command-line interface."""

from pathlib import Path

import pyarrow.parquet as pq
import pytest

from fraud_feature_store.cli import main as generate_main
from fraud_feature_store.training_cli import main as build_training_set_main

CUTOFF = "2026-02-01T00:00:00+00:00"


@pytest.fixture(scope="module")
def landing_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("landing")
    generate_main(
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
            str(directory),
        ]
    )
    return directory


def test_cli_writes_the_training_frame_to_the_output_path(
    landing_dir: Path, tmp_path: Path
) -> None:
    output_path = tmp_path / "training" / "training_set.parquet"

    build_training_set_main(
        [
            "--landing-dir",
            str(landing_dir),
            "--cutoff",
            CUTOFF,
            "--output",
            str(output_path),
        ]
    )

    frame = pq.read_table(output_path)
    assert frame.num_rows > 0
    assert "txn_count_1h" in frame.column_names
    assert "is_fraud" in frame.column_names


def test_cli_reports_quantified_outcomes(
    landing_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output_path = tmp_path / "training_set.parquet"

    build_training_set_main(
        [
            "--landing-dir",
            str(landing_dir),
            "--cutoff",
            CUTOFF,
            "--output",
            str(output_path),
        ]
    )

    output_lines = capsys.readouterr().out.splitlines()
    written_rows = pq.read_table(output_path).num_rows

    assert output_lines[0] == f"Wrote {written_rows} training rows to {output_path}"
    assert output_lines[1].startswith(f"Leakage check at cutoff {CUTOFF}: naive label join")
    assert output_lines[2].startswith("Computed 9 features per row in ")
    assert output_lines[2].endswith("s")


def test_cli_rejects_a_cutoff_without_timezone(landing_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_training_set_main(
            [
                "--landing-dir",
                str(landing_dir),
                "--cutoff",
                "2026-02-01T00:00:00",
                "--output",
                str(tmp_path / "training_set.parquet"),
            ]
        )


def test_cli_requires_cutoff(landing_dir: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        build_training_set_main(
            [
                "--landing-dir",
                str(landing_dir),
                "--output",
                str(tmp_path / "training_set.parquet"),
            ]
        )
