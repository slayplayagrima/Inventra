"""End-to-end tests for `prepare` and the `inventra-data` CLI."""

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from conftest import TinyM5
from inventra.config import PipelineConfig
from inventra.data import pipeline
from inventra.data.pipeline import main, prepare
from inventra.data.schemas import FLAG_COLUMNS


def test_prepare_writes_parquet_and_manifest(tiny_m5: TinyM5) -> None:
    """A run writes both outputs, named by the dataset hash, and nothing else."""
    result = prepare(tiny_m5.settings, tiny_m5.config)
    assert result.panel_path.is_file()
    assert result.manifest_path.is_file()
    assert result.panel_path.name == f"m5_panel_{result.dataset_hash[:12]}.parquet"
    written = sorted(path.name for path in result.panel_path.parent.iterdir())
    assert written == sorted([result.panel_path.name, result.manifest_path.name])


def test_prepare_is_deterministic(tiny_m5: TinyM5) -> None:
    """Two runs give the same hash, the same Parquet bytes and the same manifest content."""
    first = prepare(tiny_m5.settings, tiny_m5.config)
    first_bytes = first.panel_path.read_bytes()
    second = prepare(tiny_m5.settings, tiny_m5.config)
    assert first.dataset_hash == second.dataset_hash
    assert second.panel_path.read_bytes() == first_bytes
    assert first.manifest["parquet"]["sha256"] == second.manifest["parquet"]["sha256"]
    strip = {key: value for key, value in first.manifest.items() if key != "created_at"}
    assert strip == {key: value for key, value in second.manifest.items() if key != "created_at"}


def test_manifest_matches_panel(tiny_m5: TinyM5) -> None:
    """Counts, sizes and flag rates in the manifest agree with the written panel."""
    result = prepare(tiny_m5.settings, tiny_m5.config)
    manifest = json.loads(result.manifest_path.read_text())
    panel = pd.read_parquet(result.panel_path)
    n_series = panel["id"].nunique()
    assert manifest["n_series"] == n_series == tiny_m5.config.n_series
    assert manifest["n_rows"] == len(panel) == n_series * manifest["n_days"]
    assert sum(manifest["counts"]["by_store"].values()) == n_series
    assert sum(manifest["counts"]["by_pattern"].values()) == n_series
    assert "insufficient" not in manifest["counts"]["by_pattern"]
    assert manifest["n_insufficient_excluded"] >= 1
    for name in FLAG_COLUMNS:
        assert manifest["flag_rates"][name] == pytest.approx(panel[name].mean(), abs=1e-6)
    assert manifest["date_range"] == {"start": "2011-01-29", "end": "2011-06-17"}
    assert {entry["name"] for entry in manifest["inputs"]} == {
        "calendar.csv",
        "sales_train_evaluation.csv",
        "sell_prices.csv",
    }


def test_config_change_gives_new_version(tiny_m5: TinyM5) -> None:
    """Changing the config changes the dataset hash, so versions never overwrite each other."""
    first = prepare(tiny_m5.settings, tiny_m5.config)
    second = prepare(tiny_m5.settings, tiny_m5.config.model_copy(update={"seed": 8}))
    assert first.dataset_hash != second.dataset_hash


def test_cli_runs_end_to_end(
    tiny_m5: TinyM5, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI succeeds and prints both output paths (defaults swapped for the tiny data)."""

    def tiny_config(**overrides: Any) -> PipelineConfig:
        return tiny_m5.config.model_copy(update=overrides)

    monkeypatch.setattr(pipeline, "PipelineConfig", tiny_config)
    code = main(["prepare", "--data-dir", str(tiny_m5.data_dir), "--n-series", "6", "--seed", "3"])
    assert code == 0
    out = capsys.readouterr().out
    assert "panel:" in out and "manifest:" in out


def test_cli_missing_files_exits_nonzero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With no raw files the CLI fails cleanly and says which files are missing."""
    code = main(["prepare", "--data-dir", str(tmp_path)])
    assert code == 1
    err = capsys.readouterr().err
    assert "missing input file(s)" in err
    assert "sales_train_evaluation.csv" in err


def test_cli_reports_invalid_data(tiny_m5: TinyM5, capsys: pytest.CaptureFixture[str]) -> None:
    """Bad input data gives a non-zero exit and a message naming the file and column."""
    calendar = pd.read_csv(tiny_m5.calendar_path)
    calendar.loc[4, "wday"] = 9
    calendar.to_csv(tiny_m5.calendar_path, index=False)
    code = main(["prepare", "--data-dir", str(tiny_m5.data_dir)])
    assert code == 1
    err = capsys.readouterr().err
    assert "calendar.csv" in err and "'wday'" in err
