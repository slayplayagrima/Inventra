"""Tests for the single model-selection layer."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from inventra.models.selection import ModelSelection, build_forecaster


def test_kalman_is_the_default_for_every_segment() -> None:
    """Out of the box every segment, including unknown ones, uses Kalman LL+S7."""
    selection = ModelSelection()
    for segment in ("smooth", "erratic", "intermittent", "lumpy", "insufficient", "whatever"):
        assert selection.model_for(segment) == "kalman_ll_s7"
    assert selection.models_in_use() == ["kalman_ll_s7"]


def test_lightgbm_for_smooth_is_opt_in() -> None:
    """Turning the flag on routes only smooth series to LightGBM."""
    selection = ModelSelection(lightgbm_for_smooth=True)
    assert selection.model_for("smooth") == "lightgbm"
    assert selection.model_for("intermittent") == "kalman_ll_s7"
    assert selection.models_in_use() == ["kalman_ll_s7", "lightgbm"]


def test_overrides_and_validation() -> None:
    """Overrides win; unknown segments or model names are rejected."""
    assert ModelSelection(overrides={"lumpy": "sba"}).model_for("lumpy") == "sba"
    with pytest.raises(ValidationError, match="unknown segments"):
        ModelSelection(overrides={"seasonal": "sba"})
    with pytest.raises(ValidationError):
        ModelSelection(default="prophet")  # type: ignore[arg-type]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    """A saved selection reloads unchanged."""
    selection = ModelSelection(lightgbm_for_smooth=True, overrides={"lumpy": "sba"})
    selection.save(tmp_path / "selection.json")
    assert ModelSelection.load(tmp_path / "selection.json") == selection


def test_build_forecaster_names() -> None:
    """Each model name builds a forecaster with that name; unknown names fail."""
    for name in ("kalman_ll_s7", "sba", "lightgbm"):
        assert build_forecaster(name).name == name  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown model"):
        build_forecaster("prophet")  # type: ignore[arg-type]
