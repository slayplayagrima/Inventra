"""Model selection: the single place that decides which forecaster serves which segment.

The first hosted version uses the Kalman local level + weekly seasonal model (`kalman_ll_s7`)
for every segment. LightGBM for smooth series is an opt-in candidate (Step 5 results: modest
advantage, smooth series only), enabled with `lightgbm_for_smooth=True`. Callers (the inventory
study now, the API later) ask this module; no selection logic lives anywhere else.
"""

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from inventra.data.profiling import PATTERNS
from inventra.evaluation.backtest import Forecaster

ModelName = Literal["kalman_ll_s7", "sba", "lightgbm"]
DEFAULT_MODEL: ModelName = "kalman_ll_s7"
SEGMENTS: tuple[str, ...] = tuple(p for p in PATTERNS if p != "insufficient")


class ModelSelection(BaseModel):
    """Which model serves each demand segment."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    default: ModelName = DEFAULT_MODEL
    lightgbm_for_smooth: bool = False
    overrides: dict[str, ModelName] = {}

    @model_validator(mode="after")
    def _check_segments(self) -> Self:
        unknown = sorted(set(self.overrides) - set(SEGMENTS))
        if unknown:
            raise ValueError(f"unknown segments {unknown}; expected {list(SEGMENTS)}")
        return self

    def model_for(self, segment: str) -> ModelName:
        """Model serving `segment` (unknown or insufficient segments get the default)."""
        if segment in self.overrides:
            return self.overrides[segment]
        if segment == "smooth" and self.lightgbm_for_smooth:
            return "lightgbm"
        return self.default

    def models_in_use(self) -> list[ModelName]:
        """Distinct models needed to serve every segment."""
        return sorted({self.model_for(segment) for segment in (*SEGMENTS, "insufficient")})

    def check_supported(self, *, has_missing_days: bool) -> None:
        """Refuse model choices the data cannot support.

        LightGBM builds lag and rolling features over a contiguous daily history and has not been
        tested with masked missing days, so it is refused for datasets that have any.
        """
        if has_missing_days and "lightgbm" in self.models_in_use():
            raise ValueError(
                "LightGBM is not supported for datasets with missing days; "
                "use the Kalman LL+S7 default"
            )

    def save(self, path: Path) -> None:
        """Write the selection as JSON."""
        path.write_text(self.model_dump_json(indent=2) + "\n")

    @classmethod
    def load(cls, path: Path) -> "ModelSelection":
        """Read a selection written by `save`."""
        return cls.model_validate_json(path.read_text())


def build_forecaster(name: ModelName, **kwargs: object) -> Forecaster:
    """Construct the forecaster for a model name."""
    if name == "kalman_ll_s7":
        from inventra.models.kalman import make_kalman

        return make_kalman("ll_s7", "empirical", name="kalman_ll_s7")
    if name == "sba":
        from inventra.models.intermittent import make_forecaster

        params = kwargs.get("params")
        return make_forecaster("sba", params if isinstance(params, dict) else None)
    if name == "lightgbm":
        from inventra.models.lightgbm_model import LightGBMForecaster

        return LightGBMForecaster()
    raise ValueError(f"unknown model {name!r}")


__all__ = ["DEFAULT_MODEL", "ModelSelection", "build_forecaster"]
