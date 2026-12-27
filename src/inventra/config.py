"""Runtime settings and data pipeline configuration.

`Settings` holds machine-specific values (paths, log level) read from the environment with the
`INVENTRA_` prefix or a local `.env` file. `PipelineConfig` holds the parameters that decide what
data the pipeline produces; it is frozen and fully serialisable, and its JSON form feeds the
dataset hash, so any change to it yields a new dataset version.
"""

import logging
import re
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_STORE_PATTERN = re.compile(r"^(CA|TX|WI)_\d+$")


class Settings(BaseSettings):
    """Environment-driven settings for local paths and logging."""

    model_config = SettingsConfigDict(env_prefix="INVENTRA_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    log_level: str = "INFO"
    database_url: str = "sqlite:///data/inventra.db"
    artifacts_dir: Path = Path("artifacts")
    api_key: SecretStr | None = None
    cors_origins: list[str] = []
    max_upload_mb: int = Field(default=50, ge=1)
    max_import_rows: int = Field(default=1_000_000, ge=1)
    max_panel_rows: int = Field(default=3_000_000, ge=1)
    closure_day_allowance: int = Field(default=7, ge=0)
    max_missing_share: float = Field(default=0.20, ge=0.0, le=1.0)
    min_observed_days: int = Field(default=56, ge=1)
    # web app: where the built single-page app is (none: the API only), sign-in cookie and CSP
    web_dist: Path | None = None
    session_hours: float = Field(default=12.0, gt=0.0, le=24 * 7)
    cookie_secure: bool = True
    frame_ancestors: str = "'self'"

    @field_validator("log_level")
    @classmethod
    def _check_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in logging.getLevelNamesMapping():
            raise ValueError(f"unknown log level {value!r}")
        return level

    @property
    def raw_m5_dir(self) -> Path:
        """Directory holding the original, unedited M5 CSV files."""
        return self.data_dir / "raw" / "m5"

    @property
    def processed_dir(self) -> Path:
        """Directory where versioned pipeline outputs are written."""
        return self.data_dir / "processed"


class PipelineConfig(BaseModel):
    """Parameters that determine the prepared dataset.

    Defaults target an 8 GB machine: three stores (one per state) and a 500-series sample.
    `profile_end_day` defaults to 1773 = 1941 - 6 * 28, the last day before the first planned
    backtest origin, so demand profiling (and therefore sampling) never sees evaluation data.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    stores: tuple[str, ...] = ("CA_1", "TX_1", "WI_1")
    n_series: int = Field(default=500, ge=1)
    seed: int = Field(default=42, ge=0)
    profile_end_day: int = Field(default=1773, ge=2)
    chunk_rows: int = Field(default=2000, ge=1, le=100_000)
    stockout_min_run: int = Field(default=7, ge=2)
    stockout_prob_threshold: float = Field(default=1e-3, gt=0.0, lt=1.0)
    rate_window_days: int = Field(default=56, ge=1)

    @field_validator("stores")
    @classmethod
    def _check_stores(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("at least one store is required")
        if len(set(value)) != len(value):
            raise ValueError("stores must not repeat")
        bad = [store for store in value if not _STORE_PATTERN.match(store)]
        if bad:
            raise ValueError(f"store ids must look like 'CA_1', got {bad}")
        return value

    @model_validator(mode="after")
    def _check_window_fits(self) -> Self:
        if self.rate_window_days >= self.profile_end_day:
            raise ValueError("rate_window_days must be shorter than profile_end_day")
        return self
