"""Shared pieces of the importers: the rejection error, limits and value parsers."""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from inventra.config import Settings

REPORT_SAMPLE = 50
ID_LIMITS = {
    "store_id": 20,
    "item_id": 60,
    "dept_id": 40,
    "cat_id": 40,
    "state_id": 10,
    "supplier_id": 40,
    "alias_code": 60,
    "order_ref": 60,
}
DateFormat = Literal[
    "YYYY-MM-DD", "DD/MM/YYYY", "MM/DD/YYYY", "DD-MM-YYYY", "DD.MM.YYYY", "YYYY/MM/DD"
]
DATE_FORMATS: dict[str, str] = {
    "YYYY-MM-DD": "%Y-%m-%d",
    "DD/MM/YYYY": "%d/%m/%Y",
    "MM/DD/YYYY": "%m/%d/%Y",
    "DD-MM-YYYY": "%d-%m-%Y",
    "DD.MM.YYYY": "%d.%m.%Y",
    "YYYY/MM/DD": "%Y/%m/%d",
}
_DAY_FIRST_OR_MONTH_FIRST = r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{4}$"


class ImportRejectedError(ValueError):
    """The file was refused. `details` explains why (safe to show to the client)."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.details = details or {}


@dataclass(frozen=True)
class ImportLimits:
    """Thresholds that decide whether an import is accepted (part of the dataset hash)."""

    max_import_rows: int = 1_000_000
    max_panel_rows: int = 3_000_000
    closure_day_allowance: int = 7
    max_missing_share: float = 0.20

    @classmethod
    def from_settings(cls, settings: Settings) -> "ImportLimits":
        """Limits configured for this deployment."""
        return cls(
            max_import_rows=settings.max_import_rows,
            max_panel_rows=settings.max_panel_rows,
            closure_day_allowance=settings.closure_day_allowance,
            max_missing_share=settings.max_missing_share,
        )


def sample(values: Any) -> list[str]:
    """The first `REPORT_SAMPLE` values as strings."""
    return [str(v) for v in list(values)[:REPORT_SAMPLE]]


def bad_rows(mask: pd.Series) -> list[int]:
    """1-based data-row numbers (header excluded) where `mask` is true."""
    return [int(i) + 1 for i in np.flatnonzero(mask.to_numpy())[:REPORT_SAMPLE]]


def check_ids(frame: pd.DataFrame) -> None:
    """Strip identifiers in place; refuse empty, over-long or ':'-containing ones."""
    for name, limit in ID_LIMITS.items():
        if name not in frame:
            continue
        values = frame[name].str.strip()
        bad = (values == "") | (values.str.len() > limit) | values.str.contains(":", regex=False)
        if bad.any():
            raise ImportRejectedError(
                f"{name} must be 1-{limit} characters without ':'", {"rows": bad_rows(bad)}
            )
        frame[name] = values


def parse_dates(values: pd.Series, name: str, date_format: str | None = None) -> pd.Series:
    """Dates as timestamps. ISO (YYYY-MM-DD) is always accepted; other formats only if named.

    A date such as 03/04/2025 reads as 3 April or 4 March depending on the convention, so
    non-ISO dates are never guessed.
    """
    clean = values.str.strip()
    parsed = pd.to_datetime(clean, format="%Y-%m-%d", errors="coerce")
    if date_format is not None and date_format != "YYYY-MM-DD":
        other = pd.to_datetime(clean, format=DATE_FORMATS[date_format], errors="coerce")
        parsed = parsed.fillna(other)
    bad = parsed.isna()
    if bad.any():
        if date_format is None:
            message = f"{name} must be a date in YYYY-MM-DD format"
            if clean[bad].str.match(_DAY_FIRST_OR_MONTH_FIRST).any():
                message += (
                    "; dates like 03/04/2025 are ambiguous, so pass date_format "
                    "(for example DD/MM/YYYY)"
                )
        else:
            message = f"{name} must be a date in {date_format} or YYYY-MM-DD format"
        raise ImportRejectedError(message, {"rows": bad_rows(bad)})
    return parsed


def parse_number(values: pd.Series, name: str, *, signed: bool = False) -> pd.Series:
    """Finite numbers (negative ones only when `signed`)."""
    parsed = pd.to_numeric(values.str.strip(), errors="coerce")
    bad = parsed.isna() | ~np.isfinite(parsed)
    if not signed:
        bad |= parsed < 0
    if bad.any():
        kind = "a number" if signed else "a number >= 0"
        raise ImportRejectedError(f"{name} must be {kind}", {"rows": bad_rows(bad)})
    return parsed.astype("float64")


def parse_non_negative(values: pd.Series, name: str, *, integer: bool) -> pd.Series:
    """Numbers >= 0, whole when `integer`."""
    parsed = pd.to_numeric(values.str.strip(), errors="coerce")
    bad = parsed.isna() | (parsed < 0) | ~np.isfinite(parsed)
    if integer:
        bad |= parsed.fillna(0) % 1 != 0
    if bad.any():
        kind = "a whole number" if integer else "a number"
        raise ImportRejectedError(f"{name} must be {kind} >= 0", {"rows": bad_rows(bad)})
    return parsed.astype("float64")
