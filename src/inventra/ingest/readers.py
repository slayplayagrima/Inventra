"""Reading uploads as text tables: CSV (encoding and delimiter detection) and Excel .xlsx.

Every cell is returned as a string, so validation happens in one place (`ingest.sales`).

- **CSV:** decoded as UTF-8 (with or without a byte-order mark), falling back to Windows-1252
  for files that are not valid UTF-8. The delimiter is the one of `,` `;` tab `|` that occurs
  most often in the header line (quoted text ignored); comma when there is none.
- **Excel:** `.xlsx` only, first sheet unless `sheet` names one. Old `.xls` files are refused.
  Before parsing, the archive's uncompressed size is checked (`max_uncompressed_bytes`), which
  stops zip bombs; XML is parsed through `defusedxml` (openpyxl uses it when installed), which
  stops entity-expansion attacks. Date cells become ISO strings (`YYYY-MM-DD`, or
  `YYYY-MM-DD HH:MM:SS` when they carry a time); whole-number cells lose their `.0`.
"""

import io
import re
import warnings
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

import pandas as pd

from inventra.ingest.common import ImportRejectedError

XLSX_MAGIC = b"PK\x03\x04"
XLS_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
DELIMITERS = (",", ";", "\t", "|")
DELIMITER_NAMES = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}
MAX_UNCOMPRESSED_BYTES = 256 * 2**20
_QUOTED = re.compile(r'"[^"]*"')


@dataclass(frozen=True)
class Table:
    """The header and (optionally) rows of an upload, all as strings."""

    header: list[str]
    frame: pd.DataFrame
    info: dict[str, Any]


def file_type(raw: bytes) -> str:
    """'xlsx' or 'csv' (by content, not by file name); old .xls is refused."""
    if raw.startswith(XLS_MAGIC):
        raise ImportRejectedError(
            "Excel 97-2003 (.xls) files are not supported; save the sheet as .xlsx or CSV"
        )
    return "xlsx" if raw.startswith(XLSX_MAGIC) else "csv"


def _decode(raw: bytes) -> tuple[str, str]:
    try:
        return raw.decode("utf-8-sig"), "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8"
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp1252"), "cp1252"
    except UnicodeDecodeError as exc:
        raise ImportRejectedError(
            "file is not readable text: it is neither UTF-8 nor Windows-1252"
        ) from exc


def _delimiter(text: str) -> str:
    first = text.split("\n", 1)[0]
    unquoted = _QUOTED.sub("", first)
    counts = {d: unquoted.count(d) for d in DELIMITERS}
    best = max(DELIMITERS, key=lambda d: counts[d])
    return best if counts[best] > 0 else ","


def _read_csv(raw: bytes, usecols: Callable[[str], bool] | None, nrows: int | None) -> Table:
    text, encoding = _decode(raw)
    delimiter = _delimiter(text)
    info = {
        "file_type": "csv",
        "encoding": encoding,
        "delimiter": DELIMITER_NAMES[delimiter],
    }
    try:
        header = [str(c) for c in pd.read_csv(io.StringIO(text), sep=delimiter, nrows=0).columns]
        if nrows == 0:
            return Table(header, pd.DataFrame(columns=header, dtype=str), info)
        frame = pd.read_csv(
            io.StringIO(text),
            sep=delimiter,
            dtype=str,
            keep_default_na=False,
            usecols=usecols,
            nrows=nrows,
        )
    except (ValueError, pd.errors.ParserError) as exc:
        raise ImportRejectedError(f"file is not a readable CSV: {exc}") from exc
    return Table(header, frame, info)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, datetime):
        if value.time() == time(0, 0):
            return value.strftime("%Y-%m-%d")
        return value.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(value, date):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else repr(value)
    return str(value).strip()


def _read_xlsx(
    raw: bytes,
    sheet: str | None,
    usecols: Callable[[str], bool] | None,
    nrows: int | None,
    max_uncompressed_bytes: int,
) -> Table:
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
        total = sum(member.file_size for member in archive.infolist())
    except zipfile.BadZipFile as exc:
        raise ImportRejectedError("file is not a readable .xlsx workbook") from exc
    if total > max_uncompressed_bytes:
        raise ImportRejectedError(
            f"workbook expands to {total:,} bytes, above the limit of {max_uncompressed_bytes:,}",
            {"uncompressed_bytes": total, "max_uncompressed_bytes": max_uncompressed_bytes},
        )
    import openpyxl
    from openpyxl.xml import DEFUSEDXML

    if not DEFUSEDXML:  # pragma: no cover - defusedxml is a declared dependency
        raise ImportRejectedError("Excel imports are disabled: defusedxml is not installed")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            book = openpyxl.load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    except Exception as exc:
        raise ImportRejectedError(f"file is not a readable .xlsx workbook: {exc}") from exc
    try:
        names = list(book.sheetnames)
        if sheet is not None and sheet not in names:
            raise ImportRejectedError("sheet not found in the workbook", {"sheets": names[:50]})
        chosen = sheet if sheet is not None else names[0]
        rows = book[chosen].iter_rows(values_only=True)
        first = next(rows, None)
        if first is None:
            raise ImportRejectedError("the sheet is empty", {"sheet": chosen})
        header = [_cell(v) for v in first]
        while header and header[-1] == "":
            header.pop()
        if len(set(header)) != len(header) or "" in header:
            raise ImportRejectedError(
                "the header row must have distinct, non-empty column names", {"header": header}
            )
        width = len(header)
        data: list[list[str]] = []
        if nrows != 0:
            for values in rows:
                cells = [_cell(v) for v in values[:width]]
                cells += [""] * (width - len(cells))
                if all(c == "" for c in cells):
                    continue
                data.append(cells)
                if nrows is not None and len(data) >= nrows:
                    break
    finally:
        book.close()
    frame = pd.DataFrame(data, columns=header, dtype=str)
    if usecols is not None:
        frame = frame[[c for c in header if usecols(c)]]
    info = {"file_type": "xlsx", "sheet": chosen, "sheets": names[:50]}
    return Table(header, frame, info)


def read_table(
    raw: bytes,
    *,
    sheet: str | None = None,
    usecols: Callable[[str], bool] | None = None,
    nrows: int | None = None,
    max_uncompressed_bytes: int = MAX_UNCOMPRESSED_BYTES,
) -> Table:
    """Read an upload. `nrows=0` reads the header only; `usecols` filters columns by name."""
    if not raw or raw.isspace():
        raise ImportRejectedError("file is empty")
    if file_type(raw) == "xlsx":
        return _read_xlsx(raw, sheet, usecols, nrows, max_uncompressed_bytes)
    if sheet is not None:
        raise ImportRejectedError("sheet applies to .xlsx workbooks only; this file is a CSV")
    return _read_csv(raw, usecols, nrows)
