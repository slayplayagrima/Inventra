"""Build the Online Retail II test fixture from the UCI workbook (rows are copied, not edited).

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D. Licence: CC BY 4.0. The workbook is downloaded to
data/raw/online_retail_ii/ (never committed); only the small extract written here is.

The extract keeps every bill line of six products from the sheet "Year 2010-2011" between
2011-05-03 and 2011-08-30, in the workbook's order. Changes to the source rows:

- the `Customer ID` column is dropped (the fixture holds no customer identifiers);
- a constant `store_id` column is added, because the retailer sells from one shop and the
  import needs a store;
- `InvoiceDate` is written as `YYYY-MM-DD HH:MM:SS` (the workbook stores Excel date cells).

It also writes `items.csv`: each of the six products once, with its `StockCode` and
`Description` as they appear in those lines (each product has a single description there).

Usage:
    uv run python scripts/make_retail_fixture.py data/raw/online_retail_ii/online_retail_II.xlsx
    uv run python scripts/make_retail_fixture.py WORKBOOK --check   # compare with the fixtures
"""

import argparse
import io
import sys
from pathlib import Path

import pandas as pd

SHEET = "Year 2010-2011"
FIRST_DAY = pd.Timestamp("2011-05-03")
LAST_DAY = pd.Timestamp("2011-08-30")
# Five products sold on (almost) every trading day and one sold on about a third of them.
STOCK_CODES = ("20725", "21212", "22386", "22993", "82482", "72760B")
STORE_ID = "UK_ONLINE"
COLUMNS = ("Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Country")
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/online_retail_ii/lines.csv"
ITEMS = FIXTURE.with_name("items.csv")


def extract(workbook: Path) -> bytes:
    """The fixture's CSV bytes, built from the workbook."""
    sheet = pd.read_excel(
        workbook,
        sheet_name=SHEET,
        dtype={"Invoice": str, "StockCode": str, "Description": str, "Country": str},
    )
    day = sheet["InvoiceDate"].dt.normalize()
    keep = sheet["StockCode"].isin(STOCK_CODES) & (day >= FIRST_DAY) & (day <= LAST_DAY)
    rows = sheet.loc[keep, list(COLUMNS)].copy()
    rows["InvoiceDate"] = rows["InvoiceDate"].dt.strftime("%Y-%m-%d %H:%M:%S")
    rows["store_id"] = STORE_ID
    return rows.to_csv(index=False, lineterminator="\n").encode()


def items(lines: bytes) -> bytes:
    """The items file: one row per product of the extract, in StockCode order."""
    frame = pd.read_csv(io.BytesIO(lines), dtype=str, keep_default_na=False)
    names = frame.groupby("StockCode")["Description"].unique()
    several = names[names.map(len) > 1]
    if not several.empty:
        raise SystemExit(f"products with more than one description: {list(several.index)}")
    out = pd.DataFrame({"StockCode": names.index, "Description": names.map(lambda v: v[0])})
    return out.to_csv(index=False, lineterminator="\n").encode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workbook", type=Path)
    parser.add_argument("--check", action="store_true", help="compare instead of writing")
    args = parser.parse_args(argv)
    built = extract(args.workbook)
    outputs = {FIXTURE: built, ITEMS: items(built)}
    if args.check:
        ok = True
        for path, data in outputs.items():
            same = path.exists() and path.read_bytes() == data
            ok &= same
            rows = data.count(b"\n") - 1
            print(f"{'identical' if same else 'DIFFERENT'}: {path.name}, {rows} rows")
        return 0 if ok else 1
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    for path, data in outputs.items():
        path.write_bytes(data)
        print(f"wrote {data.count(b'\n') - 1} rows ({len(data):,} bytes) to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
