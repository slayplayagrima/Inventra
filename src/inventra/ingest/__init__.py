"""Client imports: reading uploads (CSV or .xlsx), column mapping, sales and stock validation.

See `inventra.ingest.sales` for the sales rules (formats, returns, units, dates, timezones and
missing days), `inventra.ingest.catalog` and `inventra.ingest.supply` for catalog and supply
files, and docs/data-contract.md for what each file must contain.
"""

from inventra.ingest.catalog import CatalogRows, parse_aliases, parse_items
from inventra.ingest.common import DATE_FORMATS, DateFormat, ImportLimits, ImportRejectedError
from inventra.ingest.sales import (
    MissingDayPolicy,
    SalesFormat,
    SalesImport,
    import_sales,
    preview_sales,
)
from inventra.ingest.stock import StockImport, import_stock
from inventra.ingest.supply import (
    parse_open_orders,
    parse_stock_counts,
    parse_supplier_items,
    parse_suppliers,
)

__all__ = [
    "DATE_FORMATS",
    "CatalogRows",
    "DateFormat",
    "ImportLimits",
    "ImportRejectedError",
    "MissingDayPolicy",
    "SalesFormat",
    "SalesImport",
    "StockImport",
    "import_sales",
    "import_stock",
    "parse_aliases",
    "parse_items",
    "parse_open_orders",
    "parse_stock_counts",
    "parse_supplier_items",
    "parse_suppliers",
    "preview_sales",
]
