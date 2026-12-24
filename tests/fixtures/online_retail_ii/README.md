# Online Retail II extract

`lines.csv` is a small extract of real bill lines from a UK online retailer, used by the API
tests and the CI container smoke test for imports, forecasts, recommendations and exports.
`items.csv` lists its six products once each, with `StockCode` and `Description` as they
appear in those lines (each product has one description there), for the catalog tests.

## Source and licence

Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5CG6D>

Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
The extract below is a subset of that dataset with the changes listed; it is not endorsed by
the dataset's creator.

## What was taken

- File: `online_retail_II.xlsx` from `online+retail+ii.zip` (zip SHA-256
  `572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb`).
- Sheet `Year 2010-2011`, bill lines with an invoice date from 2011-05-03 to 2011-08-30
  (120 days), for six products: 20725, 21212, 22386, 22993 and 82482 (sold on almost every
  trading day) and 72760B (sold on about a third of them).
- Every line of those products in that period, in the workbook's order: 2,326 lines in
  1,685 bills, including 32 cancellation lines (invoice numbers starting with `C`, negative
  quantities), which the import counts as returns.

## Changes to the source rows

- **Removed:** the `Customer ID` column, so the file holds no customer identifiers.
- **Added:** a constant `store_id` column (`UK_ONLINE`), because the retailer sells from one
  shop and the import needs a store.
- **Reformatted:** `InvoiceDate` is written as `YYYY-MM-DD HH:MM:SS` (local UK time, no offset);
  the workbook stores it as an Excel date cell.

No quantities, prices, dates or codes were edited.

## Rebuilding and checking

```bash
uv run python scripts/make_retail_fixture.py data/raw/online_retail_ii/online_retail_II.xlsx --check
```

This rebuilds the extract from the downloaded workbook and compares it byte for byte with
`lines.csv` and `items.csv` (without `--check` it rewrites both files).

## What the data shows

- **Saturdays:** the retailer does not trade on Saturdays. The period has 19 store-wide days
  without sales (17 Saturdays and 2 UK bank holidays). Undeclared, the import is rejected under
  the default closure allowance of 7. With `closed_weekdays=SAT` the 17 Saturdays are `closed`
  and the 2 bank holidays remain store gaps, within the allowance. The preview suggests `SAT`.
- **Cancellations:** cancellation bills start with `C`, and the preview suggests
  `return_bill_prefix=C`. This extract has no negative lines on other bills; the full workbook
  has some (stock adjustments), which that prefix keeps out of returns.
- **Header names:** the preview suggests the mapping for `StockCode`, `Quantity`,
  `InvoiceDate`, `Price` and `Invoice`; the import uses it when it is sent back as
  `column_mapping`.
- **Timestamps:** they have no UTC offset, so the import needs `timezone=Europe/London`.
