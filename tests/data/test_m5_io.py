"""Tests for the raw M5 readers: dtypes, validation failures, filtering and checksums."""

from pathlib import Path

import pandas as pd
import pytest

from conftest import TinyM5
from inventra.data.errors import DataValidationError
from inventra.data.m5_io import (
    file_sha256,
    iter_sales_chunks,
    read_calendar,
    read_prices,
    read_sales_header,
)


def _rewrite_sales(tiny: TinyM5, frame: pd.DataFrame) -> Path:
    frame.to_csv(tiny.sales_path, index=False)
    return tiny.sales_path


def test_calendar_loads_with_expected_dtypes(tiny_m5: TinyM5) -> None:
    """The calendar parses dates, adds an int16 day number and keeps compact int dtypes."""
    calendar = read_calendar(tiny_m5.calendar_path)
    assert len(calendar) == 150
    assert calendar["date"].dtype == "datetime64[ns]"
    assert calendar["d_num"].dtype == "int16"
    assert calendar["d_num"].tolist() == list(range(1, 151))
    assert calendar["snap_CA"].dtype == "int8"
    assert calendar["wm_yr_wk"].dtype == "int32"


def test_sales_chunks_have_compact_dtypes(tiny_m5: TinyM5) -> None:
    """Day columns are int16 and id columns categorical; chunks cover every series once."""
    chunks = list(iter_sales_chunks(tiny_m5.sales_path, chunk_rows=5))
    assert len(chunks) == 5
    combined = pd.concat([chunk.astype({"id": "str"}) for chunk in chunks], ignore_index=True)
    assert len(combined) == 24
    assert combined["id"].is_unique
    first = chunks[0]
    assert first["d_1"].dtype == "int16"
    assert first["store_id"].dtype == "category"
    assert read_sales_header(tiny_m5.sales_path).n_days == 140


def test_wrong_id_header_raises(tiny_m5: TinyM5) -> None:
    """A renamed id column is reported with the file and column name."""
    frame = tiny_m5.sales_wide.rename(columns={"dept_id": "department"})
    path = _rewrite_sales(tiny_m5, frame)
    with pytest.raises(DataValidationError, match=r"sales_train_evaluation\.csv.*'dept_id'"):
        read_sales_header(path)


def test_non_contiguous_day_columns_raise(tiny_m5: TinyM5) -> None:
    """A missing day column (d_1, d_3, ...) is rejected rather than silently shifted."""
    path = _rewrite_sales(tiny_m5, tiny_m5.sales_wide.drop(columns=["d_2"]))
    with pytest.raises(DataValidationError, match="contiguous"):
        read_sales_header(path)


def test_negative_sales_raise(tiny_m5: TinyM5) -> None:
    """A negative sales value fails the chunk check and names the day column."""
    frame = tiny_m5.sales_wide.copy()
    frame.loc[20, "d_17"] = -3
    path = _rewrite_sales(tiny_m5, frame)
    with pytest.raises(DataValidationError, match=r"'d_17'.*negative"):
        list(iter_sales_chunks(path, chunk_rows=5))


def test_bad_category_raises(tiny_m5: TinyM5) -> None:
    """An unknown cat_id is rejected by the id schema."""
    frame = tiny_m5.sales_wide.copy()
    frame.loc[3, "cat_id"] = "TOYS"
    path = _rewrite_sales(tiny_m5, frame)
    with pytest.raises(DataValidationError, match="'cat_id'"):
        list(iter_sales_chunks(path, chunk_rows=5))


def test_duplicate_ids_across_chunks_raise(tiny_m5: TinyM5) -> None:
    """Ids must be unique across the whole file, not only within one chunk."""
    frame = pd.concat([tiny_m5.sales_wide, tiny_m5.sales_wide.iloc[[0]]], ignore_index=True)
    path = _rewrite_sales(tiny_m5, frame)
    with pytest.raises(DataValidationError, match="duplicate ids"):
        list(iter_sales_chunks(path, chunk_rows=5))


def test_store_filter_keeps_only_requested_stores(tiny_m5: TinyM5) -> None:
    """Filtering inside the generator returns only the requested stores."""
    chunks = iter_sales_chunks(tiny_m5.sales_path, chunk_rows=4, stores=["TX_1"])
    stores = {str(store) for chunk in chunks for store in chunk["store_id"]}
    assert stores == {"TX_1"}


def test_prices_filtered_to_pairs(tiny_m5: TinyM5) -> None:
    """Only the requested (store, item) pairs come back, with compact dtypes."""
    pairs = tiny_m5.sales_wide.loc[[0, 1], ["store_id", "item_id"]]
    prices = read_prices(tiny_m5.prices_path, pairs, chunk_rows=50)
    found = set(zip(prices["store_id"].astype(str), prices["item_id"].astype(str), strict=True))
    expected = set(zip(pairs["store_id"], pairs["item_id"], strict=True))
    assert found == expected
    assert prices["sell_price"].dtype == "float32"
    assert prices["wm_yr_wk"].dtype == "int32"
    assert prices["store_id"].dtype == "category"


def test_negative_price_raises(tiny_m5: TinyM5) -> None:
    """A non-positive price anywhere in the file is rejected."""
    prices = pd.read_csv(tiny_m5.prices_path)
    prices.loc[7, "sell_price"] = -1.0
    prices.to_csv(tiny_m5.prices_path, index=False)
    with pytest.raises(DataValidationError, match="'sell_price'"):
        read_prices(tiny_m5.prices_path)


def test_sha256_is_stable(tiny_m5: TinyM5) -> None:
    """The streamed checksum is deterministic and changes when the file changes."""
    first = file_sha256(tiny_m5.calendar_path)
    assert first == file_sha256(tiny_m5.calendar_path)
    assert len(first) == 64
    with tiny_m5.calendar_path.open("a") as handle:
        handle.write("\n")
    assert file_sha256(tiny_m5.calendar_path) != first
