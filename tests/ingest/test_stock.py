"""Stock imports: series lookup, refused pairs and values."""

from datetime import date

import pytest

from inventra.ingest import ImportRejectedError, import_stock


def test_stock_import_maps_pairs_and_refuses_unknown_ones() -> None:
    lookup = {("S1", "A"): "x:S1:A", ("S1", "B"): "x:S1:B"}
    good = b"store_id,item_id,on_hand\nS1,A,4\nS1,B,0\n"
    result = import_stock(good, lookup, date(2024, 4, 9))
    assert [r["series_id"] for r in result.rows] == ["x:S1:A", "x:S1:B"]
    assert result.rows[0]["on_order"] == 0.0 and result.rows[0]["as_of_day"] == date(2024, 4, 9)
    with pytest.raises(ImportRejectedError, match="not series of this dataset"):
        import_stock(b"store_id,item_id,on_hand\nS9,A,1\n", lookup, date(2024, 4, 9))
    with pytest.raises(ImportRejectedError, match="on_hand must be a number"):
        import_stock(b"store_id,item_id,on_hand\nS1,A,-2\n", lookup, date(2024, 4, 9))
