"""Items and SKU aliases: the real Online Retail II items plus hand-written edge cases."""

from pathlib import Path

import pytest

from inventra.ingest import ImportRejectedError, parse_aliases, parse_items

ROOT = Path(__file__).resolve().parents[2]
ITEMS = ROOT / "tests" / "fixtures" / "online_retail_ii" / "items.csv"
ALIASES = Path(__file__).parent / "fixtures" / "catalog" / "item_aliases.csv"
RETAIL_ITEMS = {"20725", "21212", "22386", "22993", "72760B", "82482"}
ITEM_MAPPING = {"item_id": "StockCode", "name": "Description"}


def _items(body: bytes, **kwargs: object) -> object:
    args: dict[str, object] = {"series_units": {}, "alias_codes": set()}
    args.update(kwargs)
    return parse_items(body, **args)  # type: ignore[arg-type]


def test_the_real_items_file_reads_with_a_mapping() -> None:
    parsed = parse_items(
        ITEMS.read_bytes(),
        series_units={"20725": {"piece"}},
        alias_codes=set(),
        column_mapping=ITEM_MAPPING,
    )
    assert {r["item_id"] for r in parsed.rows} == RETAIL_ITEMS
    first = parsed.rows[0]
    assert first == {
        "item_id": "20725",
        "name": "LUNCH BAG RED RETROSPOT",
        "unit": "piece",
        "dept_id": None,
        "cat_id": None,
        "status": "active",
    }
    assert parsed.report["items_by_unit"] == {"piece": 6}
    assert len(parsed.content_sha256) == 64


def test_units_status_and_names_are_checked() -> None:
    good = _items(b"item_id,name,unit,status\nA,Rice,KG,\nB,Oil,litre,discontinued\n")
    assert [(r["unit"], r["status"]) for r in good.rows] == [  # type: ignore[attr-defined]
        ("kg", "active"),
        ("l", "discontinued"),
    ]
    with pytest.raises(ImportRejectedError, match="write kg or l") as info:
        _items(b"item_id,name,unit\nA,Rice,g\n")
    assert info.value.details["rows"] == [1]
    with pytest.raises(ImportRejectedError, match="status"):
        _items(b"item_id,name,status\nA,Rice,gone\n")
    with pytest.raises(ImportRejectedError, match="name must not be empty"):
        _items(b"item_id,name\nA,\n")
    with pytest.raises(ImportRejectedError, match="duplicate item_id") as info:
        _items(b"item_id,name\nA,x\nB,y\nA,z\n")
    assert info.value.details["rows"] == [1, 3]


def test_a_unit_must_match_the_unit_in_sales_history() -> None:
    with pytest.raises(ImportRejectedError, match="unit differs") as info:
        _items(b"item_id,name,unit\nA,Rice,piece\n", series_units={"A": {"kg"}})
    assert info.value.details["items"] == {"A": ["kg"]}


def test_an_alias_code_cannot_come_back_as_an_item() -> None:
    with pytest.raises(ImportRejectedError, match="already an alias"):
        _items(b"item_id,name\nOLD,x\n", alias_codes={"OLD"})


def test_the_alias_file_reads_against_the_catalog() -> None:
    parsed = parse_aliases(ALIASES.read_bytes(), items=RETAIL_ITEMS, existing={})
    assert [(r["alias_code"], r["item_id"], r["reason"]) for r in parsed.rows] == [
        ("20725A", "20725", "renamed"),
        ("LB-RED", "20725", "supplier_code"),
        ("21212X", "21212", "merged"),
    ]
    assert parsed.rows[2]["note"] is None
    moved = parse_aliases(
        b"alias_code,item_id\n20725A,21212\n", items=RETAIL_ITEMS, existing={"20725A": "20725"}
    )
    assert moved.report["retargeted"] == {"count": 1, "aliases": ["20725A"]}


@pytest.mark.parametrize(
    ("body", "existing", "message"),
    [
        (b"alias_code,item_id\nX,X\n", {}, "cannot stand for itself"),
        (b"alias_code,item_id\n20725,21212\n", {}, "live catalog item"),
        (b"alias_code,item_id\nX,Y\nY,20725\n", {}, "itself an alias"),
        (b"alias_code,item_id\nZ,OLD\n", {"OLD": "20725"}, "itself an alias"),
        (b"alias_code,item_id\nX,NOPE\n", {}, "import the item first"),
        (b"alias_code,item_id,reason\nX,20725,typo\n", {}, "reason must be one of"),
    ],
)
def test_aliases_never_chain_loop_or_shadow_items(
    body: bytes, existing: dict[str, str], message: str
) -> None:
    with pytest.raises(ImportRejectedError, match=message):
        parse_aliases(body, items=RETAIL_ITEMS, existing=existing)
