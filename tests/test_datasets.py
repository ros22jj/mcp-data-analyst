"""Any-dataset feature: ingestion, cleaning, profiling, joins, limits, safety."""

from __future__ import annotations

import io
import sqlite3

import pandas as pd
import pytest

from analyst import config, datasets
from analyst.datasets import DatasetError
from conftest import SHOP_CSV


def rows(dataset_id: str, sql: str):
    con = sqlite3.connect(datasets.db_path_for(dataset_id))
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()


def col(info: dict, table: str, name: str) -> dict:
    prof = datasets.get_profile(info["id"])
    t = next(t for t in prof["tables"] if t["table"] == table)
    return next(c for c in t["columns"] if c["name"] == name)


# ------------------------------------------------------------------ happy path

def test_ingest_creates_queryable_dataset_with_clean_names(datasets_dir):
    info = datasets.ingest([("My Sales 2024.csv", SHOP_CSV)], name="Tiny Shop", notes="Amount is INR")
    assert info["name"] == "Tiny Shop" and info["notes"] == "Amount is INR"
    assert [t["table"] for t in info["tables"]] == ["my_sales_2024"]
    assert [c["name"] for c in info["tables"][0]["columns"]] == ["order_id", "product", "amount", "order_date"]
    assert any("order_id" in w for w in info["warnings"])
    assert rows(info["id"], "SELECT COUNT(*), SUM(amount) FROM my_sales_2024") == [(3, 121.5)]
    assert datasets.db_path_for(info["id"]).exists() and not list(datasets_dir.glob("*.tmp"))


def test_numbers_with_thousands_separators_and_currency_become_numeric(datasets_dir):
    csv = b'item,price\nA,"1,200"\nB,"$950.50"\nC,300\n'
    info = datasets.ingest([("p.csv", csv)])
    assert col(info, "p", "price")["type"] == "REAL"
    assert rows(info["id"], "SELECT price FROM p ORDER BY item") == [(1200.0,), (950.5,), (300.0,)]


def test_leading_zero_ids_stay_text(datasets_dir):
    info = datasets.ingest([("z.csv", b"zip,qty\n00123,1\n04567,2\n")])
    assert rows(info["id"], "SELECT zip FROM z ORDER BY qty") == [("00123",), ("04567",)]


def test_iso_dates_keep_time_only_when_present(datasets_dir):
    info = datasets.ingest([("d.csv", b"a,b\n2024-01-05 10:30:00,2024-01-05\n2024-02-01 00:00:00,2024-02-01\n")])
    assert rows(info["id"], "SELECT a, b FROM d ORDER BY b") == [("2024-01-05 10:30:00", "2024-01-05"), ("2024-02-01 00:00:00", "2024-02-01")]
    assert "date_range" in col(info, "d", "a") and "date_range" in col(info, "d", "b")


def test_unambiguous_day_first_dates_are_detected_without_flag(datasets_dir):
    csv = b"d,v\n25/12/2024,1\n05/01/2025,2\n13/02/2025,3\n"
    info = datasets.ingest([("x.csv", csv)])
    assert rows(info["id"], "SELECT d FROM x ORDER BY v") == [("2024-12-25",), ("2025-01-05",), ("2025-02-13",)]
    assert not any("could be day/month" in w for w in info["warnings"])


@pytest.mark.parametrize("dayfirst, expected", [(False, "2024-05-06"), (True, "2024-06-05")])
def test_ambiguous_dates_follow_the_dayfirst_flag_and_warn(datasets_dir, dayfirst, expected):
    csv = b"d,v\n05/06/2024,1\n07/08/2024,2\n01/02/2024,3\n"
    info = datasets.ingest([("x.csv", csv)], dayfirst=dayfirst)
    assert rows(info["id"], "SELECT d FROM x WHERE v=1") == [(expected,)]
    assert any("could be day/month or month/day" in w for w in info["warnings"])


def test_semicolon_delimiter_and_cp1252_encoding(datasets_dir):
    csv = "naam;shehar\nRaj;Mumbaí\nAsha;Delhi\n".encode("cp1252")
    info = datasets.ingest([("hi.csv", csv)])
    assert rows(info["id"], "SELECT shehar FROM hi ORDER BY naam") == [("Delhi",), ("Mumbaí",)]


def test_tsv_file(datasets_dir):
    info = datasets.ingest([("t.tsv", b"a\tb\n1\t2\n3\t4\n")])
    assert rows(info["id"], "SELECT SUM(a), SUM(b) FROM t") == [(4, 6)]


def test_excel_sheets_become_separate_tables(datasets_dir):
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as w:
        pd.DataFrame({"A B": [1, 2], "When": pd.to_datetime(["2024-01-01", "2024-02-01"])}).to_excel(w, sheet_name="Jan data", index=False)
        pd.DataFrame({"x": [1.5, 2.5]}).to_excel(w, sheet_name="Sheet2", index=False)
    info = datasets.ingest([("book.xlsx", buf.getvalue())])
    assert sorted(t["table"] for t in info["tables"]) == ["book_jan_data", "book_sheet2"]
    assert rows(info["id"], "SELECT a_b, when_ FROM book_jan_data ORDER BY a_b") == [(1, "2024-01-01"), (2, "2024-02-01")]


def test_reserved_words_and_duplicate_names_are_made_safe(datasets_dir):
    info = datasets.ingest([("orders.csv", b"Order,order,Group,ID,id\n1,2,3,4,5\n")])
    names = [c["name"] for c in info["tables"][0]["columns"]]
    assert names == ["order_", "order__2", "group_", "id", "id_2"] and len(set(names)) == 5


def test_empty_rows_and_columns_are_dropped(datasets_dir):
    info = datasets.ingest([("e.csv", b"a,b,c\n1,,\n,,\n3,,\n")])
    assert [c["name"] for c in info["tables"][0]["columns"]] == ["a"] and info["tables"][0]["rows"] == 2


# ------------------------------------------------------------------ profile + joins

def test_profile_records_categories_ranges_and_dates(datasets_dir):
    info = datasets.ingest([("shop.csv", SHOP_CSV)])
    assert col(info, "shop", "product")["values"] == ["Pen", "Book"]          # most frequent first
    assert col(info, "shop", "amount")["min"] == 10.5 and col(info, "shop", "amount")["max"] == 99.0
    assert col(info, "shop", "order_date")["date_range"] == ["2024-01-05", "2024-03-01"]
    assert col(info, "shop", "order_id")["distinct"] == 3


def test_join_inferred_from_same_column_name(datasets_dir):
    a = b"customer_id,city\nc1,Delhi\nc2,Pune\n"
    b = b"order_id,customer_id,amt\n1,c1,10\n2,c1,20\n3,c2,5\n"
    info = datasets.ingest([("customers.csv", a), ("orders.csv", b)])
    assert info["joins"] == ["orders.customer_id = customers.customer_id"]


def test_join_inferred_from_id_convention(datasets_dir):
    a = b"id,name\n1,Asha\n2,Ravi\n"
    b = b"order_no,customer_id\n10,1\n11,1\n12,2\n"
    info = datasets.ingest([("customers.csv", a), ("orders.csv", b)])
    assert info["joins"] == ["orders.customer_id = customers.id"]


def test_no_false_join_for_unrelated_tables(datasets_dir):
    a = b"id,status,x\n1,open,5\n2,open,6\n3,closed,7\n4,closed,8\n"
    b = b"id,status,y\n7,open,1\n8,open,2\n9,closed,3\n10,closed,4\n"
    assert datasets.ingest([("a.csv", a), ("b.csv", b)])["joins"] == []


def test_sample_dataset_has_declared_joins():
    joins = datasets.get_profile("sample")["joins"]
    assert "orders.customer_id = customers.customer_id" in joins
    assert any("order_items.product_id" in j and "products.product_id" in j for j in joins)


# ------------------------------------------------------------------ suggestions

def test_sample_suggestions_are_the_fixed_demo_questions():
    assert datasets.suggest_questions("sample") == datasets.SAMPLE_QUESTIONS


def test_suggestions_for_uploaded_data_mention_real_columns(datasets_dir):
    info = datasets.ingest([("shop.csv", SHOP_CSV)])
    qs = datasets.suggest_questions(info["id"])
    assert 2 <= len(qs) <= 6 and len(set(qs)) == len(qs)
    joined = " ".join(qs)
    assert "amount" in joined and "product" in joined and "shop" in joined


# ------------------------------------------------------------------ rejections and limits

@pytest.mark.parametrize("filename", ["a.pdf", "a.exe", "a.json", "noextension"])
def test_unsupported_file_types_rejected(datasets_dir, filename):
    with pytest.raises(DatasetError, match="only CSV, TSV and XLSX"):
        datasets.ingest([(filename, b"a,b\n1,2\n")])


def test_empty_and_header_only_files_rejected(datasets_dir):
    with pytest.raises(DatasetError, match="empty"):
        datasets.ingest([("a.csv", b"   \n")])
    with pytest.raises(DatasetError, match="no data rows"):
        datasets.ingest([("a.csv", b"a,b,c\n")])


def test_no_files_and_too_many_files(datasets_dir, monkeypatch):
    with pytest.raises(DatasetError, match="No files"):
        datasets.ingest([])
    monkeypatch.setattr(config, "MAX_UPLOAD_FILES", 1)
    with pytest.raises(DatasetError, match="At most 1"):
        datasets.ingest([("a.csv", SHOP_CSV), ("b.csv", SHOP_CSV)])


def test_file_size_row_and_column_limits(datasets_dir, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 0)
    with pytest.raises(DatasetError, match="larger than 0 MB"):
        datasets.ingest([("a.csv", SHOP_CSV)])
    monkeypatch.setattr(config, "MAX_UPLOAD_MB", 25)
    monkeypatch.setattr(config, "MAX_TABLE_ROWS", 2)
    with pytest.raises(DatasetError, match="3 rows; the limit is 2"):
        datasets.ingest([("a.csv", SHOP_CSV)])
    monkeypatch.setattr(config, "MAX_TABLE_ROWS", 100)
    monkeypatch.setattr(config, "MAX_TABLE_COLUMNS", 2)
    with pytest.raises(DatasetError, match="4 columns; the limit is 2"):
        datasets.ingest([("a.csv", SHOP_CSV)])


def test_corrupt_excel_gives_clean_error(datasets_dir):
    with pytest.raises(DatasetError, match="could not be read as an Excel"):
        datasets.ingest([("bad.xlsx", b"this is not a zip file")])


def test_failed_upload_leaves_nothing_behind(datasets_dir):
    for bad in ([("a.pdf", b"x")], [("a.csv", b"a,b,c\n")], [("a.csv", SHOP_CSV), ("b.exe", b"x")]):
        with pytest.raises(DatasetError):
            datasets.ingest(bad)
    assert not datasets_dir.exists() or list(datasets_dir.iterdir()) == []


# ------------------------------------------------------------------ ids, listing, deletion

@pytest.mark.parametrize("bad", ["../x", "sample/../x", "..", "A", "", "a b", "x" * 41, "a.b", "a/b", "a\\b"])
def test_dataset_ids_cannot_escape_the_datasets_folder(bad):
    with pytest.raises(DatasetError, match="Invalid dataset id"):
        datasets.db_path_for(bad)
    with pytest.raises(DatasetError):
        datasets.delete_dataset(bad)


def test_unknown_dataset(datasets_dir):
    with pytest.raises(DatasetError, match="Unknown dataset 'nope'"):
        datasets.db_path_for("nope")


def test_list_get_and_delete(datasets_dir):
    a = datasets.ingest([("a.csv", SHOP_CSV)], name="Alpha")
    b = datasets.ingest([("b.csv", SHOP_CSV)], name="Beta")
    listed = [d["id"] for d in datasets.list_datasets()]
    assert listed[0] == "sample" and set(listed[1:]) == {a["id"], b["id"]}
    assert datasets.get_info(a["id"])["name"] == "Alpha"

    datasets.delete_dataset(a["id"])
    assert [d["id"] for d in datasets.list_datasets()] == ["sample", b["id"]]
    with pytest.raises(DatasetError, match="Unknown dataset"):
        datasets.get_info(a["id"])
    with pytest.raises(DatasetError, match="Unknown dataset"):
        datasets.delete_dataset(a["id"])


def test_sample_cannot_be_deleted():
    with pytest.raises(DatasetError, match="cannot be deleted"):
        datasets.delete_dataset("sample")
    assert config.DB_PATH.exists()


def test_same_name_uploaded_twice_gets_different_ids(datasets_dir):
    a = datasets.ingest([("a.csv", SHOP_CSV)], name="Same")
    b = datasets.ingest([("a.csv", SHOP_CSV)], name="Same")
    assert a["id"] != b["id"]
