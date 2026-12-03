"""Tests for the SQL safety layer. These are the tests to show in an interview."""

import sqlite3

import pytest

from analyst.sql_guard import (
    UnsafeSQLError,
    connect_readonly,
    list_table_names,
    run_safe_query,
    validate_sql,
)

TABLES = {"customers", "products", "orders", "order_items"}


# ---------- queries that MUST be allowed ----------

@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM orders",
        "select count(*) from orders where order_status = 'delivered'",
        "SELECT o.order_id, SUM(i.price) FROM orders o JOIN order_items i USING (order_id) GROUP BY 1",
        "WITH t AS (SELECT * FROM orders) SELECT COUNT(*) FROM t",
        "SELECT order_id FROM orders UNION SELECT order_id FROM order_items",
        "SELECT strftime('%Y-%m', order_purchase_timestamp) m, COUNT(*) FROM orders GROUP BY m",
        "SELECT 1",
    ],
)
def test_valid_selects_pass(sql):
    assert validate_sql(sql, TABLES).upper().startswith(("SELECT", "WITH"))


# ---------- queries that MUST be rejected ----------

@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE orders",
        "DELETE FROM orders",
        "DELETE FROM orders WHERE 1=1",
        "UPDATE orders SET order_status='x'",
        "INSERT INTO customers VALUES ('x','y','z')",
        "CREATE TABLE evil (a int)",
        "ALTER TABLE orders ADD COLUMN x TEXT",
        "PRAGMA table_info(orders)",
        "ATTACH DATABASE 'other.db' AS other",
        "VACUUM",
        "REPLACE INTO customers VALUES ('x','y','z')",
    ],
)
def test_write_and_admin_statements_rejected(sql):
    with pytest.raises(UnsafeSQLError):
        validate_sql(sql, TABLES)


def test_multiple_statements_rejected():
    with pytest.raises(UnsafeSQLError, match="one SQL statement"):
        validate_sql("SELECT 1; DROP TABLE orders", TABLES)


def test_stacked_select_then_delete_rejected():
    with pytest.raises(UnsafeSQLError):
        validate_sql("SELECT * FROM orders; DELETE FROM orders", TABLES)


@pytest.mark.parametrize("sql", ["", "   ", "\n\t"])
def test_empty_rejected(sql):
    with pytest.raises(UnsafeSQLError, match="Empty"):
        validate_sql(sql, TABLES)


def test_unknown_table_rejected():
    with pytest.raises(UnsafeSQLError, match="Unknown table"):
        validate_sql("SELECT * FROM sqlite_master", TABLES)


def test_cte_name_is_not_treated_as_unknown_table():
    validate_sql("WITH recent AS (SELECT * FROM orders) SELECT * FROM recent", TABLES)


def test_garbage_sql_gives_clean_error():
    with pytest.raises(UnsafeSQLError):
        validate_sql("SELEC FROM WHERE ((", TABLES)


# ---------- execution layer ----------

def test_run_safe_query_returns_rows_and_columns():
    r = run_safe_query("SELECT order_status, COUNT(*) AS n FROM orders GROUP BY 1")
    assert r["columns"] == ["order_status", "n"]
    assert r["row_count"] == len(r["rows"]) >= 1
    assert r["truncated"] is False


def test_row_cap_sets_truncated_flag():
    r = run_safe_query("SELECT * FROM orders", max_rows=10)
    assert r["row_count"] == 10
    assert r["truncated"] is True


def test_runaway_query_is_killed_by_timeout():
    runaway = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
        "SELECT COUNT(*) FROM c"
    )
    with pytest.raises(UnsafeSQLError, match="time limit"):
        run_safe_query(runaway, timeout_s=0.3)


def test_sqlite_runtime_error_is_wrapped():
    with pytest.raises(UnsafeSQLError, match="SQLite error"):
        run_safe_query("SELECT no_such_column FROM orders")


def test_connection_itself_is_read_only():
    """Even if validation were bypassed, the DB connection cannot write."""
    con = connect_readonly()
    try:
        with pytest.raises(sqlite3.OperationalError):
            con.execute("DELETE FROM orders")
        with pytest.raises(sqlite3.OperationalError):
            con.execute("CREATE TABLE x (a int)")
    finally:
        con.close()


def test_database_is_untouched_after_attacks():
    for attack in ("DROP TABLE orders", "DELETE FROM orders", "SELECT 1; DROP TABLE orders"):
        with pytest.raises(UnsafeSQLError):
            run_safe_query(attack)
    con = connect_readonly()
    try:
        assert "orders" in list_table_names(con)
        assert con.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 20000
    finally:
        con.close()
