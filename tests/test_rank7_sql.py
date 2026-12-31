"""Security & real-SQLite integration tests for Rank 7: NL-to-SQL via MCP."""

from pathlib import Path
import sqlite3

import pytest

from mcp_server.tools.sql_tools import register_sql_tools
from src.modelhub.sql_guard import execute_readonly_sql, validate_select_sql


class _FakeMCP:
    def __init__(self, name: str):
        self.name = name
        self.tools: dict = {}

    def tool(self):
        def decorator(fn):
            self.tools[fn.__name__] = fn
            return fn

        return decorator


def _seed_db(db_path: Path) -> None:
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE stocks (ticker TEXT PRIMARY KEY, market TEXT NOT NULL);
        INSERT INTO stocks VALUES ('TCS.NS', 'Indian');
        INSERT INTO stocks VALUES ('RELIANCE.NS', 'Indian');

        CREATE TABLE daily_prices (
            ticker TEXT NOT NULL,
            trade_date TEXT NOT NULL,
            close REAL NOT NULL,
            volume INTEGER NOT NULL,
            PRIMARY KEY (ticker, trade_date),
            FOREIGN KEY (ticker) REFERENCES stocks (ticker)
        );
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-01', 3800.0, 10000);
        INSERT INTO daily_prices VALUES ('TCS.NS', '2025-01-02', 3900.0, 12000);
        INSERT INTO daily_prices VALUES ('RELIANCE.NS', '2025-01-01', 2900.0, 20000);
        INSERT INTO daily_prices VALUES ('RELIANCE.NS', '2025-01-02', 2950.0, 22000);
        """
    )
    conn.commit()
    conn.close()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "INSERT INTO stocks VALUES ('HACK', 'US')",
        "UPDATE daily_prices SET close = 0",
        "DELETE FROM daily_prices",
        "DROP TABLE stocks",
        "ALTER TABLE stocks ADD COLUMN x TEXT",
        "CREATE TABLE evil (id INT)",
        "TRUNCATE TABLE daily_prices",
        "PRAGMA table_info(stocks)",
        "SELECT * FROM sqlite_master",
        "SELECT * FROM stocks; DROP TABLE stocks;",
        "SELECT * FROM stocks -- comment",
        "SELECT * FROM stocks /* block */",
        "SELECT * FROM secret_users",
    ],
)
def test_validate_select_sql_blocks_unsafe_queries(bad_sql: str):
    ok, _, err = validate_select_sql(bad_sql)
    assert ok is False
    assert err != ""


def test_validate_select_sql_injects_and_caps_limit():
    ok, sql, _ = validate_select_sql("SELECT ticker, close FROM daily_prices", max_rows=25)
    assert ok is True
    assert sql.endswith("LIMIT 25")

    ok2, sql2, _ = validate_select_sql("SELECT * FROM daily_prices LIMIT 9999", max_rows=50)
    assert ok2 is True
    assert "LIMIT 50" in sql2


def test_execute_readonly_sql_aggregations_and_filters(tmp_path: Path):
    db_file = tmp_path / "rank7.sqlite"
    _seed_db(db_file)

    res = execute_readonly_sql(
        "SELECT ticker, COUNT(*) AS days, AVG(close) AS avg_close, MAX(close) AS max_close "
        "FROM daily_prices WHERE trade_date >= '2025-01-01' "
        "GROUP BY ticker ORDER BY avg_close DESC",
        db_path=db_file,
    )
    assert res["ok"] is True
    assert res["row_count"] == 2
    assert res["rows"][0]["ticker"] == "TCS.NS"
    assert res["rows"][0]["max_close"] == 3900.0


def test_rejected_query_does_not_modify_database(tmp_path: Path):
    db_file = tmp_path / "rank7.sqlite"
    _seed_db(db_file)

    res = execute_readonly_sql("DELETE FROM stocks", db_path=db_file)
    assert res["ok"] is False

    verify = execute_readonly_sql("SELECT COUNT(*) AS cnt FROM stocks", db_path=db_file)
    assert verify["ok"] is True
    assert verify["rows"][0]["cnt"] == 2


def test_register_sql_tools(tmp_path: Path):
    mcp = _FakeMCP("modelhub-readonly")
    register_sql_tools(mcp, db_path=tmp_path / "none.sqlite")
    assert set(mcp.tools.keys()) == {"run_readonly_sql_query"}
