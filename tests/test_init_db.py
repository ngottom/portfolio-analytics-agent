"""Tests for init_db.py — database creation and data loading."""

import sqlite3

import pytest

from init_db import init_db, TABLES


class TestInitDB:
    def test_creates_database_file(self, tmp_path):
        db_path = tmp_path / "test.db"
        init_db(db_path)
        assert db_path.exists()

    def test_all_tables_exist(self, tmp_path):
        db_path = tmp_path / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        cursor = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = {row[0] for row in cursor.fetchall()}
        conn.close()
        for table in TABLES:
            assert table in tables

    def test_expected_row_counts(self, tmp_path):
        db_path = tmp_path / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        expected_minimums = {
            "sectors": 10,
            "securities": 30,
            "portfolios": 13,
            "holdings": 95,
        }
        for table, min_count in expected_minimums.items():
            count = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert count >= min_count, f"{table} has {count} rows, expected >= {min_count}"
        conn.close()

    def test_idempotent(self, tmp_path):
        db_path = tmp_path / "test.db"
        init_db(db_path)
        # Run again — should recreate cleanly (init_db deletes and recreates)
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        count = conn.execute("SELECT COUNT(*) FROM portfolios").fetchone()[0]
        conn.close()
        assert count == 13

    def test_foreign_keys_enforced(self, tmp_path):
        db_path = tmp_path / "test.db"
        init_db(db_path)
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO holdings (portfolio_id, security_id, quantity) VALUES (9999, 9999, 100)"
            )
        conn.close()
