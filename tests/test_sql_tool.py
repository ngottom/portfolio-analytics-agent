"""Tests for sql_tool.py — deterministic execution + formatting, mocked LLM."""

import sqlite3
from unittest.mock import patch, MagicMock

import pytest

from sql_tool import _execute_sql, _format_results, _generate_sql, _validate_sql, run_sql_query, UnsafeSQLError


# ---------------------------------------------------------------------------
# _execute_sql (deterministic, real DB)
# ---------------------------------------------------------------------------

class TestExecuteSQL:
    def test_count_portfolios(self, test_db):
        results = _execute_sql("SELECT COUNT(*) FROM portfolios", db_path=test_db)
        assert results == [{"COUNT(*)": 13}]

    def test_select_active_portfolios(self, test_db):
        results = _execute_sql(
            "SELECT portfolio_name FROM portfolios WHERE status = 'Active'",
            db_path=test_db,
        )
        assert len(results) > 0
        assert all("portfolio_name" in r for r in results)

    def test_invalid_table_raises(self, test_db):
        with pytest.raises(sqlite3.OperationalError):
            _execute_sql("SELECT * FROM nonexistent_table", db_path=test_db)

    def test_empty_result(self, test_db):
        results = _execute_sql(
            "SELECT * FROM portfolios WHERE portfolio_name = 'ZZZZ'",
            db_path=test_db,
        )
        assert results == []

    def test_returns_list_of_dicts(self, test_db):
        results = _execute_sql("SELECT portfolio_id, portfolio_name FROM portfolios LIMIT 2", db_path=test_db)
        assert isinstance(results, list)
        assert all(isinstance(r, dict) for r in results)
        assert "portfolio_id" in results[0]
        assert "portfolio_name" in results[0]


# ---------------------------------------------------------------------------
# _validate_sql (SQL safety)
# ---------------------------------------------------------------------------

class TestValidateSQL:
    def test_select_allowed(self):
        _validate_sql("SELECT COUNT(*) FROM portfolios")

    def test_with_cte_allowed(self):
        _validate_sql("WITH cte AS (SELECT 1) SELECT * FROM cte")

    def test_drop_blocked(self):
        with pytest.raises(UnsafeSQLError):
            _validate_sql("DROP TABLE portfolios")

    def test_delete_blocked(self):
        with pytest.raises(UnsafeSQLError):
            _validate_sql("DELETE FROM portfolios")

    def test_insert_blocked(self):
        with pytest.raises(UnsafeSQLError):
            _validate_sql("INSERT INTO portfolios VALUES (99, 'x', NULL, NULL, NULL, NULL, NULL, NULL)")

    def test_update_blocked(self):
        with pytest.raises(UnsafeSQLError):
            _validate_sql("UPDATE portfolios SET status = 'Passive'")

    def test_multiple_statements_blocked(self):
        with pytest.raises(UnsafeSQLError, match="Multiple SQL statements"):
            _validate_sql("SELECT 1; DROP TABLE portfolios")

    def test_pragma_blocked(self):
        with pytest.raises(UnsafeSQLError):
            _validate_sql("PRAGMA table_info(portfolios)")

    def test_attach_blocked(self):
        with pytest.raises(UnsafeSQLError):
            _validate_sql("ATTACH DATABASE '/tmp/evil.db' AS evil")

    def test_subquery_with_write_blocked(self):
        with pytest.raises(UnsafeSQLError, match="Disallowed SQL keyword: DELETE"):
            _validate_sql("SELECT * FROM (DELETE FROM portfolios RETURNING *)")

    def test_trailing_semicolon_ok(self):
        _validate_sql("SELECT 1;")


# ---------------------------------------------------------------------------
# _format_results (deterministic, no DB needed)
# ---------------------------------------------------------------------------

class TestFormatResults:
    def test_empty(self):
        assert _format_results([]) == "No results found."

    def test_single_value(self):
        assert _format_results([{"COUNT(*)": 13}]) == "13"

    def test_single_column_list(self):
        data = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        assert _format_results(data) == "A, B, C"

    def test_table_format(self):
        data = [{"id": 1, "name": "Alpha"}, {"id": 2, "name": "Beta"}]
        result = _format_results(data)
        assert "id" in result
        assert "name" in result
        assert "Alpha" in result
        assert "Beta" in result
        # Should have header separator
        assert "-+-" in result


# ---------------------------------------------------------------------------
# _generate_sql (mocked LLM)
# ---------------------------------------------------------------------------

class TestGenerateSQL:
    @patch("sql_tool.genai")
    def test_strips_markdown_fences(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = "```sql\nSELECT COUNT(*) FROM portfolios\n```"
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response

        result = _generate_sql("How many portfolios?", "schema text")
        assert result == "SELECT COUNT(*) FROM portfolios"

    @patch("sql_tool.genai")
    def test_plain_response(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = "SELECT 1"
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response

        result = _generate_sql("test", "schema")
        assert result == "SELECT 1"


# ---------------------------------------------------------------------------
# run_sql_query (mocked LLM, real DB execution)
# ---------------------------------------------------------------------------

class TestRunSQLQuery:
    @patch("sql_tool._generate_sql")
    def test_end_to_end(self, mock_gen, test_db):
        mock_gen.return_value = "SELECT COUNT(*) FROM portfolios"
        result = run_sql_query("How many portfolios?", db_path=test_db)
        assert result["sql"] == "SELECT COUNT(*) FROM portfolios"
        assert result["results"] == [{"COUNT(*)": 13}]
        assert result["formatted"] == "13"
        assert result["question"] == "How many portfolios?"
