"""Tests for the Portfolio Analytics REST API."""

import pytest
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient


@pytest.fixture
def client(test_db, monkeypatch):
    """Create a TestClient with DB paths pointing at the temporary test database."""
    import sql_tool
    import exposure_tool

    monkeypatch.setattr(sql_tool, "DB_PATH", test_db)
    monkeypatch.setattr(exposure_tool, "DB_PATH", test_db)

    # Patch genai.Client so PortfolioAgent.__init__ doesn't need a real API key
    with patch("agent.genai") as mock_genai:
        mock_genai.Client.return_value = MagicMock()
        import api

        monkeypatch.setattr(api, "DB_PATH", test_db)

        with TestClient(api.app) as c:
            yield c


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealth:
    def test_returns_200(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "healthy"
        assert data["database"] == "connected"

    def test_reports_tables(self, client):
        data = client.get("/health").json()
        assert data["tables"] == 9

    def test_reports_rows(self, client):
        data = client.get("/health").json()
        assert data["total_rows"] > 0

    def test_has_timestamp(self, client):
        data = client.get("/health").json()
        assert "timestamp" in data


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


class TestQuery:
    def test_text2sql_query(self, client):
        mock_classify_response = MagicMock()
        mock_classify_response.text = '{"tool": "text2sql"}'

        with patch("agent.genai") as mock_genai, patch("sql_tool.genai") as mock_sql_genai:
            # Mock classification
            mock_genai.Client.return_value.models.generate_content.return_value = mock_classify_response
            mock_genai.types.GenerateContentConfig = MagicMock()

            # Mock SQL generation
            mock_sql_response = MagicMock()
            mock_sql_response.text = "SELECT COUNT(*) AS cnt FROM portfolios"
            mock_sql_genai.Client.return_value.models.generate_content.return_value = mock_sql_response
            mock_sql_genai.types.GenerateContentConfig = MagicMock()

            import api

            api.agent = __import__("agent").PortfolioAgent()
            api.agent.client = mock_genai.Client()

            resp = client.post("/query", json={"question": "How many portfolios?"})

        assert resp.status_code == 200
        data = resp.json()
        assert data["tool"] == "text2sql"
        assert data["sql"] is not None
        assert "request_id" in data
        assert "formatted" in data

    def test_exposure_query(self, client):
        mock_classify_response = MagicMock()
        mock_classify_response.text = '{"tool": "exposure_calculator", "portfolio_name": "Tech Innovation Fund"}'

        with patch("agent.genai") as mock_genai:
            mock_genai.Client.return_value.models.generate_content.return_value = mock_classify_response
            mock_genai.types.GenerateContentConfig = MagicMock()

            import api

            api.agent = __import__("agent").PortfolioAgent()
            api.agent.client = mock_genai.Client()

            resp = client.post(
                "/query",
                json={"question": "What are sector exposures for Tech Innovation Fund?"},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert data["tool"] == "exposure_calculator"
        assert data["exposure"] is not None
        assert data["exposure"]["portfolio_name"] == "Tech Innovation Fund"

    def test_empty_question_returns_422(self, client):
        resp = client.post("/query", json={"question": ""})
        assert resp.status_code == 422

    def test_missing_question_returns_422(self, client):
        resp = client.post("/query", json={})
        assert resp.status_code == 422


# ---------------------------------------------------------------------------
# Exposure
# ---------------------------------------------------------------------------


class TestExposure:
    def test_known_portfolio(self, client):
        resp = client.get("/exposure/Tech Innovation Fund")
        assert resp.status_code == 200
        data = resp.json()
        assert data["portfolio_name"] == "Tech Innovation Fund"
        assert len(data["exposures"]) > 0

    def test_percentages_sum_to_100(self, client):
        resp = client.get("/exposure/Tech Innovation Fund")
        data = resp.json()
        total_pct = sum(e["percentage"] for e in data["exposures"])
        assert abs(total_pct - 100.0) < 0.1

    def test_unknown_portfolio_returns_422(self, client):
        resp = client.get("/exposure/Nonexistent Fund")
        assert resp.status_code == 422
        assert "not found" in resp.json()["detail"]

    def test_close_name_suggests_match(self, client):
        resp = client.get("/exposure/Tech Fund")
        assert resp.status_code == 422
        assert "Did you mean" in resp.json()["detail"]

    def test_exposure_has_required_fields(self, client):
        resp = client.get("/exposure/Tech Innovation Fund")
        data = resp.json()
        assert "total_equity_weight" in data
        for exp in data["exposures"]:
            assert "sector" in exp
            assert "weight" in exp
            assert "percentage" in exp


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------


class TestCache:
    def test_delete_cache(self, client):
        resp = client.delete("/cache")
        assert resp.status_code == 200
        data = resp.json()
        assert data["message"] == "All caches cleared successfully"
        assert "cleared" in data

    def test_cache_response_structure(self, client):
        data = client.delete("/cache").json()
        cleared = data["cleared"]
        assert "classification_cache_size" in cleared
        assert "sql_cache_size" in cleared
        assert "exposure_cache_size" in cleared


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------


class TestMiddleware:
    def test_request_id_in_response_headers(self, client):
        resp = client.get("/health")
        assert "x-request-id" in resp.headers

    def test_cors_headers(self, client):
        resp = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert "access-control-allow-origin" in resp.headers
