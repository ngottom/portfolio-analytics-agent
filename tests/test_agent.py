"""Tests for agent.py — all LLM calls mocked."""

from unittest.mock import patch, MagicMock

from agent import PortfolioAgent


class TestClassify:
    @patch("agent.genai")
    def test_text2sql_classification(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = '{"tool": "text2sql"}'
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response

        agent = PortfolioAgent()
        result = agent._classify("How many portfolios?")
        assert result["tool"] == "text2sql"

    @patch("agent.genai")
    def test_exposure_classification(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = '{"tool": "exposure_calculator", "portfolio_name": "Tech Innovation Fund"}'
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response

        agent = PortfolioAgent()
        result = agent._classify("What is the sector exposure of Tech Innovation Fund?")
        assert result["tool"] == "exposure_calculator"
        assert result["portfolio_name"] == "Tech Innovation Fund"

    @patch("agent.genai")
    def test_strips_markdown_fences(self, mock_genai):
        mock_response = MagicMock()
        mock_response.text = '```json\n{"tool": "text2sql"}\n```'
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response

        agent = PortfolioAgent()
        result = agent._classify("test question")
        assert result["tool"] == "text2sql"


class TestAsk:
    @patch("agent.run_sql_query")
    @patch("agent.genai")
    def test_routes_to_sql(self, mock_genai, mock_sql):
        mock_response = MagicMock()
        mock_response.text = '{"tool": "text2sql"}'
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response
        mock_sql.return_value = {"formatted": "13", "results": [{"COUNT(*)": 13}]}

        agent = PortfolioAgent()
        answer = agent.ask("How many portfolios?")
        assert answer == "13"
        mock_sql.assert_called_once()

    @patch("agent.calculate_sector_exposure")
    @patch("agent.format_exposure")
    @patch("agent.genai")
    def test_routes_to_exposure(self, mock_genai, mock_format, mock_calc):
        mock_response = MagicMock()
        mock_response.text = '{"tool": "exposure_calculator", "portfolio_name": "Tech Innovation Fund"}'
        mock_genai.Client.return_value.models.generate_content.return_value = mock_response
        mock_calc.return_value = {"exposures": [], "portfolio_name": "Tech Innovation Fund", "total_equity_weight": 0}
        mock_format.return_value = "formatted output"

        agent = PortfolioAgent()
        answer = agent.ask("Sector exposure of Tech Innovation Fund?")
        assert answer == "formatted output"
        mock_calc.assert_called_once_with("Tech Innovation Fund")
