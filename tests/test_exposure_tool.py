"""Tests for exposure_tool.py — deterministic, uses real DB data."""

import pytest

from exposure_tool import calculate_sector_exposure, format_exposure


class TestCalculateSectorExposure:
    def test_known_portfolio_returns_exposures(self, test_db):
        result = calculate_sector_exposure("Tech Innovation Fund", db_path=test_db)
        assert result["portfolio_name"] == "Tech Innovation Fund"
        assert len(result["exposures"]) > 0
        assert result["total_equity_weight"] > 0

    def test_percentages_sum_to_100(self, test_db):
        result = calculate_sector_exposure("Tech Innovation Fund", db_path=test_db)
        total = sum(e["percentage"] for e in result["exposures"])
        assert total == pytest.approx(100.0, abs=0.1)

    def test_no_bond_sectors(self, test_db):
        """Bonds have sector_id=NULL, so no bond-related entries should appear."""
        result = calculate_sector_exposure("Tech Innovation Fund", db_path=test_db)
        # All exposures should have real sector names (not None/null)
        for exp in result["exposures"]:
            assert exp["sector"] is not None

    def test_nonexistent_portfolio_raises(self, test_db):
        with pytest.raises(ValueError, match="not found"):
            calculate_sector_exposure("Does Not Exist Fund", db_path=test_db)

    def test_close_name_suggests_match(self, test_db):
        with pytest.raises(ValueError, match="Did you mean"):
            calculate_sector_exposure("Tech Fund", db_path=test_db)

    def test_exposure_has_required_keys(self, test_db):
        result = calculate_sector_exposure("Tech Innovation Fund", db_path=test_db)
        for exp in result["exposures"]:
            assert "sector" in exp
            assert "weight" in exp
            assert "percentage" in exp

    def test_exposures_sorted_descending(self, test_db):
        result = calculate_sector_exposure("Tech Innovation Fund", db_path=test_db)
        pcts = [e["percentage"] for e in result["exposures"]]
        assert pcts == sorted(pcts, reverse=True)


class TestFormatExposure:
    def test_format_with_data(self, test_db):
        result = calculate_sector_exposure("Tech Innovation Fund", db_path=test_db)
        formatted = format_exposure(result)
        assert "Sector Exposure for Tech Innovation Fund" in formatted
        assert "%" in formatted
        assert "Total Equity Weight" in formatted

    def test_format_empty_portfolio(self):
        result = {
            "portfolio_name": "Empty Fund",
            "exposures": [],
            "total_equity_weight": 0.0,
        }
        formatted = format_exposure(result)
        assert "No equity holdings found" in formatted
        assert "Empty Fund" in formatted
