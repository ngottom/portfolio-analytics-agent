"""Tests for the four comparison functions in evaluate.py."""

from evaluate import compare_single_value, compare_list, compare_table, compare_exposure


# ---------------------------------------------------------------------------
# compare_single_value
# ---------------------------------------------------------------------------

class TestCompareSingleValue:
    def test_exact_numeric_match(self):
        assert compare_single_value([{"count": 13}], [{"count": 13}]) is True

    def test_within_tolerance(self):
        # 1% of 100 = 1, so 100.5 is within tolerance
        assert compare_single_value([{"v": 100}], [{"v": 100.5}]) is True

    def test_outside_tolerance(self):
        assert compare_single_value([{"v": 100}], [{"v": 110}]) is False

    def test_string_match_case_insensitive(self):
        assert compare_single_value([{"name": "Active"}], [{"name": "active"}]) is True

    def test_string_mismatch(self):
        assert compare_single_value([{"name": "Active"}], [{"name": "Passive"}]) is False

    def test_empty_expected(self):
        assert compare_single_value([], [{"v": 1}]) is False

    def test_empty_actual(self):
        assert compare_single_value([{"v": 1}], []) is False

    def test_both_empty(self):
        assert compare_single_value([], []) is False

    def test_different_column_names(self):
        # Should still compare the first value regardless of key name
        assert compare_single_value([{"COUNT(*)": 5}], [{"total": 5}]) is True

    def test_zero_value(self):
        assert compare_single_value([{"v": 0}], [{"v": 0}]) is True


# ---------------------------------------------------------------------------
# compare_list
# ---------------------------------------------------------------------------

class TestCompareList:
    def test_same_order(self):
        exp = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        act = [{"name": "A"}, {"name": "B"}, {"name": "C"}]
        assert compare_list(exp, act) is True

    def test_different_order(self):
        exp = [{"name": "A"}, {"name": "B"}]
        act = [{"name": "B"}, {"name": "A"}]
        assert compare_list(exp, act) is True

    def test_different_sets(self):
        exp = [{"name": "A"}, {"name": "B"}]
        act = [{"name": "A"}, {"name": "C"}]
        assert compare_list(exp, act) is False

    def test_both_empty(self):
        assert compare_list([], []) is True

    def test_one_empty(self):
        assert compare_list([], [{"name": "A"}]) is False
        assert compare_list([{"name": "A"}], []) is False

    def test_case_insensitive(self):
        exp = [{"name": "Tech Innovation Fund"}]
        act = [{"name": "tech innovation fund"}]
        assert compare_list(exp, act) is True

    def test_different_column_names(self):
        exp = [{"portfolio_name": "A"}]
        act = [{"name": "A"}]
        assert compare_list(exp, act) is True


# ---------------------------------------------------------------------------
# compare_table
# ---------------------------------------------------------------------------

class TestCompareTable:
    def test_shared_columns_matching(self):
        exp = [{"name": "A", "val": 1}]
        act = [{"name": "A", "val": 1}]
        assert compare_table(exp, act) is True

    def test_shared_columns_missing_row(self):
        exp = [{"name": "A"}, {"name": "B"}]
        act = [{"name": "A"}]
        assert compare_table(exp, act) is False

    def test_actual_has_extra_rows(self):
        exp = [{"name": "A"}]
        act = [{"name": "A"}, {"name": "B"}]
        assert compare_table(exp, act) is True

    def test_no_shared_columns_value_fallback(self):
        exp = [{"portfolio_name": "A"}]
        act = [{"name": "A"}, {"name": "B"}]
        assert compare_table(exp, act) is True

    def test_both_empty(self):
        assert compare_table([], []) is True

    def test_one_empty(self):
        assert compare_table([], [{"name": "A"}]) is False
        assert compare_table([{"name": "A"}], []) is False

    def test_case_insensitive(self):
        exp = [{"name": "TECH"}]
        act = [{"name": "tech"}]
        assert compare_table(exp, act) is True


# ---------------------------------------------------------------------------
# compare_exposure
# ---------------------------------------------------------------------------

class TestCompareExposure:
    def _make(self, sectors_pcts):
        return {"exposures": [{"sector": s, "percentage": p} for s, p in sectors_pcts]}

    def test_exact_match(self):
        e = self._make([("Tech", 50.0), ("Health", 50.0)])
        a = self._make([("Tech", 50.0), ("Health", 50.0)])
        assert compare_exposure(e, a) is True

    def test_within_tolerance(self):
        e = self._make([("Tech", 50.0)])
        a = self._make([("Tech", 51.5)])
        assert compare_exposure(e, a) is True

    def test_outside_tolerance(self):
        e = self._make([("Tech", 50.0)])
        a = self._make([("Tech", 53.0)])
        assert compare_exposure(e, a) is False

    def test_different_sectors(self):
        e = self._make([("Tech", 50.0)])
        a = self._make([("Health", 50.0)])
        assert compare_exposure(e, a) is False

    def test_both_empty(self):
        assert compare_exposure({"exposures": []}, {"exposures": []}) is True

    def test_one_empty(self):
        e = self._make([("Tech", 50.0)])
        assert compare_exposure(e, {"exposures": []}) is False

    def test_missing_key_defaults(self):
        assert compare_exposure({}, {}) is True
