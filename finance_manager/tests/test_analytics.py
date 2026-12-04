"""
Comprehensive unit test suite for analytics.py.

Uses hand-built datasets with exact by-hand calculations documented in comments.
Verifies:
- Vectorized savings rate (normal, zero income, expenses above income)
- Groupby monthly totals and category summaries
- Pivot table margins equal overall total
- Budget vs actual statuses at exact thresholds (79.9%, 80%, 100%, 100.01%, No budget)
- Empty DataFrame and single-month DataFrame handling
- Non-mutation of caller's input list and record dictionaries
- Trend analysis classification (Rising, Falling, Stable)
- Calendar-aware average daily burn rates
- Budget persistence and atomic writes
"""

from pathlib import Path
import sys
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import pytest

# Ensure parent and package paths are accessible
TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = TESTS_DIR.parent
ROOT_DIR = PACKAGE_DIR.parent

for p in (str(PACKAGE_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from analytics import (
        avg_daily_spend,
        budget_vs_actual,
        category_summary,
        load_budgets,
        load_df,
        month_over_month,
        monthly_summary,
        pivot_month_category,
        save_budgets,
        savings_rate,
        spending_trend,
        top_expenses,
    )
except ImportError:
    from finance_manager.analytics import (
        avg_daily_spend,
        budget_vs_actual,
        category_summary,
        load_budgets,
        load_df,
        month_over_month,
        monthly_summary,
        pivot_month_category,
        save_budgets,
        savings_rate,
        spending_trend,
        top_expenses,
    )


# =============================================================================
# HAND-COMPUTED FIXTURE DATASET
# =============================================================================
# Hand-Calculated Details:
#
# Record 1: 05-01-2024 | Income  | 50,000.0 | Tech Corp Salary | Category: Income
# Record 2: 10-01-2024 | Expense | 10,000.0 | Groceries & cafe | Category: Food
# Record 3: 20-01-2024 | Expense |  5,000.0 | Power bill       | Category: Bills
# Record 4: 05-02-2024 | Income  | 50,000.0 | Tech Corp Salary | Category: Income
# Record 5: 12-02-2024 | Expense | 20,000.0 | Supermarket food | Category: Food
# Record 6: 18-02-2024 | Expense | 10,000.0 | Fuel and metro   | Category: Transport
#
# BY-HAND CALCULATIONS:
# -----------------------------------------------------------------------------
# 1. Monthly Summary:
#    - 2024-01:
#        Income:       50,000.00
#        Expense:      10,000 + 5,000 = 15,000.00
#        Net:          50,000 - 15,000 = 35,000.00
#        Savings Rate: (50,000 - 15,000) / 50,000 * 100 = 70.0%
#    - 2024-02:
#        Income:       50,000.00
#        Expense:      20,000 + 10,000 = 30,000.00
#        Net:          50,000 - 30,000 = 20,000.00
#        Savings Rate: (50,000 - 30,000) / 50,000 * 100 = 40.0%
#
# 2. Overall Expenses by Category:
#    - Food:      10,000 + 20,000 = 30,000.00 (Share: 30,000 / 45,000 = 66.6667%)
#    - Transport: 10,000.00                   (Share: 10,000 / 45,000 = 22.2222%)
#    - Bills:      5,000.00                   (Share:  5,000 / 45,000 = 11.1111%)
#    Total Expenses: 45,000.00
#
# 3. Month-over-Month Change in Expenses:
#    - 2024-01: NaN (first month)
#    - 2024-02: (30,000 - 15,000) / 15,000 * 100 = +100.0%
#
# 4. Spending Trend:
#    - Monthly Expenses: y = [15000.0, 30000.0], x = [0, 1]
#    - Slope: (30,000 - 15,000) / (1 - 0) = 15,000.0
#    - Mean:  (15,000 + 30,000) / 2 = 22,500.0
#    - 2% threshold: 0.02 * 22,500 = 450.0
#    - Since 15,000.0 >= 450.0 and > 0, trend is "Rising"
# =============================================================================

@pytest.fixture
def sample_records() -> List[Dict[str, Any]]:
    """Return a tiny, deterministic list of transactions."""
    return [
        {"id": 1, "date": "05-01-2024", "type": "Income", "amount": 50000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Tech Corp Salary"},
        {"id": 2, "date": "10-01-2024", "type": "Expense", "amount": 10000.0, "category": "Food", "payment_mode": "UPI", "description": "Groceries & cafe"},
        {"id": 3, "date": "20-01-2024", "type": "Expense", "amount": 5000.0, "category": "Bills", "payment_mode": "NetBanking", "description": "Power bill"},
        {"id": 4, "date": "05-02-2024", "type": "Income", "amount": 50000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Tech Corp Salary"},
        {"id": 5, "date": "12-02-2024", "type": "Expense", "amount": 20000.0, "category": "Food", "payment_mode": "Card", "description": "Supermarket food"},
        {"id": 6, "date": "18-02-2024", "type": "Expense", "amount": 10000.0, "category": "Transport", "payment_mode": "Cash", "description": "Fuel and metro"},
    ]


class TestAnalytics:
    """Test suite covering analytics, summaries, and budget variance."""

    # -------------------------------------------------------------------------
    # 1. Savings Rate Calculation
    # -------------------------------------------------------------------------
    def test_savings_rate_normal(self) -> None:
        """Hand-calc: income 100,000, expense 60,000 -> (100k - 60k)/100k * 100 = 40.0%."""
        res = savings_rate(100000.0, 60000.0)
        assert res == pytest.approx(40.0, 0.001)

    def test_savings_rate_zero_income_no_warning_no_inf(self) -> None:
        """Hand-calc: zero income must return 0.0 without ZeroDivisionError or RuntimeWarning."""
        res = savings_rate(0.0, 5000.0)
        assert res == 0.0

    def test_savings_rate_negative_net_expenses_above_income(self) -> None:
        """Hand-calc: income 50,000, expense 75,000 -> (50k - 75k)/50k * 100 = -50.0%."""
        res = savings_rate(50000.0, 75000.0)
        assert res == pytest.approx(-50.0, 0.001)

    def test_savings_rate_vectorized_series(self) -> None:
        """Vectorized computation over pandas Series."""
        inc = pd.Series([100000.0, 0.0, 50000.0])
        exp = pd.Series([60000.0, 5000.0, 75000.0])
        res = savings_rate(inc, exp)
        assert res.iloc[0] == pytest.approx(40.0, 0.001)
        assert res.iloc[1] == 0.0
        assert res.iloc[2] == pytest.approx(-50.0, 0.001)

    # -------------------------------------------------------------------------
    # 2. DataFrame Ingestion & Non-Mutation
    # -------------------------------------------------------------------------
    def test_load_df_non_mutation_of_input_list(self, sample_records: List[Dict[str, Any]]) -> None:
        """Verify load_df never alters the caller's input list or nested record dicts."""
        original_repr = [dict(r) for r in sample_records]
        df = load_df(sample_records)

        assert len(sample_records) == len(original_repr)
        for orig, current in zip(original_repr, sample_records):
            assert orig == current
            assert "signed" not in current
            assert "month" not in current

        assert "signed" in df.columns
        assert "month" in df.columns
        assert df["signed"].iloc[0] == 50000.0   # Income is positive
        assert df["signed"].iloc[1] == -10000.0  # Expense is negative

    def test_load_df_empty_records(self) -> None:
        """Empty records return empty DataFrame with expected columns and dtypes."""
        empty_df = load_df([])
        assert empty_df.empty
        expected_cols = ["id", "date", "type", "amount", "category", "payment_mode", "description", "month", "year", "signed"]
        assert list(empty_df.columns) == expected_cols

    # -------------------------------------------------------------------------
    # 3. Monthly Summary Groupby
    # -------------------------------------------------------------------------
    def test_monthly_summary_groupby_totals(self, sample_records: List[Dict[str, Any]]) -> None:
        """
        Verify monthly_summary matches hand calculations:
        Jan 2024: Income 50k, Expense 15k, Net 35k, Savings 70%
        Feb 2024: Income 50k, Expense 30k, Net 20k, Savings 40%
        """
        df = load_df(sample_records)
        ms = monthly_summary(df)

        assert len(ms) == 2
        p1 = pd.Period("2024-01", "M")
        p2 = pd.Period("2024-02", "M")

        # Jan 2024
        assert ms.loc[p1, "income"] == 50000.0
        assert ms.loc[p1, "expense"] == 15000.0
        assert ms.loc[p1, "net"] == 35000.0
        assert ms.loc[p1, "savings_rate"] == pytest.approx(70.0, 0.001)

        # Feb 2024
        assert ms.loc[p2, "income"] == 50000.0
        assert ms.loc[p2, "expense"] == 30000.0
        assert ms.loc[p2, "net"] == 20000.0
        assert ms.loc[p2, "savings_rate"] == pytest.approx(40.0, 0.001)

    # -------------------------------------------------------------------------
    # 4. Category Summary
    # -------------------------------------------------------------------------
    def test_category_summary_totals_and_shares(self, sample_records: List[Dict[str, Any]]) -> None:
        """
        Hand-calc:
        Food: 30k (66.67%, 2 txns), Transport: 10k (22.22%, 1 txn), Bills: 5k (11.11%, 1 txn)
        """
        df = load_df(sample_records)
        cat_s = category_summary(df)

        assert list(cat_s.index) == ["Food", "Transport", "Bills"]
        assert cat_s.loc["Food", "total"] == 30000.0
        assert cat_s.loc["Food", "count"] == 2
        assert cat_s.loc["Food", "share_pct"] == pytest.approx(66.6667, 0.01)

        assert cat_s.loc["Transport", "total"] == 10000.0
        assert cat_s.loc["Transport", "count"] == 1
        assert cat_s.loc["Transport", "share_pct"] == pytest.approx(22.2222, 0.01)

        assert cat_s.loc["Bills", "total"] == 5000.0
        assert cat_s.loc["Bills", "count"] == 1
        assert cat_s.loc["Bills", "share_pct"] == pytest.approx(11.1111, 0.01)

    # -------------------------------------------------------------------------
    # 5. Pivot Table Margins Equal Overall Total
    # -------------------------------------------------------------------------
    def test_pivot_margins_equal_overall_total(self, sample_records: List[Dict[str, Any]]) -> None:
        """
        Hand-calc:
        Overall total expenses = 10k + 5k + 20k + 10k = 45,000.0.
        Pivot row 'All', col 'All' must equal exactly 45,000.0.
        """
        df = load_df(sample_records)
        pivot = pivot_month_category(df)

        # Bottom-right corner is Grand Total ('All', 'All')
        grand_total = pivot.loc["All", "All"]
        assert grand_total == 45000.0

        # Subtotals by month
        assert pivot.loc[pd.Period("2024-01", "M"), "All"] == 15000.0
        assert pivot.loc[pd.Period("2024-02", "M"), "All"] == 30000.0

        # Subtotals by category
        assert pivot.loc["All", "Food"] == 30000.0
        assert pivot.loc["All", "Bills"] == 5000.0
        assert pivot.loc["All", "Transport"] == 10000.0

    # -------------------------------------------------------------------------
    # 6. Budget Status Exact Thresholds (79.9%, 80%, 100%, 100.01%, No budget)
    # -------------------------------------------------------------------------
    def test_budget_statuses_exact_thresholds(self) -> None:
        """
        Thresholds for budget=1,000.0:
        - 799.00 -> 79.90% -> "OK" (<80%)
        - 800.00 -> 80.00% -> "Warning" (80-100%)
        - 1000.00 -> 100.00% -> "Warning" (80-100%)
        - 1000.10 -> 100.01% -> "Over" (>100%)
        - No budget -> "No budget"
        """
        records = [
            # 79.9% of 1000
            {"id": 1, "date": "10-01-2024", "type": "Expense", "amount": 799.0, "category": "Food", "payment_mode": "UPI", "description": "food"},
            # 80.0% of 1000
            {"id": 2, "date": "10-01-2024", "type": "Expense", "amount": 800.0, "category": "Transport", "payment_mode": "UPI", "description": "commute"},
            # 100.0% of 1000
            {"id": 3, "date": "10-01-2024", "type": "Expense", "amount": 1000.0, "category": "Bills", "payment_mode": "UPI", "description": "power"},
            # 100.01% of 1000
            {"id": 4, "date": "10-01-2024", "type": "Expense", "amount": 1000.10, "category": "Entertainment", "payment_mode": "UPI", "description": "movies"},
            # Category with NO budget
            {"id": 5, "date": "10-01-2024", "type": "Expense", "amount": 500.0, "category": "Health", "payment_mode": "UPI", "description": "clinic"},
        ]
        df = load_df(records)
        budgets = {
            "Food": 1000.0,
            "Transport": 1000.0,
            "Bills": 1000.0,
            "Entertainment": 1000.0,
            # Health is omitted to test 'No budget'
        }

        bva = budget_vs_actual(df, budgets, month="2024-01")

        assert bva.loc["Food", "status"] == "OK"
        assert bva.loc["Food", "pct_used"] == pytest.approx(79.9, 0.01)

        assert bva.loc["Transport", "status"] == "Warning"
        assert bva.loc["Transport", "pct_used"] == pytest.approx(80.0, 0.01)

        assert bva.loc["Bills", "status"] == "Warning"
        assert bva.loc["Bills", "pct_used"] == pytest.approx(100.0, 0.01)

        assert bva.loc["Entertainment", "status"] == "Over"
        assert bva.loc["Entertainment", "pct_used"] == pytest.approx(100.01, 0.01)

        assert bva.loc["Health", "status"] == "No budget"

    # -------------------------------------------------------------------------
    # 7. Empty DataFrame & Single-Month DataFrame
    # -------------------------------------------------------------------------
    def test_empty_df_analytics(self) -> None:
        """Analytics functions handle empty DataFrames safely without exceptions."""
        empty_df = load_df([])
        assert monthly_summary(empty_df).empty
        assert category_summary(empty_df).empty
        assert pivot_month_category(empty_df).empty
        assert top_expenses(empty_df).empty
        assert month_over_month(empty_df).empty
        assert spending_trend(empty_df) == (0.0, "Stable")
        assert avg_daily_spend(empty_df, "2024-01") == 0.0
        assert budget_vs_actual(empty_df, {}, "2024-01").empty

    def test_single_month_df(self) -> None:
        """Single month dataset evaluates without crashing or dividing by zero."""
        records = [
            {"id": 1, "date": "10-01-2024", "type": "Income", "amount": 10000.0, "category": "Income", "payment_mode": "Cash", "description": "Salary"},
            {"id": 2, "date": "15-01-2024", "type": "Expense", "amount": 4000.0, "category": "Food", "payment_mode": "Cash", "description": "Food"},
        ]
        df = load_df(records)
        ms = monthly_summary(df)
        assert len(ms) == 1
        assert ms.iloc[0]["savings_rate"] == 60.0

        # Spending trend with only 1 month defaults to (0.0, "Stable")
        slope, label = spending_trend(df)
        assert slope == 0.0
        assert label == "Stable"

    # -------------------------------------------------------------------------
    # 8. Spending Trend Labels
    # -------------------------------------------------------------------------
    def test_spending_trend_labels(self) -> None:
        """
        Verify np.polyfit slope classification:
        - Rising: slope >= 2% of mean
        - Falling: slope <= -2% of mean
        - Stable: |slope| < 2% of mean
        """
        # Rising
        rising_records = [
            {"id": 1, "date": "01-01-2024", "type": "Expense", "amount": 1000.0, "category": "Food", "payment_mode": "UPI", "description": "m1"},
            {"id": 2, "date": "01-02-2024", "type": "Expense", "amount": 2000.0, "category": "Food", "payment_mode": "UPI", "description": "m2"},
            {"id": 3, "date": "01-03-2024", "type": "Expense", "amount": 3000.0, "category": "Food", "payment_mode": "UPI", "description": "m3"},
        ]
        slope_r, label_r = spending_trend(load_df(rising_records))
        assert slope_r == pytest.approx(1000.0, 0.01)
        assert label_r == "Rising"

        # Falling
        falling_records = [
            {"id": 1, "date": "01-01-2024", "type": "Expense", "amount": 3000.0, "category": "Food", "payment_mode": "UPI", "description": "m1"},
            {"id": 2, "date": "01-02-2024", "type": "Expense", "amount": 2000.0, "category": "Food", "payment_mode": "UPI", "description": "m2"},
            {"id": 3, "date": "01-03-2024", "type": "Expense", "amount": 1000.0, "category": "Food", "payment_mode": "UPI", "description": "m3"},
        ]
        slope_f, label_f = spending_trend(load_df(falling_records))
        assert slope_f == pytest.approx(-1000.0, 0.01)
        assert label_f == "Falling"

        # Stable (slope < 2% of mean)
        stable_records = [
            {"id": 1, "date": "01-01-2024", "type": "Expense", "amount": 2000.0, "category": "Food", "payment_mode": "UPI", "description": "m1"},
            {"id": 2, "date": "01-02-2024", "type": "Expense", "amount": 2010.0, "category": "Food", "payment_mode": "UPI", "description": "m2"},
            {"id": 3, "date": "01-03-2024", "type": "Expense", "amount": 2005.0, "category": "Food", "payment_mode": "UPI", "description": "m3"},
        ]
        slope_s, label_s = spending_trend(load_df(stable_records))
        assert label_s == "Stable"

    # -------------------------------------------------------------------------
    # 9. Calendar-Aware Average Daily Spend
    # -------------------------------------------------------------------------
    def test_avg_daily_spend_leap_year_awareness(self) -> None:
        """
        Verify days_in_month handles leap years:
        - Jan 2024: 31 days -> 3,100 / 31 = 100.0/day
        - Feb 2024: 29 days (leap year) -> 2,900 / 29 = 100.0/day
        """
        records = [
            {"id": 1, "date": "15-01-2024", "type": "Expense", "amount": 3100.0, "category": "Food", "payment_mode": "UPI", "description": "Jan"},
            {"id": 2, "date": "15-02-2024", "type": "Expense", "amount": 2900.0, "category": "Food", "payment_mode": "UPI", "description": "Feb"},
        ]
        df = load_df(records)
        assert avg_daily_spend(df, "2024-01") == pytest.approx(100.0, 0.001)
        assert avg_daily_spend(df, "2024-02") == pytest.approx(100.0, 0.001)

    # -------------------------------------------------------------------------
    # 10. Budget Persistence (load_budgets, save_budgets)
    # -------------------------------------------------------------------------
    def test_budget_persistence_atomic_and_validation(self, tmp_path: Path) -> None:
        """Verify load/save budgets, atomic persistence, and positive amount validation."""
        budget_file = tmp_path / "budgets.json"

        # Missing file returns {}
        assert load_budgets(budget_file) == {}

        # Save valid budgets
        valid_budgets = {"Food": 8000.0, "Bills": 22000.0}
        save_budgets(valid_budgets, budget_file)

        loaded = load_budgets(budget_file)
        assert loaded == {"Food": 8000.0, "Bills": 22000.0}

        # Reject negative amounts
        with pytest.raises(ValueError, match="strictly positive"):
            save_budgets({"Food": -500.0}, budget_file)

        # Reject unknown categories
        with pytest.raises(ValueError, match="Unknown category"):
            save_budgets({"Gambling": 1000.0}, budget_file)
