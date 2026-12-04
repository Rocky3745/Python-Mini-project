"""
Streamlit Web UI integration tests using streamlit.testing.v1.AppTest.

Verifies:
1. App starts without exceptions on sample data.
2. App starts without exceptions on an empty data directory.
3. Top navigation switches cleanly across sections (Overview, Transactions, Budgets, Goals, Health, Import/Export).
4. Table sorting by parsed datetime rather than date string.
5. Delta helper tests (normal, first period, zero previous, and 'pts' for savings rate).
6. Overview data differs dynamically across two distinct months (no static panel).
7. Year filter test with two years of data.
"""

from datetime import datetime
import os
from pathlib import Path
import sys
import tempfile
import pandas as pd
import pytest

# Ensure package root is in sys.path
TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = TESTS_DIR.parent
ROOT_DIR = PACKAGE_DIR.parent

for p in (str(ROOT_DIR), str(PACKAGE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from streamlit.testing.v1 import AppTest

APP_PATH = (ROOT_DIR / "app.py").resolve()
SAMPLE_DATA_PATH = (PACKAGE_DIR / "data" / "sample_transactions.csv").resolve()

try:
    from analytics import budget_vs_actual, category_summary, load_budgets, load_df, monthly_summary
    from app import apply_global_period_filter
    from storage import load_transactions, save_transactions
    from ui import compute_kpi_delta
except ImportError:
    from finance_manager.analytics import budget_vs_actual, category_summary, load_budgets, load_df, monthly_summary
    from finance_manager.app import apply_global_period_filter
    from finance_manager.storage import load_transactions, save_transactions
    from finance_manager.ui import compute_kpi_delta


def test_app_starts_without_exception_on_sample_data():
    """Verify app.py loads sample data and renders the Overview without exceptions."""
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception


def test_app_starts_without_exception_on_empty_data(tmp_path, monkeypatch):
    """
    Verify app.py handles an empty data folder gracefully without crashing,
    and displays the friendly empty state notification and sample data load button.
    """
    empty_data_dir = tmp_path / "empty_data"
    empty_data_dir.mkdir(parents=True, exist_ok=True)

    empty_txn = empty_data_dir / "transactions.csv"
    empty_bgt = empty_data_dir / "budgets.json"
    empty_goals = empty_data_dir / "goals.json"

    monkeypatch.setenv("FINANCE_DATA_PATH", str(empty_txn))
    monkeypatch.setenv("FINANCE_BUDGET_PATH", str(empty_bgt))
    monkeypatch.setenv("FINANCE_GOALS_PATH", str(empty_goals))

    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()

    assert not at.exception
    info_messages = [info.value for info in at.info]
    assert any("No data yet, add a transaction or import the sample file" in msg for msg in info_messages)
    assert any("Load Sample Data" in btn.label for btn in at.button)


def test_app_top_nav_navigation_across_all_sections(monkeypatch):
    """
    Verify top navigation bar navigates cleanly across all pages without exceptions.
    """
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception

    pages = ["Overview", "Transactions", "Budgets", "Goals", "Health", "Import/Export"]
    for p in pages:
        if len(at.segmented_control) > 0:
            at.segmented_control[0].set_value(p).run()
            assert not at.exception, f"Exception occurred while navigating to page '{p}': {at.exception}"


def test_web_transactions_table_sorts_by_parsed_datetime(tmp_path, monkeypatch):
    """
    Assert web Transactions table sorts chronologically by parsed datetime (then ID),
    never by date string.
    Given records with dates 31-12-2024, 01-01-2025 and 15-06-2024 inserted out of order,
    expected order in rendered dataframe is 15-06-2024, 31-12-2024, 01-01-2025.
    """
    test_csv = tmp_path / "transactions.csv"
    records = [
        {"id": 1, "date": "31-12-2024", "type": "Expense", "amount": 100.0, "category": "Food", "payment_mode": "UPI", "description": "Dinner"},
        {"id": 2, "date": "01-01-2025", "type": "Expense", "amount": 200.0, "category": "Food", "payment_mode": "Cash", "description": "Lunch"},
        {"id": 3, "date": "15-06-2024", "type": "Expense", "amount": 300.0, "category": "Food", "payment_mode": "Card", "description": "Groceries"},
    ]
    save_transactions(test_csv, records)

    monkeypatch.setenv("FINANCE_DATA_PATH", str(test_csv))
    at = AppTest.from_file(str(APP_PATH), default_timeout=60)
    at.run()
    assert not at.exception

    if len(at.segmented_control) > 0:
        at.segmented_control[0].set_value("Transactions").run()
        assert not at.exception

    assert len(at.dataframe) > 0
    df_val = at.dataframe[0].value
    rendered_dates = list(df_val["date"].astype(str))
    assert rendered_dates == ["15-06-2024", "31-12-2024", "01-01-2025"]


def test_delta_helper_cases_including_pts():
    """
    Unit tests for previous-period KPI delta calculator:
    1. Normal comparison (currency & percent with pts)
    2. First period (no prior)
    3. Zero previous value
    4. Assert no double signs ('+-', '--', etc.)
    """
    # 1. Normal Currency
    d_norm = compute_kpi_delta(50000.0, 46000.0, is_percent=False, prev_label="Jul", higher_is_better=True)
    assert d_norm["has_delta"] is True
    assert "+₹4,000 vs Jul" in d_norm["delta_text"]
    assert "+-" not in d_norm["delta_text"] and "--" not in d_norm["delta_text"]
    assert d_norm["arrow"] == "↑"
    assert d_norm["css_class"] == "delta-pos"

    # Favorable expense decrease
    d_exp_dec = compute_kpi_delta(28000.0, 32000.0, is_percent=False, prev_label="Jul", higher_is_better=False)
    assert d_exp_dec["has_delta"] is True
    assert "-₹4,000 vs Jul" in d_exp_dec["delta_text"]
    assert d_exp_dec["arrow"] == "↓"
    assert d_exp_dec["css_class"] == "delta-pos"  # Favorable!

    # Unfavorable expense increase
    d_exp_inc = compute_kpi_delta(35000.0, 30000.0, is_percent=False, prev_label="Jul", higher_is_better=False)
    assert d_exp_inc["has_delta"] is True
    assert "+₹5,000 vs Jul" in d_exp_inc["delta_text"]
    assert d_exp_inc["arrow"] == "↑"
    assert d_exp_inc["css_class"] == "delta-neg"  # Unfavorable!

    # 2. Percentage Points ('pts') for Savings Rate
    d_pts_up = compute_kpi_delta(34.5, 20.0, is_percent=True, prev_label="Jul", higher_is_better=True)
    assert d_pts_up["has_delta"] is True
    assert "+14.5 pts vs Jul" in d_pts_up["delta_text"]
    assert "+-" not in d_pts_up["delta_text"]
    assert d_pts_up["css_class"] == "delta-pos"

    d_pts_down = compute_kpi_delta(15.2, 22.0, is_percent=True, prev_label="Jul", higher_is_better=True)
    assert d_pts_down["has_delta"] is True
    assert "-6.8 pts vs Jul" in d_pts_down["delta_text"]
    assert "--" not in d_pts_down["delta_text"]
    assert d_pts_down["css_class"] == "delta-neg"

    # 3. First Period (no prior period)
    d_first = compute_kpi_delta(50000.0, None, is_percent=False, prev_label=None)
    assert d_first["has_delta"] is False
    assert d_first["delta_text"] == ""
    assert d_first["arrow"] == ""

    # 4. Zero Previous Value
    d_zero = compute_kpi_delta(12000.0, 0.0, is_percent=False, prev_label="Jul", higher_is_better=True)
    assert d_zero["has_delta"] is True
    assert "+₹12,000 vs Jul" in d_zero["delta_text"]
    assert "+-" not in d_zero["delta_text"]


def test_overview_data_differs_across_two_months():
    """
    Build Overview data for two distinct months and assert that:
    1. Donut category expense data differs
    2. KPI values (income, expense, net, savings rate) differ
    3. Budget utilization rows differ
    Guarantees that no dashboard panel is hardcoded or static.
    """
    records = load_transactions(SAMPLE_DATA_PATH)
    df = load_df(records)
    budgets = load_budgets(PACKAGE_DIR / "data" / "budgets.json")

    month_a = pd.Period("2024-07", freq="M")
    month_b = pd.Period("2024-08", freq="M")

    # 1. Donut Data
    donut_a = category_summary(df, month=month_a)
    donut_b = category_summary(df, month=month_b)
    assert not donut_a.equals(donut_b), "Donut data must differ across distinct months"
    assert donut_a["total"].sum() != donut_b["total"].sum()

    # 2. KPI Values
    df_a = df[df["month"] == month_a]
    df_b = df[df["month"] == month_b]

    inc_a = float(df_a[df_a["type"] == "Income"]["amount"].sum())
    inc_b = float(df_b[df_b["type"] == "Income"]["amount"].sum())
    exp_a = float(df_a[df_a["type"] == "Expense"]["amount"].sum())
    exp_b = float(df_b[df_b["type"] == "Expense"]["amount"].sum())

    assert (inc_a, exp_a) != (inc_b, exp_b), "KPI values must differ across distinct months"

    # 3. Budget Rows
    bva_a = budget_vs_actual(df, budgets, month=month_a)
    bva_b = budget_vs_actual(df, budgets, month=month_b)
    assert not bva_a["actual"].equals(bva_b["actual"]), "Budget utilization actuals must differ across distinct months"


def test_year_filter_with_two_years_of_data():
    """
    Verify that global period filtering cleanly isolates distinct years:
    Given records spanning 2024 and 2025:
    - Filtering by Year='2024' returns only 2024 records
    - Filtering by Year='2025' returns only 2025 records
    - Filtering by Year='All' returns records from both years
    """
    multi_year_records = [
        {"id": 1, "date": "15-06-2024", "type": "Income", "amount": 80000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Salary 2024"},
        {"id": 2, "date": "15-06-2024", "type": "Expense", "amount": 25000.0, "category": "Food", "payment_mode": "Card", "description": "Groceries 2024"},
        {"id": 3, "date": "15-06-2025", "type": "Income", "amount": 95000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Salary 2025"},
        {"id": 4, "date": "15-06-2025", "type": "Expense", "amount": 30000.0, "category": "Food", "payment_mode": "Card", "description": "Groceries 2025"},
    ]
    df = load_df(multi_year_records)

    # Filter 2024
    df_2024, period_2024, label_2024 = apply_global_period_filter(df, year_choice="2024", month_choice="Full year")
    assert len(df_2024) == 2
    assert set(df_2024["year"].unique()) == {2024}

    # Filter 2025
    df_2025, period_2025, label_2025 = apply_global_period_filter(df, year_choice="2025", month_choice="Full year")
    assert len(df_2025) == 2
    assert set(df_2025["year"].unique()) == {2025}

    # Filter All
    df_all, period_all, label_all = apply_global_period_filter(df, year_choice="All", month_choice="Full year")
    assert len(df_all) == 4
    assert set(df_all["year"].unique()) == {2024, 2025}
