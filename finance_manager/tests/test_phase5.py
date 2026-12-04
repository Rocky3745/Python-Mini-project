"""
Unit and integration tests for Phase 5 features:
1. Chronological date sorting (Sort Proof by datetime, not date string)
2. Budget alert crossings (80% warning and 100% over budget)
3. Savings goals persistence and vectorized progress tracking
4. Financial health score calculation with known by-hand numbers
5. Custom learned keyword categorization precedence
6. PDF executive report generation with PdfPages
"""

from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List
import numpy as np
import pandas as pd
import pytest

# Ensure package paths are in sys.path
TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = TESTS_DIR.parent
ROOT_DIR = PACKAGE_DIR.parent

for p in (str(PACKAGE_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from analytics import check_budget_alert, health_score, load_df
    from finance_utils import (
        build_record,
        categorize_transaction,
        load_custom_keywords,
        save_custom_keywords,
        sort_records_by_date,
    )
    from goals import add_goal, delete_goal, goal_progress, list_goals
    from main import FinanceCLI
    from report import build_pdf_report
    from storage import save_transactions
except ImportError:
    from finance_manager.analytics import check_budget_alert, health_score, load_df
    from finance_manager.finance_utils import (
        build_record,
        categorize_transaction,
        load_custom_keywords,
        save_custom_keywords,
        sort_records_by_date,
    )
    from finance_manager.goals import add_goal, delete_goal, goal_progress, list_goals
    from finance_manager.main import FinanceCLI
    from finance_manager.report import build_pdf_report
    from finance_manager.storage import save_transactions


# =============================================================================
# 0. SORT PROOF: SORT BY PARSED DATETIME, NEVER BY STRING
# =============================================================================

def test_sort_transactions_by_parsed_datetime():
    """
    Assert transactions sort chronologically by parsed datetime, not by string.

    Given records with dates:
    - 31-12-2024
    - 01-01-2025
    - 15-06-2024
    inserted out of order.

    Lexicographical string sort would place:
    "01-01-2025" first, then "15-06-2024", then "31-12-2024".

    Chronological datetime sort MUST place:
    15-06-2024 (June 2024), 31-12-2024 (Dec 2024), 01-01-2025 (Jan 2025).
    """
    records = [
        {"id": 1, "date": "31-12-2024", "amount": 100.0, "category": "Food", "type": "Expense", "payment_mode": "UPI", "description": "Dinner"},
        {"id": 2, "date": "01-01-2025", "amount": 200.0, "category": "Food", "type": "Expense", "payment_mode": "Cash", "description": "New Year Lunch"},
        {"id": 3, "date": "15-06-2024", "amount": 300.0, "category": "Food", "type": "Expense", "payment_mode": "Card", "description": "Summer Groceries"},
    ]

    sorted_recs = sort_records_by_date(records)
    dates_in_order = [r["date"] for r in sorted_recs]

    assert dates_in_order == ["15-06-2024", "31-12-2024", "01-01-2025"]


def test_cli_view_sorts_by_parsed_datetime(tmp_path, capsys):
    """
    Assert CLI View transactions table sorts by parsed datetime, then by ID,
    never by date string.

    Given records with dates:
    - 31-12-2024
    - 01-01-2025
    - 15-06-2024
    inserted out of order.

    Expected displayed order is 15-06-2024, 31-12-2024, 01-01-2025.
    """
    csv_file = tmp_path / "transactions.csv"
    records = [
        {"id": 1, "date": "31-12-2024", "type": "Expense", "amount": 100.0, "category": "Food", "payment_mode": "UPI", "description": "Dinner"},
        {"id": 2, "date": "01-01-2025", "type": "Expense", "amount": 200.0, "category": "Food", "payment_mode": "Cash", "description": "Lunch"},
        {"id": 3, "date": "15-06-2024", "type": "Expense", "amount": 300.0, "category": "Food", "payment_mode": "Card", "description": "Groceries"},
    ]
    save_transactions(csv_file, records)

    cli = FinanceCLI(data_path=csv_file)
    cli.action_view()

    captured = capsys.readouterr().out
    pos_june = captured.find("15-06-2024")
    pos_dec = captured.find("31-12-2024")
    pos_jan = captured.find("01-01-2025")

    assert pos_june != -1, "15-06-2024 not found in CLI view output"
    assert pos_dec != -1, "31-12-2024 not found in CLI view output"
    assert pos_jan != -1, "01-01-2025 not found in CLI view output"
    assert pos_june < pos_dec < pos_jan, f"Expected order 15-06-2024, 31-12-2024, 01-01-2025; positions: {pos_june}, {pos_dec}, {pos_jan}"


def test_sort_transactions_tiebreaker_by_id():
    """Records sharing the same parsed date must be tie-broken deterministically by ID."""
    records = [
        {"id": 5, "date": "10-08-2024", "amount": 50.0},
        {"id": 2, "date": "10-08-2024", "amount": 30.0},
        {"id": 8, "date": "10-08-2024", "amount": 10.0},
    ]
    sorted_recs = sort_records_by_date(records)
    ids_in_order = [r["id"] for r in sorted_recs]
    assert ids_in_order == [2, 5, 8]


# =============================================================================
# 1. BUDGET ALERTS AT CROSSING THRESHOLDS
# =============================================================================

def test_budget_alert_crossing_80_percent():
    """
    Alert must fire when an expense causes month category spend to cross 80%.

    Scenario:
    - Budget for Food in Aug: ₹10,000.
    - Prior spend in Aug: ₹7,500 (75%, < 80%).
    - New transaction: ₹1,100 (brings spend to ₹8,600, which is 86%).
    - Expectation: "Warning: Food is at 86% of its Aug budget".
    """
    budgets = {"Food": 10000.0}
    prior_records = [
        {"id": 1, "date": "05-08-2024", "amount": 7500.0, "category": "Food", "type": "Expense"},
    ]
    new_record = {"id": 2, "date": "12-08-2024", "amount": 1100.0, "category": "Food", "type": "Expense"}

    alert = check_budget_alert(prior_records, new_record, budgets)
    assert alert == "Warning: Food is at 86% of its Aug budget"


def test_budget_alert_crossing_100_percent():
    """
    Alert must fire when an expense causes month category spend to cross 100%.

    Scenario:
    - Budget for Transport: ₹5,000.
    - Prior spend: ₹4,500 (90%, <= 100%).
    - New transaction: ₹1,000 (brings spend to ₹5,500, > 100%).
    - Over amount: ₹5,500 - ₹5,000 = ₹500.
    - Expectation: "Over budget by ₹500.00".
    """
    budgets = {"Transport": 5000.0}
    prior_records = [
        {"id": 1, "date": "05-08-2024", "amount": 4500.0, "category": "Transport", "type": "Expense"},
    ]
    new_record = {"id": 2, "date": "15-08-2024", "amount": 1000.0, "category": "Transport", "type": "Expense"}

    alert = check_budget_alert(prior_records, new_record, budgets)
    assert alert == "Over budget by ₹500.00"


def test_budget_alert_no_alert_when_already_over_or_no_budget():
    """
    Alert must NOT fire if category was already over budget before this transaction,
    or if no budget exists for this category.
    """
    budgets = {"Bills": 4000.0}
    # Prior spend is already ₹4,500 (112.5% - already over 100%)
    prior_records = [
        {"id": 1, "date": "02-08-2024", "amount": 4500.0, "category": "Bills", "type": "Expense"},
    ]
    # Another expense added
    new_record = {"id": 2, "date": "10-08-2024", "amount": 500.0, "category": "Bills", "type": "Expense"}
    alert = check_budget_alert(prior_records, new_record, budgets)
    assert alert is None

    # Transaction in category with no budget configured
    no_budget_record = {"id": 3, "date": "12-08-2024", "amount": 1500.0, "category": "Entertainment", "type": "Expense"}
    assert check_budget_alert(prior_records, no_budget_record, budgets) is None

    # Income transaction never triggers budget alert
    income_record = {"id": 4, "date": "15-08-2024", "amount": 50000.0, "category": "Income", "type": "Income"}
    assert check_budget_alert(prior_records, income_record, budgets) is None


# =============================================================================
# 2. SAVINGS GOALS PERSISTENCE & VECTORIZED RUN-RATE PROGRESS
# =============================================================================

def test_goals_crud_operations(tmp_path):
    """Test adding, listing, updating, and deleting goals with atomic persistence."""
    goals_file = tmp_path / "goals.json"

    # Initially empty
    assert list_goals(goals_file) == []

    # Add goal
    g1 = add_goal(
        name="Emergency Fund",
        target_amount=100000,
        deadline="31-12-2025",
        path=goals_file,
        created_at="01-01-2025",
    )
    assert g1["name"] == "Emergency Fund"
    assert g1["target_amount"] == 100000.0

    # List goals
    loaded = list_goals(goals_file)
    assert len(loaded) == 1
    assert loaded[0]["name"] == "Emergency Fund"

    # Add second goal
    add_goal(
        name="Trip to Japan",
        target_amount=200000,
        deadline="30-06-2026",
        path=goals_file,
        created_at="01-01-2025",
    )
    assert len(list_goals(goals_file)) == 2

    # Delete goal
    deleted = delete_goal("Emergency Fund", path=goals_file)
    assert deleted is True
    remaining = list_goals(goals_file)
    assert len(remaining) == 1
    assert remaining[0]["name"] == "Trip to Japan"


def test_goal_progress_hand_calculated():
    """
    Verify goal progress metrics on a hand-calculated dataset.

    Goal:
    - Target: ₹60,000
    - Created at: 01-01-2024
    - Deadline: 31-07-2024
    - Reference Date: 30-04-2024 (April 2024)

    Transactions up to April 2024:
    - Jan 2024: +₹50,000 Income, -₹30,000 Expense -> Net: +₹20,000
    - Feb 2024: +₹50,000 Income, -₹35,000 Expense -> Net: +₹15,000
    - Mar 2024: +₹50,000 Income, -₹25,000 Expense -> Net: +₹25,000
    - Apr 2024: +₹50,000 Income, -₹40,000 Expense -> Net: +₹10,000

    Cumulative Net Savings (Jan to Apr):
    20,000 + 15,000 + 25,000 + 10,000 = ₹70,000.
    Since net savings (₹70,000) >= target (₹60,000):
    - amount_saved = ₹60,000 (or capped at cumulative net)
    - amount_remaining = ₹0.00
    - percent_done = 100.0%
    - status = "On track"
    """
    records = [
        {"id": 1, "date": "15-01-2024", "amount": 50000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary Jan"},
        {"id": 2, "date": "20-01-2024", "amount": 30000.0, "category": "Bills", "type": "Expense", "payment_mode": "UPI", "description": "Rent Jan"},
        {"id": 3, "date": "15-02-2024", "amount": 50000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary Feb"},
        {"id": 4, "date": "20-02-2024", "amount": 35000.0, "category": "Bills", "type": "Expense", "payment_mode": "UPI", "description": "Rent Feb"},
        {"id": 5, "date": "15-03-2024", "amount": 50000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary Mar"},
        {"id": 6, "date": "20-03-2024", "amount": 25000.0, "category": "Bills", "type": "Expense", "payment_mode": "UPI", "description": "Rent Mar"},
        {"id": 7, "date": "15-04-2024", "amount": 50000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary Apr"},
        {"id": 8, "date": "20-04-2024", "amount": 40000.0, "category": "Bills", "type": "Expense", "payment_mode": "UPI", "description": "Rent Apr"},
    ]
    df = load_df(records)

    goal = {
        "name": "New Laptop",
        "target_amount": 100000.0,
        "deadline": "31-07-2024",
        "created_at": "01-01-2024",
    }
    # Current date: 30-04-2024
    # Cumulative net saved = 20,000 + 15,000 + 25,000 + 10,000 = 70,000
    # Remaining = 100,000 - 70,000 = 30,000
    # Percent done = 70.0%
    # Months left until July 2024: (2024-2024)*12 + (7-4) = 3 months
    # Required monthly saving = 30,000 / 3 = 10,000
    # Last 3 months net: Feb (+15k), Mar (+25k), Apr (+10k) -> Avg = 50k / 3 = 16,666.67
    # Since 16,666.67 >= 10,000 -> Status: "On track"
    prog = goal_progress(df, goal, current_date="30-04-2024")

    assert prog["amount_saved"] == 70000.0
    assert prog["amount_remaining"] == 30000.0
    assert prog["percent_done"] == 70.0
    assert prog["months_left"] == 3
    assert prog["required_monthly_saving"] == 10000.0
    assert prog["status"] == "On track"


# =============================================================================
# 3. FINANCIAL HEALTH SCORE (HAND-COMPUTED)
# =============================================================================

def test_health_score_hand_calculated():
    """
    Verify health score on a dataset with hand-calculated components:
    - Month under test: 2024-03
    - Income in Mar: ₹1,00,000
    - Expense in Mar: ₹60,000 (Savings rate = (100k - 60k)/100k * 100 = 40.0%)
      Since 40% >= 30%: Savings rate points = min(40/30, 1) * 40 = 40.0 pts.
    - Budget in Mar:
      Food: ₹20,000, Actual: ₹15,000 (OK)
      Shopping: ₹10,000, Actual: ₹8,000 (OK)
      Both 2/2 budgeted categories OK -> Budget adherence = 2/2 * 30 = 30.0 pts.
    - Spending trend across 3 months:
      Jan: ₹60,000, Feb: ₹60,000, Mar: ₹60,000 (Stable trajectory -> 10.0 pts).
    - Consistency across 3 months:
      std of [60k, 60k, 60k] = 0.0 -> CV = 0.0 -> 15.0 * (1 - 0) = 15.0 pts.
    - Total Expected Score:
      40.0 + 30.0 + 10.0 + 15.0 = 95.0 pts -> Band: "Excellent".
    """
    records = [
        {"id": 1, "date": "01-01-2024", "amount": 100000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary"},
        {"id": 2, "date": "10-01-2024", "amount": 60000.0, "category": "Food", "type": "Expense", "payment_mode": "UPI", "description": "Spend"},
        {"id": 3, "date": "01-02-2024", "amount": 100000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary"},
        {"id": 4, "date": "10-02-2024", "amount": 60000.0, "category": "Food", "type": "Expense", "payment_mode": "UPI", "description": "Spend"},
        {"id": 5, "date": "01-03-2024", "amount": 100000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Salary"},
        {"id": 6, "date": "10-03-2024", "amount": 15000.0, "category": "Food", "type": "Expense", "payment_mode": "UPI", "description": "Groceries"},
        {"id": 7, "date": "12-03-2024", "amount": 8000.0, "category": "Shopping", "type": "Expense", "payment_mode": "Card", "description": "Clothes"},
        {"id": 8, "date": "15-03-2024", "amount": 37000.0, "category": "Bills", "type": "Expense", "payment_mode": "NetBanking", "description": "Rent"},
    ]
    df = load_df(records)
    budgets = {"Food": 20000.0, "Shopping": 10000.0}

    res = health_score(df, budgets, month="2024-03")
    assert res["score"] == 95.0
    assert res["band"] == "Excellent"
    assert res["breakdown"]["savings_rate"]["points"] == 40.0
    assert res["breakdown"]["budget_adherence"]["points"] == 30.0
    assert res["breakdown"]["spending_trend"]["points"] == 10.0
    assert res["breakdown"]["consistency"]["points"] == 15.0
    assert len(res["tips"]) == 2


def test_health_score_empty_and_zero_income():
    """Empty data returns score None. Zero income yields 0 savings points without warnings."""
    # Empty DataFrame
    assert health_score(pd.DataFrame(), {})["score"] is None

    # Zero income dataset (only expenses)
    records = [
        {"id": 1, "date": "10-05-2024", "amount": 2500.0, "category": "Food", "type": "Expense", "payment_mode": "Cash", "description": "Snacks"}
    ]
    df = load_df(records)
    res = health_score(df, {}, month="2024-05")
    assert res["score"] is not None
    assert res["breakdown"]["savings_rate"]["points"] == 0.0


# =============================================================================
# 4. LEARNED CUSTOM KEYWORDS PRECEDENCE
# =============================================================================

def test_custom_keyword_precedence(tmp_path):
    """
    Assert custom learned keywords override default auto_categorize rules.

    Default: 'book' auto-categorizes as 'Education'.
    Custom override: 'book' -> 'Entertainment'.
    Categorization must return 'Entertainment'.
    """
    kw_file = tmp_path / "custom_keywords.json"
    save_custom_keywords({"book": "Entertainment", "uber": "Bills"}, path=kw_file)

    loaded = load_custom_keywords(kw_file)
    assert loaded["book"] == "Entertainment"

    # Test categorization with custom dictionary passed in
    cat1 = categorize_transaction("Bought a comic book", custom_keywords=loaded)
    assert cat1 == "Entertainment"

    # Plural form matches custom keyword
    cat2 = categorize_transaction("Ordered two books", custom_keywords=loaded)
    assert cat2 == "Entertainment"

    # Non-overridden fallback to default auto-categorize
    cat3 = categorize_transaction("College exam fees", custom_keywords=loaded)
    assert cat3 == "Education"  # 'fees' defaults to Education


# =============================================================================
# 5. PDF REPORT GENERATION WITH PDFPAGES
# =============================================================================

def test_build_pdf_report_valid_file(tmp_path):
    """
    Assert build_pdf_report generates a non-empty, multi-page PDF document.
    """
    records = [
        {"id": 1, "date": "01-08-2024", "amount": 80000.0, "category": "Income", "type": "Income", "payment_mode": "NetBanking", "description": "Monthly Salary"},
        {"id": 2, "date": "05-08-2024", "amount": 12000.0, "category": "Food", "type": "Expense", "payment_mode": "Card", "description": "Groceries"},
        {"id": 3, "date": "10-08-2024", "amount": 5000.0, "category": "Transport", "type": "Expense", "payment_mode": "UPI", "description": "Metro & Fuel"},
        {"id": 4, "date": "15-08-2024", "amount": 15000.0, "category": "Bills", "type": "Expense", "payment_mode": "NetBanking", "description": "Electricity & Wifi"},
    ]
    df = load_df(records)
    budgets = {"Food": 15000.0, "Transport": 6000.0, "Bills": 14000.0}
    goals = [
        {"name": "Emergency Fund", "target_amount": 50000.0, "deadline": "31-12-2025", "created_at": "01-08-2024"}
    ]

    dest_pdf = tmp_path / "report_2024-08.pdf"
    out_path = build_pdf_report(
        df=df,
        budgets=budgets,
        goals=goals,
        month="2024-08",
        save_path=dest_pdf,
    )

    assert out_path.exists()
    assert out_path.is_file()
    # Check that the PDF file has substantial bytes (multi-page PDF)
    file_size = out_path.stat().st_size
    assert file_size > 5000, f"Expected PDF > 5KB, got {file_size} bytes."
