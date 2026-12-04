"""
Unit tests for visual dashboard (dashboard.py) and financial formatting helpers.

Covers:
- Indian short currency formatter (format_inr_short) table and edge cases
- Donut pie chart data preparation and threshold slice merging (prepare_pie_data)
- Category color palette coverage for all standard categories + Other
- Dashboard figure generation and empty DataFrame resilience
- Single-month dataset handling without polyfit failure
- Headless dashboard saving to disk (non-empty PNG)
- Proper figure cleanup and closure to prevent memory leaks
- Arithmetic half-up rounding helper (round_half_up)
"""

import os
from pathlib import Path
from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from finance_manager.analytics import load_df
from finance_manager.dashboard import (
    CATEGORY_COLORS,
    SAVINGS_GOAL,
    STATUS_COLORS,
    build_dashboard,
    compute_budget_insight,
    format_inr_short,
    parse_month,
    prepare_pie_data,
    save_dashboard,
    view_dashboard,
)
from finance_manager.finance_utils import CATEGORIES, round_half_up


# =============================================================================
# 1. INDIAN SHORT CURRENCY FORMATTER TESTS
# =============================================================================

@pytest.mark.parametrize(
    "input_val, expected",
    [
        (0, "₹0"),
        (0.0, "₹0"),
        (999, "₹999"),
        (85000, "₹85K"),
        (120000, "₹1.2L"),
        (15000000, "₹1.5Cr"),
        (-85000, "-₹85K"),
        (-120000, "-₹1.2L"),
        (-15000000, "-₹1.5Cr"),
        (50, "₹50"),
        (999.5, "₹999.5"),
        (85500, "₹85.5K"),
        (125000, "₹1.25L"),
        (100000, "₹1L"),
        (10000000, "₹1Cr"),
    ],
)
def test_format_inr_short_table(input_val, expected):
    """Verify format_inr_short accurately formats numbers according to Indian short scale."""
    assert format_inr_short(input_val) == expected


# =============================================================================
# 2. PIE CHART DATA PREPARATION TESTS
# =============================================================================

def test_prepare_pie_data_merges_small_slices():
    """Verify slices under 3% are aggregated into 'Other' and zero spend is skipped."""
    raw_series = pd.Series({
        "Food": 5000.0,        # 50.0%
        "Bills": 3000.0,       # 30.0%
        "Shopping": 1500.0,    # 15.0%
        "Health": 200.0,       # 2.0% (<3% -> Other)
        "Transport": 200.0,    # 2.0% (<3% -> Other)
        "Education": 100.0,    # 1.0% (<3% -> Other)
        "Uncategorized": 0.0,  # 0 spend -> skipped
    })

    result = prepare_pie_data(raw_series, threshold_pct=3.0)

    # Health (200) + Transport (200) + Education (100) = 500 into Other
    assert "Uncategorized" not in result
    assert "Health" not in result
    assert "Transport" not in result
    assert "Education" not in result

    assert result["Food"] == 5000.0
    assert result["Bills"] == 3000.0
    assert result["Shopping"] == 1500.0
    assert result["Other"] == 500.0

    # Sorted descending
    assert list(result.index) == ["Food", "Bills", "Shopping", "Other"]


def test_prepare_pie_data_empty_or_zero():
    """Verify empty series or series with all non-positive values return an empty Series."""
    empty_res = prepare_pie_data(pd.Series(dtype=float))
    assert empty_res.empty

    none_res = prepare_pie_data(None)
    assert none_res.empty

    zero_res = prepare_pie_data(pd.Series({"Food": 0.0, "Bills": -100.0}))
    assert zero_res.empty


# =============================================================================
# 3. COLOR PALETTE TESTS
# =============================================================================

def test_category_colors_covers_all_categories():
    """Verify CATEGORY_COLORS contains unique mappings for every category in CATEGORIES plus 'Other'."""
    expected_categories = set(CATEGORIES) | {"Other"}
    for cat in expected_categories:
        assert cat in CATEGORY_COLORS, f"Missing color definition for category '{cat}'"
        color = CATEGORY_COLORS[cat]
        assert color.startswith("#") and len(color) == 7, f"Invalid hex color '{color}' for category '{cat}'"

    # Bills color must differ from status red
    assert CATEGORY_COLORS["Bills"].lower() != STATUS_COLORS["Over"].lower()
    # Colors must be unique per category
    assert len(set(CATEGORY_COLORS.values())) == len(CATEGORY_COLORS)


def test_status_colors_completeness():
    """Verify STATUS_COLORS covers all budget comparison statuses."""
    for stat in ["OK", "Warning", "Over", "No budget"]:
        assert stat in STATUS_COLORS
        color = STATUS_COLORS[stat]
        assert color.startswith("#") and len(color) == 7


# =============================================================================
# 4. DASHBOARD GENERATION & RESILIENCE TESTS
# =============================================================================

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Fixture providing multi-month sample transactions."""
    records = [
        {"id": 1, "date": "10-01-2024", "type": "Income", "amount": 60000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Salary"},
        {"id": 2, "date": "12-01-2024", "type": "Expense", "amount": 12000.0, "category": "Food", "payment_mode": "UPI", "description": "Groceries"},
        {"id": 3, "date": "15-01-2024", "type": "Expense", "amount": 5000.0, "category": "Bills", "payment_mode": "UPI", "description": "Electricity"},
        {"id": 4, "date": "10-02-2024", "type": "Income", "amount": 60000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Salary"},
        {"id": 5, "date": "14-02-2024", "type": "Expense", "amount": 18000.0, "category": "Food", "payment_mode": "UPI", "description": "Dining out"},
        {"id": 6, "date": "18-02-2024", "type": "Expense", "amount": 7000.0, "category": "Shopping", "payment_mode": "Card", "description": "Clothes"},
        {"id": 7, "date": "10-03-2024", "type": "Income", "amount": 65000.0, "category": "Income", "payment_mode": "NetBanking", "description": "Salary"},
        {"id": 8, "date": "15-03-2024", "type": "Expense", "amount": 25000.0, "category": "Food", "payment_mode": "UPI", "description": "Party"},
    ]
    return load_df(records)


def test_dashboard_empty_df_no_crash():
    """Verify build_dashboard gracefully renders a figure without crashing on empty DataFrame."""
    empty_df = load_df([])
    fig = build_dashboard(empty_df, budgets=None, month="2024-01")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_dashboard_single_month_no_crash():
    """Verify build_dashboard functions smoothly with a 1-month dataset without polyfit failure."""
    single_records = [
        {"id": 1, "date": "10-01-2024", "type": "Income", "amount": 50000.0, "category": "Income", "payment_mode": "UPI", "description": "Salary"},
        {"id": 2, "date": "15-01-2024", "type": "Expense", "amount": 10000.0, "category": "Food", "payment_mode": "Card", "description": "Food"},
    ]
    df = load_df(single_records)
    budgets = {"Food": 15000.0}
    fig = build_dashboard(df, budgets=budgets, month="2024-01")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


def test_dashboard_no_budgets_message(sample_df):
    """Verify dashboard builds without error when budgets is None."""
    fig = build_dashboard(sample_df, budgets=None, month="2024-03")
    assert isinstance(fig, plt.Figure)
    plt.close(fig)


# =============================================================================
# 5. DASHBOARD SAVING & FILE CREATION TESTS
# =============================================================================

def test_save_dashboard_creates_non_empty_file(sample_df, tmp_path):
    """Verify save_dashboard writes a non-empty PNG file to the specified location."""
    out_file = tmp_path / "test_report.png"
    budgets = {"Food": 15000.0, "Bills": 6000.0, "Shopping": 8000.0}

    saved_path = save_dashboard(sample_df, budgets=budgets, month="2024-03", save_path=out_file)

    assert Path(saved_path).is_file()
    assert os.path.getsize(saved_path) > 0


def test_figure_closed_after_save(sample_df, tmp_path):
    """Verify all matplotlib figures are closed after save_dashboard completes."""
    # Ensure starting clean
    plt.close("all")
    assert len(plt.get_fignums()) == 0

    out_file = tmp_path / "closed_check.png"
    save_dashboard(sample_df, budgets={}, month="2024-02", save_path=out_file)

    # Figures should be completely closed
    assert len(plt.get_fignums()) == 0


# =============================================================================
# 6. ARITHMETIC ROUND_HALF_UP TESTS
# =============================================================================

@pytest.mark.parametrize(
    "val, decimals, expected",
    [
        (56.25, 1, 56.3),
        (56.24, 1, 56.2),
        (56.26, 1, 56.3),
        (0.125, 2, 0.13),
        (0.124, 2, 0.12),
        (-2.5, 0, -3.0),
        (100.0, 1, 100.0),
    ],
)
def test_round_half_up_cases(val, decimals, expected):
    """Verify round_half_up applies true half-up arithmetic rounding."""
    assert round_half_up(val, decimals) == pytest.approx(expected)


# =============================================================================
# 7. BUDGET INSIGHT HELPER TESTS
# =============================================================================

def test_compute_budget_insight_over_budget():
    """Verify compute_budget_insight identifies the largest over-budget driver."""
    records = [
        {"id": 1, "date": "10-08-2024", "type": "Expense", "amount": 24999.0, "category": "Shopping", "payment_mode": "Card", "description": "Gadgets"},
        {"id": 2, "date": "12-08-2024", "type": "Expense", "amount": 26198.0, "category": "Bills", "payment_mode": "NetBanking", "description": "Rent & Electricity"},
        {"id": 3, "date": "15-08-2024", "type": "Expense", "amount": 15000.0, "category": "Food", "payment_mode": "UPI", "description": "Dining"},
    ]
    df = load_df(records)
    budgets = {
        "Shopping": 12000.0,  # 24999 / 12000 = 2.083x (208.3%) -> Over (top pct_used)
        "Bills": 25000.0,     # 26198 / 25000 = 1.048x (104.8%) -> Over
        "Food": 18000.0,      # 15000 / 18000 = 83.3% -> Warning
    }

    insight = compute_budget_insight(df, budgets, month="2024-08")
    assert insight == "Biggest driver: Shopping at 2.1x budget"


def test_compute_budget_insight_no_over_budget():
    """Verify compute_budget_insight returns None when no categories are over budget."""
    records = [
        {"id": 1, "date": "10-08-2024", "type": "Expense", "amount": 8000.0, "category": "Shopping", "payment_mode": "Card", "description": "Clothes"},
        {"id": 2, "date": "12-08-2024", "type": "Expense", "amount": 15000.0, "category": "Food", "payment_mode": "UPI", "description": "Groceries"},
    ]
    df = load_df(records)
    budgets = {
        "Shopping": 12000.0,  # 66.7% -> OK
        "Food": 18000.0,      # 83.3% -> Warning
    }

    insight = compute_budget_insight(df, budgets, month="2024-08")
    assert insight is None


def test_compute_budget_insight_empty_or_none():
    """Verify compute_budget_insight handles empty or None inputs cleanly."""
    assert compute_budget_insight(None, {"Food": 1000.0}) is None
    assert compute_budget_insight(load_df([]), {"Food": 1000.0}) is None
    assert compute_budget_insight(load_df([]), None) is None


# =============================================================================
# 8. MONTH PARSER & VIEW DASHBOARD FALLBACK TESTS
# =============================================================================

@pytest.mark.parametrize(
    "input_val, expected",
    [
        ("2024-08", "2024-08"),
        ("08-2024", "2024-08"),
        ("2023-12", "2023-12"),
        ("01-2025", "2025-01"),
    ],
)
def test_parse_month_valid_formats(input_val, expected):
    """Verify parse_month normalizes both YYYY-MM and MM-YYYY to the correct Period."""
    period = parse_month(input_val)
    assert str(period) == expected


def test_parse_month_blank_uses_default():
    """Verify parse_month with blank/empty input uses the provided default."""
    assert str(parse_month("", default="2024-08")) == "2024-08"
    assert str(parse_month("   ", default="08-2024")) == "2024-08"
    assert str(parse_month(None, default="2024-08")) == "2024-08"


@pytest.mark.parametrize(
    "invalid_input",
    [
        "8-2024",
        "2024-8",
        "2024-13",
        "13-2024",
        "00-2024",
        "2024-00",
        "invalid",
        "2024/08",
        "08/2024",
    ],
)
def test_parse_month_invalid_formats_raise_value_error(invalid_input):
    """Verify parse_month rejects malformed months with a clear ValueError."""
    with pytest.raises(ValueError, match="Invalid month format"):
        parse_month(invalid_input)


def test_view_dashboard_non_interactive_fallback_windows(monkeypatch, sample_df, tmp_path):
    """Verify view_dashboard falls back to save + os.startfile on non-interactive backend."""
    monkeypatch.setattr(matplotlib, "get_backend", lambda: "agg")

    opened_files = []
    monkeypatch.setattr(os, "startfile", lambda p: opened_files.append(p), raising=False)

    out_file = tmp_path / "win_test.png"
    method_used, saved_path = view_dashboard(sample_df, budgets={}, month="2024-08", save_path=out_file)

    assert method_used == "os.startfile"
    assert saved_path is not None
    assert Path(saved_path).is_file()
    assert len(opened_files) == 1
    assert str(opened_files[0]) == str(saved_path)


def test_view_dashboard_non_interactive_fallback_webbrowser(monkeypatch, sample_df, tmp_path):
    """Verify view_dashboard falls back to webbrowser.open when os.startfile is absent."""
    import webbrowser

    monkeypatch.setattr(matplotlib, "get_backend", lambda: "agg")
    monkeypatch.delattr(os, "startfile", raising=False)

    opened_uris = []
    monkeypatch.setattr(webbrowser, "open", lambda u: opened_uris.append(u))

    out_file = tmp_path / "web_test.png"
    method_used, saved_path = view_dashboard(sample_df, budgets={}, month="2024-08", save_path=out_file)

    assert method_used == "webbrowser.open"
    assert saved_path is not None
    assert Path(saved_path).is_file()
    assert len(opened_uris) == 1
    assert "web_test.png" in opened_uris[0]


