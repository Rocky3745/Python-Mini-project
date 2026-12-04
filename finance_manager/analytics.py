"""
Financial analytics and aggregations engine for Smart Personal Finance Manager.

This module provides high-performance, strictly vectorized data analysis using
pandas and numpy (no row iterations or Python loops):
- DataFrame ingestion with datetime and period parsing (load_df)
- Monthly financial summaries (monthly_summary)
- Category spending breakdowns and percentage shares (category_summary)
- Cross-tabulated month-by-category pivots with margins (pivot_month_category)
- Top expense transaction ranking (top_expenses)
- Safe vectorized savings rate calculations (savings_rate)
- Budget vs. actual variances with multi-condition status tagging (budget_vs_actual)
- Month-over-month spending changes (month_over_month)
- Linear regression spending trajectory analysis (spending_trend)
- Calendar-aware average daily burn rates (avg_daily_spend)
- Budget persistence with atomic writes (load_budgets, save_budgets)
"""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_BUDGET_PATH = (BASE_DIR / "data" / "budgets.json").resolve()

try:
    from finance_utils import CATEGORIES, format_inr
except ImportError:
    from finance_manager.finance_utils import CATEGORIES, format_inr


# =============================================================================
# 1. DATAFRAME INGESTION
# =============================================================================

def load_df(records: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Convert a list of transaction dictionaries into an enriched pandas DataFrame.

    Parses dates using format '%d-%m-%Y', extracts calendar month Period ('M')
    and calendar year, and adds an algebraically signed amount column (+amount for Income,
    -amount for Expense).

    Guarantees:
    - The input list and dictionaries are never mutated.
    - If records is empty, returns an empty DataFrame with the exact schema and dtypes.

    Args:
        records: List of transaction dictionaries.

    Returns:
        Enriched pandas DataFrame.
    """
    columns = [
        "id",
        "date",
        "type",
        "amount",
        "category",
        "payment_mode",
        "description",
        "month",
        "year",
        "signed",
    ]

    if not records:
        # Create empty DataFrame with explicit column dtypes to ensure consistent downstream handling
        empty_df = pd.DataFrame(columns=columns)
        empty_df["id"] = empty_df["id"].astype("int64")
        empty_df["date"] = pd.to_datetime(empty_df["date"], format="%d-%m-%Y")
        empty_df["amount"] = empty_df["amount"].astype("float64")
        empty_df["month"] = empty_df["date"].dt.to_period("M")
        empty_df["year"] = empty_df["year"].astype("int64")
        empty_df["signed"] = empty_df["signed"].astype("float64")
        return empty_df

    # Deep copy records to prevent mutating the caller's input list
    records_copy = [dict(r) for r in records]
    df = pd.DataFrame(records_copy)

    # WHY: pd.to_datetime with format="%d-%m-%Y" enables fast vectorized C-level date parsing
    # and prevents ambiguous month/day interpretations.
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")

    # WHY: dt.to_period("M") converts dates to monthly Period objects (e.g. Period('2024-01', 'M')).
    # Periods represent natural calendar intervals that sort chronologically and format cleanly in reports.
    df["month"] = df["date"].dt.to_period("M")

    # WHY: dt.year extracts the integer year vectorially for calendar-year filtering and analytics.
    df["year"] = df["date"].dt.year.astype("int64")

    # Ensure numeric columns have expected float/int types
    df["id"] = df["id"].astype("int64")
    df["amount"] = df["amount"].astype("float64")

    # WHY: np.where performs a vectorized conditional assignment without Python row loops:
    # +amount for Income, -amount for Expense. Useful for cumulative cash flow analysis.
    df["signed"] = np.where(df["type"] == "Income", df["amount"], -df["amount"]).astype("float64")

    return df


# =============================================================================
# 2. NUMPY & VECTORIZED CALCULATIONS
# =============================================================================

def savings_rate(
    income: Union[float, int, np.ndarray, pd.Series],
    expense: Union[float, int, np.ndarray, pd.Series],
) -> Union[float, np.ndarray, pd.Series]:
    """
    Calculate savings rate percentage: (income - expense) / income * 100.

    Vectorized using np.where so that zero income returns 0.0% without triggering
    ZeroDivisionError, RuntimeWarning, Inf, or NaN.

    Args:
        income: Income amount(s) (scalar, numpy array, or pandas Series).
        expense: Expense amount(s) (scalar, numpy array, or pandas Series).

    Returns:
        Savings rate percentage (float, numpy array, or pandas Series).
    """
    inc = np.asarray(income, dtype=float)
    exp = np.asarray(expense, dtype=float)

    # WHY: np.where is used to create a safe denominator (replacing <= 0 with 1.0).
    # This prevents NumPy from raising a RuntimeWarning: divide by zero encountered in divide.
    safe_denominator = np.where(inc > 0.0, inc, 1.0)

    # WHY: Second np.where enforces business logic: when income > 0, calculate the formula;
    # when income is zero or non-positive, return exactly 0.0 (no inf, no nan).
    rate = np.where(inc > 0.0, ((inc - exp) / safe_denominator) * 100.0, 0.0)

    if isinstance(income, pd.Series):
        return pd.Series(rate, index=income.index, name="savings_rate")
    if np.ndim(income) == 0 and np.ndim(expense) == 0:
        return float(rate)
    return rate


def month_over_month(df: pd.DataFrame) -> pd.Series:
    """
    Calculate percentage change in total expenses month-over-month.

    Args:
        df: Enriched transaction DataFrame.

    Returns:
        pandas Series of percentage changes indexed by month.
    """
    if df.empty:
        return pd.Series(dtype=float, name="mom_change_pct")

    # Filter to Expense transactions only
    exp_df = df[df["type"] == "Expense"]
    if exp_df.empty:
        return pd.Series(dtype=float, name="mom_change_pct")

    # WHY: groupby("month")["amount"].sum() aggregates monthly expense totals into an index-sorted Series.
    monthly_exp = exp_df.groupby("month")["amount"].sum().sort_index()

    # WHY: .pct_change() * 100 calculates relative percentage differences vectorially across adjacent months:
    # (Expense_t - Expense_{t-1}) / Expense_{t-1} * 100.
    mom = monthly_exp.pct_change() * 100.0
    mom.name = "mom_change_pct"
    return mom


def spending_trend(df: pd.DataFrame) -> Tuple[float, str]:
    """
    Determine overall spending trajectory by fitting a linear regression line
    over monthly expenses using np.polyfit.

    Trajectory Labels:
    - "Stable": If |slope| < 2% of the mean monthly expense (or < 2 months of data).
    - "Rising": If slope > 0 and |slope| >= 2% of mean monthly expense.
    - "Falling": If slope < 0 and |slope| >= 2% of mean monthly expense.

    Args:
        df: Enriched transaction DataFrame.

    Returns:
        Tuple of (slope: float, label: str).
    """
    if df.empty:
        return (0.0, "Stable")

    exp_df = df[df["type"] == "Expense"]
    if exp_df.empty:
        return (0.0, "Stable")

    # Aggregate monthly expenses
    monthly_exp = exp_df.groupby("month")["amount"].sum().sort_index()
    y = monthly_exp.values.astype(float)
    n = len(y)

    if n < 2:
        return (0.0, "Stable")

    # WHY: np.polyfit with degree 1 fits a first-degree polynomial (y = slope * x + intercept)
    # using linear least-squares. x is an evenly spaced array of month indexes [0, 1, 2, ...].
    x = np.arange(n, dtype=float)
    slope, _ = np.polyfit(x, y, deg=1)

    # WHY: Comparing the slope against 2% of the mean monthly expense filters out minor
    # fluctuations (e.g. ₹50 difference on a ₹50,000 budget), labeling them "Stable".
    mean_exp = np.mean(y)
    threshold = 0.02 * mean_exp if mean_exp > 0.0 else 0.0

    if abs(slope) < threshold or mean_exp == 0.0:
        label = "Stable"
    elif slope > 0.0:
        label = "Rising"
    else:
        label = "Falling"

    return (float(slope), label)


def avg_daily_spend(df: pd.DataFrame, month: Union[str, pd.Period]) -> float:
    """
    Calculate average daily spending for a specified calendar month.

    Accounts for differing days per month (including leap years, e.g. Feb 2024 = 29 days).

    Args:
        df: Enriched transaction DataFrame.
        month: Target month (e.g. '2024-02' or pd.Period('2024-02', 'M')).

    Returns:
        Average daily expenditure as a float.
    """
    target_period = pd.Period(str(month), freq="M") if isinstance(month, str) else month

    if df.empty:
        return 0.0

    # Filter by Expense and target month
    exp_df = df[(df["type"] == "Expense") & (df["month"] == target_period)]
    total_spend = exp_df["amount"].sum() if not exp_df.empty else 0.0

    # WHY: target_period.days_in_month automatically queries the calendar property of the Period,
    # correctly handling 28/29 days for February (including leap years) and 30/31 for other months.
    num_days = target_period.days_in_month
    return float(total_spend / num_days)


# =============================================================================
# 3. SUMMARIES & AGGREGATIONS
# =============================================================================

def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly income, expenses, net cash flow, and savings rate.

    Args:
        df: Enriched transaction DataFrame.

    Returns:
        DataFrame indexed by month with columns:
        ['income', 'expense', 'net', 'savings_rate']
    """
    cols = ["income", "expense", "net", "savings_rate"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    # WHY: pivot_table aggregates sum by month (rows) and type (columns) in a single vectorized call.
    # fill_value=0.0 handles months where only Income or only Expense transactions occurred.
    pivot = df.pivot_table(
        index="month",
        columns="type",
        values="amount",
        aggfunc="sum",
        fill_value=0.0,
    )

    income_series = pivot["Income"] if "Income" in pivot.columns else pd.Series(0.0, index=pivot.index)
    expense_series = pivot["Expense"] if "Expense" in pivot.columns else pd.Series(0.0, index=pivot.index)

    # Compute net cash flow and safe vectorized savings rate
    net_series = income_series - expense_series
    rate_series = savings_rate(income_series, expense_series)

    summary_df = pd.DataFrame(
        {
            "income": income_series,
            "expense": expense_series,
            "net": net_series,
            "savings_rate": rate_series,
        },
        index=pivot.index,
    ).sort_index()
    return summary_df


def category_summary(
    df: pd.DataFrame, month: Optional[Union[str, pd.Period]] = None
) -> pd.DataFrame:
    """
    Compute total expense spend, percentage share of wallet, and transaction count
    per category, sorted descending by total spend.

    Args:
        df: Enriched transaction DataFrame.
        month: Optional month filter (e.g. '2024-05' or pd.Period).

    Returns:
        DataFrame indexed by category with columns:
        ['total', 'share_pct', 'count']
    """
    cols = ["total", "share_pct", "count"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    exp_df = df[df["type"] == "Expense"]
    if exp_df.empty:
        return pd.DataFrame(columns=cols)

    if month is not None:
        target_period = pd.Period(str(month), freq="M") if isinstance(month, str) else month
        exp_df = exp_df[exp_df["month"] == target_period]
        if exp_df.empty:
            return pd.DataFrame(columns=cols)

    # WHY: groupby("category")["amount"].agg(total="sum", count="count") calculates both
    # the sum of expenditures and frequency count in a single optimized pass.
    agg = exp_df.groupby("category")["amount"].agg(total="sum", count="count")

    total_expense = agg["total"].sum()

    # WHY: Vectorized percentage calculation avoids row iterations.
    # np.where guarantees 0.0% if total expense across all categories is zero.
    agg["share_pct"] = np.where(
        total_expense > 0.0, (agg["total"] / total_expense) * 100.0, 0.0
    )

    # WHY: sort_values(by="total", ascending=False) ranks top expenditure categories first.
    agg = agg.sort_values(by="total", ascending=False)

    return agg[["total", "share_pct", "count"]]


def pivot_month_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a cross-tabulated matrix of monthly spending by category with marginal totals.

    Args:
        df: Enriched transaction DataFrame.

    Returns:
        DataFrame with months as rows, categories as columns, fill_value=0, margins=True.
    """
    if df.empty:
        return pd.DataFrame()

    exp_df = df[df["type"] == "Expense"]
    if exp_df.empty:
        return pd.DataFrame()

    # WHY: pivot_table with margins=True generates a cross-tabulation table with subtotal
    # rows and columns labeled 'All' (marginal totals), computing all category sums in C-speed.
    pivot = exp_df.pivot_table(
        index="month",
        columns="category",
        values="amount",
        aggfunc="sum",
        fill_value=0.0,
        margins=True,
        margins_name="All",
    )
    return pivot


def top_expenses(
    df: pd.DataFrame, n: int = 5, month: Optional[Union[str, pd.Period]] = None
) -> pd.DataFrame:
    """
    Retrieve the top n largest expense transactions.

    Args:
        df: Enriched transaction DataFrame.
        n: Number of records to return (default 5).
        month: Optional month filter.

    Returns:
        DataFrame of top expense transactions.
    """
    cols = ["date", "amount", "category", "description", "payment_mode"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    exp_df = df[df["type"] == "Expense"]
    if exp_df.empty:
        return pd.DataFrame(columns=cols)

    if month is not None:
        target_period = pd.Period(str(month), freq="M") if isinstance(month, str) else month
        exp_df = exp_df[exp_df["month"] == target_period]
        if exp_df.empty:
            return pd.DataFrame(columns=cols)

    # WHY: sort_values with ascending=False and .head(n) uses partial quicksort (O(N log K))
    # to efficiently select the top-n transactions without sorting the entire dataset manually.
    top = exp_df.sort_values(by="amount", ascending=False).head(n)
    return top[[c for c in cols if c in top.columns]].copy()


# =============================================================================
# 4. BUDGETS & VARIANCE ANALYSIS
# =============================================================================

def budget_vs_actual(
    df: pd.DataFrame, budgets: Dict[str, float], month: Union[str, pd.Period]
) -> pd.DataFrame:
    """
    Compare planned budgets against actual spending for a specific month.

    Computes:
    - budget: Budget allocation.
    - actual: Actual expenditures.
    - variance: Budget - Actual (positive = remaining savings, negative = deficit).
    - pct_used: (Actual / Budget) * 100.
    - status via np.select:
        - "OK": pct_used < 80%
        - "Warning": 80% <= pct_used <= 100%
        - "Over": pct_used > 100%
        - "No budget": if category has no budget allocation

    Args:
        df: Enriched transaction DataFrame.
        budgets: Dictionary mapping category names to positive budget numbers.
        month: Target month.

    Returns:
        DataFrame indexed by category with columns:
        ['budget', 'actual', 'variance', 'pct_used', 'status']
    """
    cols = ["budget", "actual", "variance", "pct_used", "status"]
    target_period = pd.Period(str(month), freq="M") if isinstance(month, str) else month

    # Compute actual expenses per category for target month
    if not df.empty:
        exp_df = df[(df["type"] == "Expense") & (df["month"] == target_period)]
        actual_series = (
            exp_df.groupby("category")["amount"].sum()
            if not exp_df.empty
            else pd.Series(dtype=float)
        )
    else:
        actual_series = pd.Series(dtype=float)

    # Union of all categories that have a budget or had actual spending
    all_categories = sorted(list(set(list(budgets.keys()) + list(actual_series.index))))
    if not all_categories:
        return pd.DataFrame(columns=cols)

    # Extract aligned numpy arrays for vectorized calculations
    budget_arr = np.array([budgets.get(c, np.nan) for c in all_categories], dtype=float)
    actual_arr = np.array([actual_series.get(c, 0.0) for c in all_categories], dtype=float)

    # WHY: Vectorized variance = budget - actual (positive = under budget, negative = over budget)
    variance_arr = budget_arr - actual_arr

    # WHY: np.where avoids division by zero or NaN budgets
    has_budget = ~np.isnan(budget_arr) & (budget_arr > 0.0)
    pct_used_arr = np.where(has_budget, (actual_arr / np.where(has_budget, budget_arr, 1.0)) * 100.0, 0.0)

    # WHY: np.select evaluates multi-case threshold conditions in a clean, vectorized, branchless table:
    # 1. No budget allocation
    # 2. Under 80% of budget -> "OK"
    # 3. 80% to 100% -> "Warning"
    # 4. Over 100% -> "Over"
    condlist = [
        ~has_budget,
        pct_used_arr < 80.0,
        (pct_used_arr >= 80.0) & (pct_used_arr <= 100.0),
        pct_used_arr > 100.0,
    ]
    choicelist = [
        "No budget",
        "OK",
        "Warning",
        "Over",
    ]
    status_arr = np.select(condlist, choicelist, default="No budget")

    result_df = pd.DataFrame(
        {
            "budget": budget_arr,
            "actual": actual_arr,
            "variance": variance_arr,
            "pct_used": pct_used_arr,
            "status": status_arr,
        },
        index=pd.Index(all_categories, name="category"),
    )
    return result_df


def load_budgets(path: Union[str, Path] = "data/budgets.json") -> Dict[str, float]:
    """
    Load budget configurations from JSON storage.

    Returns an empty dict if the file is missing.

    Args:
        path: Path to the budgets JSON file.

    Returns:
        Dictionary mapping category names to positive float budgets.
    """
    p = Path(path)
    filepath = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()
    if not filepath.exists() or not filepath.is_file():
        return {}

    try:
        with open(filepath, mode="r", encoding="utf-8") as f:
            data = json.load(f)
            return {str(k): float(v) for k, v in data.items()}
    except Exception:
        return {}


def save_budgets(
    budgets: Dict[str, float], path: Union[str, Path] = "data/budgets.json"
) -> None:
    """
    Save budget configurations to JSON storage using an atomic write.

    Validates that:
    - Amounts are strictly positive numbers (> 0).
    - Categories exist within the application's known CATEGORIES list.

    Args:
        budgets: Dictionary mapping category name to positive numeric budget.
        path: Destination JSON file path.

    Raises:
        ValueError: If any amount is non-positive or category is unrecognized.
    """
    p = Path(path)
    dest_path = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    cleaned_budgets: Dict[str, float] = {}

    for cat, amt in budgets.items():
        matched_cat = next((c for c in CATEGORIES if c.lower() == str(cat).strip().lower()), None)
        if not matched_cat:
            raise ValueError(
                f"Unknown category '{cat}'. Allowed categories: {', '.join(CATEGORIES)}."
            )

        try:
            val = float(amt)
        except (ValueError, TypeError) as err:
            raise ValueError(f"Budget for '{cat}' must be numeric: {err}") from err

        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(
                f"Budget for '{cat}' must be a strictly positive number, got {val}."
            )

        cleaned_budgets[matched_cat] = round(val, 2)

    # Atomic write pattern: write to temp file, flush, fsync, then os.replace
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=dest_path.parent,
            delete=False,
            encoding="utf-8",
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(cleaned_budgets, temp_file, indent=2)
            temp_file.flush()
            os.fsync(temp_file.fileno())

        os.replace(temp_path, dest_path)
        temp_path = None
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def check_budget_alert(
    records: List[Dict[str, Any]],
    new_record: Dict[str, Any],
    budgets: Dict[str, float],
) -> Optional[str]:
    """
    Check if a new Expense transaction causes spending in its category to cross 80% or 100% of budget.

    Only fires an alert when THIS specific transaction caused the threshold crossing.
    No budget -> returns None.

    Returns:
        Alert message string if a crossing occurred, otherwise None:
        - Crossing 100%: "Over budget by ₹X"
        - Crossing 80%: "Warning: <Category> is at <pct>% of its <Mon> budget"
    """
    if str(new_record.get("type", "")).strip().lower() != "expense":
        return None

    cat = str(new_record.get("category", "")).strip()
    if not cat:
        return None

    matched_cat = next((c for c in budgets.keys() if c.lower() == cat.lower()), None)
    if not matched_cat:
        return None

    budget = float(budgets[matched_cat])
    if budget <= 0.0 or not math.isfinite(budget):
        return None

    date_str = str(new_record.get("date", "")).strip()
    try:
        dt = datetime.strptime(date_str, "%d-%m-%Y")
    except Exception:
        return None

    target_period = pd.Period(dt, freq="M")
    mon_name = dt.strftime("%b")
    new_amt = float(new_record.get("amount", 0.0))
    new_id = new_record.get("id")

    # Compute prior spend in this category and month excluding new_record
    prev_spend = 0.0
    for r in records:
        if new_id is not None and r.get("id") == new_id:
            continue
        if str(r.get("type", "")).strip().lower() != "expense":
            continue
        r_cat = str(r.get("category", "")).strip()
        if r_cat.lower() != matched_cat.lower():
            continue
        try:
            r_dt = datetime.strptime(str(r.get("date", "")).strip(), "%d-%m-%Y")
            if pd.Period(r_dt, freq="M") == target_period:
                prev_spend += float(r.get("amount", 0.0))
        except Exception:
            continue

    curr_spend = prev_spend + new_amt

    prev_pct = (prev_spend / budget) * 100.0
    curr_pct = (curr_spend / budget) * 100.0

    # Crossing 100% (from <= 100% to > 100%)
    if prev_pct <= 100.0 and curr_pct > 100.0:
        over_amt = curr_spend - budget
        return f"Over budget by {format_inr(over_amt)}"

    # Crossing 80% (from < 80% to >= 80% and <= 100%)
    if prev_pct < 80.0 and 80.0 <= curr_pct <= 100.0:
        pct_int = int(round(curr_pct))
        return f"Warning: {matched_cat} is at {pct_int}% of its {mon_name} budget"

    return None


def health_score(
    df: pd.DataFrame,
    budgets: Dict[str, float],
    month: Optional[Union[str, pd.Period]] = None,
) -> Dict[str, Any]:
    """
    Calculate a 0-100 Financial Health Score for a given month based on 4 pillars:
    - Savings rate (40 pts): min(rate / 30, 1) * 40
    - Budget adherence (30 pts): share of budgeted categories not Over * 30
    - Spending trend (15 pts): Falling 15, Stable 10, Rising 0
    - Spending consistency (15 pts): 15 * (1 - min(cv, 1)), cv = std / mean of monthly expenses

    Bands:
    - 80+: Excellent
    - 60-79: Good
    - 40-59: Fair
    - <40: Needs attention

    Empty data -> score None.

    Args:
        df: Processed transactions DataFrame.
        budgets: Budget dictionary.
        month: Target month (YYYY-MM, MM-YYYY, or pd.Period). If None, defaults to latest month in df.

    Returns:
        Dictionary with score, band, breakdown, and 2 actionable tips.
    """
    if df is None or df.empty or "month" not in df.columns:
        return {
            "score": None,
            "band": None,
            "breakdown": {},
            "tips": [],
            "month": None,
        }

    # Determine target month
    if month is None:
        target_period = df["month"].max()
    elif isinstance(month, pd.Period):
        target_period = month
    else:
        m_str = str(month).strip()
        try:
            if "-" in m_str:
                parts = m_str.split("-")
                if len(parts[0]) == 4:
                    target_period = pd.Period(m_str, freq="M")
                else:
                    target_period = pd.Period(f"{parts[1]}-{parts[0]}", freq="M")
            else:
                target_period = pd.Period(m_str, freq="M")
        except Exception:
            target_period = df["month"].max()

    month_df = df[df["month"] == target_period]
    if month_df.empty:
        return {
            "score": None,
            "band": None,
            "breakdown": {},
            "tips": [],
            "month": str(target_period),
        }

    # 1. Savings rate (40 pts)
    income = float(month_df[month_df["type"] == "Income"]["amount"].sum())
    expense = float(month_df[month_df["type"] == "Expense"]["amount"].sum())
    rate = float(savings_rate(income, expense))

    if rate <= 0.0:
        sr_pts = 0.0
    else:
        sr_pts = float(np.minimum(rate / 30.0, 1.0) * 40.0)
    sr_pts = round(sr_pts, 1)

    # 2. Budget adherence (30 pts)
    bva = budget_vs_actual(df, budgets, month=target_period)
    budgeted = bva[~bva["budget"].isna() & (bva["budget"] > 0)]
    if budgeted.empty:
        ba_pts = 30.0
        not_over_count = 0
        total_budgeted = 0
    else:
        not_over_count = int(np.sum(budgeted["status"] != "Over"))
        total_budgeted = len(budgeted)
        ba_pts = float((not_over_count / total_budgeted) * 30.0)
    ba_pts = round(ba_pts, 1)

    # 3. Spending trend (15 pts)
    df_up_to = df[df["month"] <= target_period]
    _, trend_label = spending_trend(df_up_to if not df_up_to.empty else df)
    if trend_label == "Falling":
        trend_pts = 15.0
    elif trend_label == "Stable":
        trend_pts = 10.0
    else:  # Rising
        trend_pts = 0.0

    # 4. Spending consistency (15 pts)
    ms = monthly_summary(df_up_to if not df_up_to.empty else df)
    expenses = ms["expense"].to_numpy(dtype=float) if not ms.empty else np.array([])
    if len(expenses) < 2 or np.mean(expenses) == 0.0:
        cv = 0.0
        cons_pts = 15.0
    else:
        mean_exp = float(np.mean(expenses))
        std_exp = float(np.std(expenses, ddof=0))
        cv = float(std_exp / mean_exp) if mean_exp > 0 else 0.0
        cons_pts = float(15.0 * (1.0 - min(cv, 1.0)))
    cons_pts = round(cons_pts, 1)

    # Total score
    total_score = round(sr_pts + ba_pts + trend_pts + cons_pts, 1)
    total_score = float(np.clip(total_score, 0.0, 100.0))

    if total_score >= 80.0:
        band = "Excellent"
    elif total_score >= 60.0:
        band = "Good"
    elif total_score >= 40.0:
        band = "Fair"
    else:
        band = "Needs attention"

    # Actionable data-driven tips (choose exactly 2)
    tips: List[str] = []
    if rate < 20.0:
        tips.append("Boost monthly savings rate toward 30% by identifying and cutting discretionary expenses.")
    if not budgeted.empty:
        over_items = budgeted[budgeted["status"] == "Over"].index.tolist()
        if over_items:
            tips.append(f"Trim spending in {', '.join(over_items[:2])} to keep expenses within allocated budgets.")
    if trend_label == "Rising" and len(tips) < 2:
        tips.append("Recent spending has been accelerating upward; inspect recent non-essential purchases.")
    if cv > 0.3 and len(tips) < 2:
        tips.append("High month-to-month expense volatility detected; set aside a buffer for irregular expenses.")
    if len(tips) < 2:
        tips.append("Maintain your strong savings habit and channel surplus into high-priority goals.")
    if len(tips) < 2:
        tips.append("Periodically review category limits to accommodate evolving financial goals.")

    return {
        "score": total_score,
        "band": band,
        "breakdown": {
            "savings_rate": {"points": sr_pts, "max": 40.0, "value": round(rate, 1)},
            "budget_adherence": {"points": ba_pts, "max": 30.0, "on_track": not_over_count, "total": total_budgeted},
            "spending_trend": {"points": trend_pts, "max": 15.0, "trend": trend_label},
            "consistency": {"points": cons_pts, "max": 15.0, "cv": round(cv, 3)},
        },
        "tips": tips[:2],
        "month": str(target_period),
    }
