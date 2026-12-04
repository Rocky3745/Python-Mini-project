"""
Data visualization and visual dashboard module for Smart Personal Finance Manager.

This module provides high-resolution Matplotlib visualizations including:
- Top KPI summary cards for a target month (Income, Expense, Net, Savings Rate)
- One-line dynamic insight in a reserved row directly under the KPI strip
- Full-size donut category expense breakdown with external right legend and >=7% percent labels
- Multi-month trend lines for Income, Expense, and Net Cash Flow with polyfit trendline
- Budget vs. Actual horizontal comparison with status-coded colors, extended limits, and external legend
- Monthly Savings Rate bar chart with value labels compared to benchmark savings goal (20%)
"""

from datetime import datetime
import os
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple, Union
import warnings
import webbrowser

import matplotlib
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

try:
    from analytics import (
        budget_vs_actual,
        category_summary,
        monthly_summary,
    )
    from finance_utils import CATEGORIES, format_inr
except ImportError:
    from finance_manager.analytics import (
        budget_vs_actual,
        category_summary,
        monthly_summary,
    )
    from finance_manager.finance_utils import CATEGORIES, format_inr


# =============================================================================
# CONSTANTS & PALETTES
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
SAVINGS_GOAL: float = 20.0

# Consistent color mapping for all standard categories plus 'Other'.
# Bills color is distinct from status red (#E74C3C).
CATEGORY_COLORS: Dict[str, str] = {
    "Income": "#2ECC71",         # Emerald Green
    "Food": "#E67E22",           # Warm Orange
    "Transport": "#3498DB",      # Dodger Blue
    "Shopping": "#9B59B6",       # Amethyst Purple
    "Bills": "#E84393",          # Berry Rose (distinct from status red)
    "Entertainment": "#F1C40F",  # Sunflower Yellow
    "Health": "#1ABC9C",         # Turquoise
    "Education": "#34495E",      # Navy / Slate
    "Uncategorized": "#95A5A6",  # Cool Gray
    "Other": "#BDC3C7",          # Silver / Light Gray
}

# Status colors for Budget vs Actual comparisons
STATUS_COLORS: Dict[str, str] = {
    "OK": "#27AE60",        # Green
    "Warning": "#F39C12",   # Amber
    "Over": "#E74C3C",      # Red
    "No budget": "#95A5A6", # Gray
}


# =============================================================================
# FORMATTING & DATA PREPARATION HELPERS
# =============================================================================

def format_inr_short(x: float, pos: Any = None) -> str:
    """
    Format a numeric amount into Indian short currency representation.

    Examples:
        0 -> "₹0"
        999 -> "₹999"
        85000 -> "₹85K"
        120000 -> "₹1.2L"
        15000000 -> "₹1.5Cr"
        -85000 -> "-₹85K"

    Args:
        x: Numeric amount.
        pos: Optional tick position passed by FuncFormatter.

    Returns:
        Formatted Indian short currency string.
    """
    if abs(x) < 1e-9:
        return "₹0"

    is_neg = x < 0
    abs_x = abs(x)

    if abs_x >= 1e7:
        num = abs_x / 1e7
        suffix = "Cr"
    elif abs_x >= 1e5:
        num = abs_x / 1e5
        suffix = "L"
    elif abs_x >= 1e3:
        num = abs_x / 1e3
        suffix = "K"
    else:
        num = abs_x
        suffix = ""

    formatted = f"{num:.2f}".rstrip("0").rstrip(".")
    prefix = "-₹" if is_neg else "₹"
    return f"{prefix}{formatted}{suffix}"


MONTH_REGEX_YYYY_MM = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
MONTH_REGEX_MM_YYYY = re.compile(r"^(0[1-9]|1[0-2])-(\d{4})$")


def parse_month(
    month_input: Optional[Union[str, pd.Period]] = None,
    default: Optional[Union[str, pd.Period]] = None,
) -> pd.Period:
    """
    Parse and normalize a month input string into a pandas Period ('M').

    Accepts both YYYY-MM and MM-YYYY formats. If input is empty/blank,
    falls back to the default parameter (or current month if default is None).

    Args:
        month_input: Input month string (e.g. '2024-08', '08-2024') or Period.
        default: Fallback month string or Period if month_input is blank.

    Returns:
        pd.Period configured with frequency 'M' (normalized to YYYY-MM).

    Raises:
        ValueError: If the format is invalid or calendar month is out of range (01-12).
    """
    if isinstance(month_input, pd.Period):
        return month_input.asfreq("M")

    val = str(month_input).strip() if month_input is not None else ""

    if not val:
        if default is not None:
            if isinstance(default, pd.Period):
                return default.asfreq("M")
            return parse_month(str(default).strip(), default=None)
        return pd.Period(datetime.now().strftime("%Y-%m"), freq="M")

    m1 = MONTH_REGEX_YYYY_MM.fullmatch(val)
    if m1:
        year, month = m1.group(1), m1.group(2)
        return pd.Period(f"{year}-{month}", freq="M")

    m2 = MONTH_REGEX_MM_YYYY.fullmatch(val)
    if m2:
        month, year = m2.group(1), m2.group(2)
        return pd.Period(f"{year}-{month}", freq="M")

    raise ValueError(
        f"Invalid month format '{val}'. Expected YYYY-MM or MM-YYYY with a valid month (01-12)."
    )


def prepare_pie_data(category_series: pd.Series, threshold_pct: float = 3.0) -> pd.Series:
    """
    Prepare category expense series for pie chart visualization.

    Filters out non-positive spend, groups categories with share < threshold_pct
    into 'Other', and returns a descending sorted series.

    Args:
        category_series: Series mapping category names to total expense amounts.
        threshold_pct: Percentage threshold below which categories are grouped into 'Other'.

    Returns:
        pd.Series ready for pie charting.
    """
    if category_series is None or category_series.empty:
        return pd.Series(dtype=float)

    # Filter out non-positive amounts
    positive = category_series[category_series > 0.0]
    total = positive.sum()
    if total <= 0.0:
        return pd.Series(dtype=float)

    pcts = (positive / total) * 100.0
    major = positive[pcts >= threshold_pct].copy()
    minor = positive[pcts < threshold_pct]

    if not minor.empty and minor.sum() > 0.0:
        other_val = minor.sum()
        if "Other" in major.index:
            major["Other"] += other_val
        else:
            major["Other"] = other_val

    return major.sort_values(ascending=False)


def compute_budget_insight(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]],
    month: Optional[Union[str, pd.Period]] = None,
) -> Optional[str]:
    """
    Compute a one-line budget insight highlighting the category most over budget.

    Finds the category with the highest pct_used among categories where status == "Over".
    Returns a string like 'Biggest driver: Shopping at 2.1x budget', or None if no
    categories are over budget (or if data/budgets are missing).

    Args:
        df: Processed transaction DataFrame.
        budgets: Optional category budget mappings.
        month: Target month (YYYY-MM string or Period). Defaults to latest month in df.

    Returns:
        Formatted insight string, or None if no category is over budget.
    """
    if df is None or df.empty or not budgets:
        return None

    if month is None:
        target_month = df["month"].max() if "month" in df.columns else None
    elif isinstance(month, str):
        target_month = pd.Period(month.strip(), freq="M")
    else:
        target_month = month

    if target_month is None:
        return None

    bva = budget_vs_actual(df, budgets, target_month)
    if bva.empty:
        return None

    over_items = bva[bva["status"] == "Over"]
    if over_items.empty:
        return None

    top_over = over_items.loc[over_items["pct_used"].idxmax()]
    cat_name = str(top_over.name)
    budget_val = float(top_over["budget"])
    actual_val = float(top_over["actual"])
    if budget_val <= 0:
        return None

    multiplier = actual_val / budget_val
    return f"Biggest driver: {cat_name} at {multiplier:.1f}x budget"


# =============================================================================
# DASHBOARD BUILDER & EXPORTER
# =============================================================================

def build_dashboard(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]] = None,
    month: Optional[Union[str, pd.Period]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = False,
) -> plt.Figure:
    """
    Build a comprehensive 2x2 financial dashboard figure with top KPI strip and insight row.

    Args:
        df: Processed transaction DataFrame (from analytics.load_df).
        budgets: Optional category budget mappings.
        month: Target month to evaluate (YYYY-MM string or Period). Defaults to latest month.
        save_path: Optional path to save the generated figure.
        show: Whether to display the plot interactively via plt.show().

    Returns:
        matplotlib.figure.Figure instance.
    """
    # Determine target month
    if month is None:
        if df is not None and not df.empty and "month" in df.columns:
            target_month = df["month"].max()
        else:
            target_month = pd.Period(datetime.now().strftime("%Y-%m"), freq="M")
    else:
        target_month = parse_month(month)

    # Setup figure canvas with light theme
    plt.style.use("default")
    fig = plt.figure(figsize=(16, 10), facecolor="#F8F9FA")
    month_title_str = target_month.strftime("%B %Y")
    fig.suptitle(
        f"Personal Finance Dashboard — {month_title_str}",
        fontsize=18,
        fontweight="bold",
        color="#2C3E50",
        y=0.98,
    )

    # Handle completely empty DataFrame
    if df is None or df.empty:
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No Transaction Data Available\n\nPlease add or import transactions to view analytics.",
            ha="center",
            va="center",
            fontsize=16,
            color="#7F8C8D",
            fontweight="medium",
        )
        if save_path:
            fig.savefig(save_path, dpi=200, bbox_inches="tight")
        if show:
            plt.show()
        return fig

    # Filter data for selected month
    df_m = df[df["month"] == target_month] if "month" in df.columns else pd.DataFrame()
    inc_m = df_m[df_m["type"] == "Income"]["amount"].sum() if not df_m.empty else 0.0
    exp_m = df_m[df_m["type"] == "Expense"]["amount"].sum() if not df_m.empty else 0.0
    net_m = inc_m - exp_m
    rate_m = ((inc_m - exp_m) / inc_m * 100.0) if inc_m > 0.0 else 0.0

    # -------------------------------------------------------------------------
    # 1. KPI STRIP (Dedicated top gridspec)
    # -------------------------------------------------------------------------
    gs_kpi = fig.add_gridspec(
        1, 4,
        left=0.06, right=0.95, top=0.92, bottom=0.82,
        wspace=0.15,
    )
    kpis = [
        ("Total Income", format_inr(inc_m), "#27AE60"),
        ("Total Expense", format_inr(exp_m), "#E74C3C"),
        ("Net Savings", format_inr(net_m), "#27AE60" if net_m >= 0 else "#E74C3C"),
        (
            "Savings Rate",
            f"{rate_m:.1f}%",
            "#27AE60" if rate_m >= SAVINGS_GOAL else ("#F39C12" if rate_m > 0 else "#E74C3C"),
        ),
    ]

    for idx, (title, val, color) in enumerate(kpis):
        ax_kpi = fig.add_subplot(gs_kpi[0, idx])
        ax_kpi.set_facecolor("#FFFFFF")
        for spine in ax_kpi.spines.values():
            spine.set_color("#E2E8F0")
            spine.set_linewidth(1.5)
        ax_kpi.set_xticks([])
        ax_kpi.set_yticks([])

        ax_kpi.text(
            0.5, 0.70, title.upper(),
            ha="center", va="center",
            fontsize=10, fontweight="bold", color="#7F8C8D",
            transform=ax_kpi.transAxes,
        )
        ax_kpi.text(
            0.5, 0.32, val,
            ha="center", va="center",
            fontsize=14, fontweight="bold", color=color,
            transform=ax_kpi.transAxes,
        )

    # -------------------------------------------------------------------------
    # 1b. DYNAMIC INSIGHT UNDER KPI STRIP (Reserved vertical row: y ~ 0.775)
    # -------------------------------------------------------------------------
    insight_text = compute_budget_insight(df, budgets, target_month)
    if insight_text:
        fig.text(
            0.5, 0.775,
            insight_text,
            ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#C0392B",
        )

    # -------------------------------------------------------------------------
    # 2x2 CHARTS GRID (Dedicated gridspec with ample hspace and wspace)
    # -------------------------------------------------------------------------
    gs_charts = fig.add_gridspec(
        2, 2,
        left=0.06, right=0.95, top=0.73, bottom=0.08,
        hspace=0.52, wspace=0.48,
    )

    # -------------------------------------------------------------------------
    # 2. TOP-LEFT: CATEGORY EXPENSE DONUT CHART & RIGHT-ALIGNED LEGEND
    # -------------------------------------------------------------------------
    ax_pie = fig.add_subplot(gs_charts[0, 0])
    ax_pie.set_facecolor("#FFFFFF")
    ax_pie.set_title(
        f"Expense Breakdown ({target_month.strftime('%b %Y')})",
        fontsize=13, fontweight="bold", color="#2C3E50", pad=12,
    )

    if not df_m.empty and (df_m["type"] == "Expense").any():
        cat_exp = df_m[df_m["type"] == "Expense"].groupby("category")["amount"].sum()
        pie_data = prepare_pie_data(cat_exp, threshold_pct=3.0)
    else:
        pie_data = pd.Series(dtype=float)

    if pie_data.empty or pie_data.sum() <= 0:
        ax_pie.text(
            0.5, 0.5, "No Expense Recorded in This Month",
            ha="center", va="center", fontsize=11, color="#95A5A6",
            transform=ax_pie.transAxes,
        )
        ax_pie.axis("off")
    else:
        colors = [CATEGORY_COLORS.get(c, "#95A5A6") for c in pie_data.index]
        total_exp = pie_data.sum()

        # Full-size donut pie: percent text removed on slices under 7%
        wedges, texts, autotexts = ax_pie.pie(
            pie_data.values,
            labels=None,
            autopct=lambda pct: f"{pct:.1f}%" if pct >= 7.0 else "",
            pctdistance=0.72,
            startangle=140,
            colors=colors,
            radius=1.0,
            wedgeprops=dict(width=0.45, edgecolor="white", linewidth=2),
        )
        for autotext in autotexts:
            autotext.set_fontsize(8.5)
            autotext.set_fontweight("bold")
            autotext.set_color("#2C3E50")

        # Legend placed fully to the right of the donut with no overlap
        legend_labels = [
            f"{cat}: {format_inr(amt)} ({amt / total_exp * 100:.1f}%)"
            for cat, amt in pie_data.items()
        ]
        ax_pie.legend(
            wedges,
            legend_labels,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=8.5,
            frameon=True,
        )

    # -------------------------------------------------------------------------
    # 3. TOP-RIGHT: MONTHLY TREND LINE (Income, Expense, Net, Polyfit Trend)
    # -------------------------------------------------------------------------
    ax_line = fig.add_subplot(gs_charts[0, 1])
    ax_line.set_facecolor("#FFFFFF")
    ax_line.set_title("Monthly Cash Flow & Spending Trend", fontsize=13, fontweight="bold", color="#2C3E50", pad=12)

    ms = monthly_summary(df)
    if not ms.empty:
        ms = ms.sort_index()
        x_indices = np.arange(len(ms))
        x_labels = [p.strftime("%b %y") for p in ms.index]

        # Add right/left margin
        ax_line.margins(x=0.06)

        # Lines
        ax_line.plot(x_indices, ms["income"], label="Income", color="#2ECC71", marker="o", linewidth=2.2)
        ax_line.plot(x_indices, ms["expense"], label="Expense", color="#E74C3C", marker="s", linewidth=2.2)
        ax_line.plot(x_indices, ms["net"], label="Net Cash Flow", color="#3498DB", marker="^", linewidth=1.8, linestyle="-.")

        # Dashed polyfit trendline over monthly expenses
        if len(ms) >= 2:
            coeffs = np.polyfit(x_indices, ms["expense"].astype(float), 1)
            poly_trend = np.poly1d(coeffs)
            ax_line.plot(
                x_indices,
                poly_trend(x_indices),
                color="#C0392B",
                linestyle="--",
                linewidth=1.8,
                alpha=0.75,
                label="Expense Trend",
            )

        # Annotate Peak Expense Month with xytext offset up-left
        peak_idx = int(ms["expense"].values.argmax())
        peak_val = float(ms["expense"].values[peak_idx])
        y_max = max(ms["income"].max(), ms["expense"].max()) * 1.15
        ax_line.set_ylim(top=y_max)

        ax_line.annotate(
            f"Peak: {format_inr_short(peak_val)}",
            xy=(peak_idx, peak_val),
            xytext=(-45, 18),
            textcoords="offset points",
            arrowprops=dict(facecolor="#E74C3C", arrowstyle="->", lw=1.5),
            ha="right",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#C0392B",
        )

        ax_line.set_xticks(x_indices)
        ax_line.set_xticklabels(x_labels, fontsize=9)
        ax_line.yaxis.set_major_formatter(FuncFormatter(format_inr_short))
        ax_line.grid(True, linestyle="--", alpha=0.35)

        # Legend moved below the axes
        ax_line.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=4,
            frameon=True,
            fontsize=8.5,
        )
    else:
        ax_line.text(0.5, 0.5, "No Monthly Data Available", ha="center", va="center", transform=ax_line.transAxes)

    # -------------------------------------------------------------------------
    # 4. BOTTOM-LEFT: BUDGET VS ACTUAL (Horizontal Bar)
    # -------------------------------------------------------------------------
    ax_bar = fig.add_subplot(gs_charts[1, 0])
    ax_bar.set_facecolor("#FFFFFF")
    ax_bar.set_title(
        f"Budget vs. Actual Spend ({target_month.strftime('%b %Y')})",
        fontsize=13, fontweight="bold", color="#2C3E50", pad=12,
    )

    if not budgets:
        ax_bar.text(
            0.5, 0.5,
            "No Budgets Configured\n(Set Category Budgets via Menu Option 10)",
            ha="center", va="center", fontsize=11, color="#7F8C8D",
            transform=ax_bar.transAxes,
        )
        ax_bar.axis("off")
    else:
        bva = budget_vs_actual(df, budgets, target_month)
        if bva.empty:
            ax_bar.text(
                0.5, 0.5,
                "No Spend or Budget Records for This Month",
                ha="center", va="center", fontsize=11, color="#7F8C8D",
                transform=ax_bar.transAxes,
            )
            ax_bar.axis("off")
        else:
            categories = bva.index.tolist()
            y_pos = np.arange(len(categories))
            bar_height = 0.35

            # Plot Budget baseline bar
            budget_vals = bva["budget"].fillna(0.0).values
            ax_bar.barh(
                y_pos - bar_height / 2,
                budget_vals,
                bar_height,
                label="Allocated Budget",
                color="#BDC3C7",
                alpha=0.7,
            )

            # Plot Actual spend bar colored by Status
            actual_vals = bva["actual"].fillna(0.0).values
            status_colors = [STATUS_COLORS.get(s, "#95A5A6") for s in bva["status"]]
            ax_bar.barh(
                y_pos + bar_height / 2,
                actual_vals,
                bar_height,
                label="Actual Spend",
                color=status_colors,
            )

            # Extended x-axis limit so "% used" label (e.g. 208%) is fully visible
            max_val = max(budget_vals.max(), actual_vals.max()) if len(budget_vals) > 0 else 1.0
            ax_bar.set_xlim(0, max_val * 1.25)
            x_offset = max_val * 0.02

            for idx, (cat, row) in enumerate(bva.iterrows()):
                act_val = float(row["actual"])
                pct = row["pct_used"]
                stat = row["status"]
                if stat != "No budget" and not pd.isna(pct):
                    pct_str = f"{int(round(pct))}%"
                else:
                    pct_str = "N/A"

                ax_bar.text(
                    act_val + x_offset,
                    y_pos[idx] + bar_height / 2,
                    pct_str,
                    va="center",
                    ha="left",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#2C3E50",
                )

            ax_bar.set_yticks(y_pos)
            ax_bar.set_yticklabels(categories, fontsize=9)
            ax_bar.invert_yaxis()  # Top category first
            ax_bar.xaxis.set_major_formatter(FuncFormatter(format_inr_short))
            ax_bar.grid(True, linestyle="--", alpha=0.35, axis="x")

            # Legend moved out of the plot area: below the axes, ncol=4
            budget_legend_handles = [
                mpatches.Patch(color="#BDC3C7", label="Allocated Budget"),
                mpatches.Patch(color=STATUS_COLORS["OK"], label="OK"),
                mpatches.Patch(color=STATUS_COLORS["Warning"], label="Warning"),
                mpatches.Patch(color=STATUS_COLORS["Over"], label="Over"),
            ]
            ax_bar.legend(
                handles=budget_legend_handles,
                loc="upper center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=4,
                frameon=True,
                fontsize=8.5,
            )

    # -------------------------------------------------------------------------
    # 5. BOTTOM-RIGHT: MONTHLY SAVINGS RATE (%) & GOAL LINE
    # -------------------------------------------------------------------------
    ax_sr = fig.add_subplot(gs_charts[1, 1])
    ax_sr.set_facecolor("#FFFFFF")
    ax_sr.set_title("Monthly Savings Rate vs. 20% Goal", fontsize=13, fontweight="bold", color="#2C3E50", pad=12)

    if not ms.empty:
        rates = ms["savings_rate"].values
        bar_colors = [
            "#27AE60" if r >= SAVINGS_GOAL else ("#F39C12" if r > 0 else "#E74C3C")
            for r in rates
        ]

        ax_sr.bar(x_indices, rates, width=0.55, color=bar_colors, alpha=0.85, label="Savings Rate")

        # Goal line at 20%
        ax_sr.axhline(
            SAVINGS_GOAL,
            color="#2C3E50",
            linestyle="--",
            linewidth=1.8,
        )

        # Value labels above each bar
        for x_pos, rate in zip(x_indices, rates):
            y_text = rate + 1.2 if rate >= 0 else rate - 3.5
            va_val = "bottom" if rate >= 0 else "top"
            ax_sr.text(
                x_pos,
                y_text,
                f"{rate:.1f}%",
                ha="center",
                va=va_val,
                fontsize=8.5,
                fontweight="bold",
                color="#2C3E50",
            )

        max_rate = max(rates.max(), SAVINGS_GOAL)
        ax_sr.set_ylim(top=max(max_rate * 1.15, 25.0))

        ax_sr.set_xticks(x_indices)
        ax_sr.set_xticklabels(x_labels, fontsize=9)
        ax_sr.yaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{val:.0f}%"))
        ax_sr.grid(True, linestyle="--", alpha=0.35, axis="y")

        # Legend below axes with goal line, At or above goal, and Below goal
        goal_line_handle = mlines.Line2D(
            [], [],
            color="#2C3E50",
            linestyle="--",
            linewidth=1.8,
            label=f"Savings Goal ({SAVINGS_GOAL:.0f}%)",
        )
        above_patch = mpatches.Patch(color="#27AE60", label="At or above goal")
        below_patch = mpatches.Patch(color="#F39C12", label="Below goal")

        ax_sr.legend(
            handles=[goal_line_handle, above_patch, below_patch],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=3,
            frameon=True,
            fontsize=8.5,
        )
    else:
        ax_sr.text(0.5, 0.5, "No Data Available", ha="center", va="center", transform=ax_sr.transAxes)

    if save_path:
        sp = Path(save_path)
        target_path = sp.resolve() if sp.is_absolute() else (BASE_DIR / sp).resolve()
        target_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_path, dpi=200, bbox_inches="tight")

    if show:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*non-interactive.*")
            warnings.filterwarnings("ignore", message=".*FigureCanvasAgg.*")
            plt.show()

    return fig


def save_dashboard(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]] = None,
    month: Optional[Union[str, pd.Period]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Render and save the financial dashboard PNG at 200 DPI.

    Automatically closes the Matplotlib figure after writing to disk to prevent leaks.

    Args:
        df: Processed transaction DataFrame.
        budgets: Optional budget dictionary.
        month: Target month to evaluate.
        save_path: Destination path. Defaults to reports/dashboard_<YYYY-MM>.png.

    Returns:
        Resolved Path to the saved PNG image.
    """
    # Resolve target month
    if month is None:
        if df is not None and not df.empty and "month" in df.columns:
            target_month = df["month"].max()
        else:
            target_month = pd.Period(datetime.now().strftime("%Y-%m"), freq="M")
    else:
        target_month = parse_month(month)

    month_str = str(target_month)

    if save_path is None:
        target_file = (BASE_DIR / "reports" / f"dashboard_{month_str}.png").resolve()
    else:
        sp = Path(save_path)
        target_file = sp.resolve() if sp.is_absolute() else (BASE_DIR / sp).resolve()

    target_file.parent.mkdir(parents=True, exist_ok=True)

    fig = build_dashboard(
        df=df,
        budgets=budgets,
        month=target_month,
        save_path=target_file,
        show=False,
    )
    plt.close(fig)

    return target_file.resolve()


def view_dashboard(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]] = None,
    month: Optional[Union[str, pd.Period]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Tuple[str, Optional[Path]]:
    """
    Build and display the dashboard figure.

    Calls plt.show() suppressing FigureCanvasAgg warnings. If a non-interactive backend
    is active (e.g. agg, pdf, svg, ps, cairo, template), automatically saves the PNG
    to reports/ and opens it with os.startfile(path) on Windows (falling back to
    webbrowser.open(path_uri) on other systems). Prints which method was used.
    Never shows the FigureCanvasAgg warning.

    Args:
        df: Processed transaction DataFrame.
        budgets: Optional category budget mappings.
        month: Target month to evaluate.
        save_path: Optional custom path for saved report PNG.

    Returns:
        Tuple of (method_used, saved_path_or_None).
    """
    if month is None:
        target_month = (
            df["month"].max()
            if df is not None and not df.empty and "month" in df.columns
            else pd.Period(datetime.now().strftime("%Y-%m"), freq="M")
        )
    else:
        target_month = parse_month(month)

    fig = build_dashboard(
        df=df,
        budgets=budgets,
        month=target_month,
        show=False,
    )

    # Call plt.show() suppressing FigureCanvasAgg warning
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*non-interactive.*")
        warnings.filterwarnings("ignore", message=".*FigureCanvasAgg.*")
        plt.show()

    backend = str(matplotlib.get_backend()).lower()
    non_interactive = ("agg", "pdf", "svg", "ps", "cairo", "template")

    if any(b in backend for b in non_interactive):
        month_str = str(target_month)
        if save_path is None:
            target_file = (BASE_DIR / "reports" / f"dashboard_{month_str}.png").resolve()
        else:
            sp = Path(save_path)
            target_file = sp.resolve() if sp.is_absolute() else (BASE_DIR / sp).resolve()

        target_file.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target_file, dpi=200, bbox_inches="tight")
        plt.close(fig)

        if hasattr(os, "startfile"):
            os.startfile(target_file)
            method_used = "os.startfile"
        else:
            webbrowser.open(target_file.resolve().as_uri())
            method_used = "webbrowser.open"

        print(
            f"[Notice] Non-interactive backend ('{backend}') detected; "
            f"saved dashboard to {target_file} and opened via {method_used}."
        )
        return method_used, target_file
    else:
        plt.close(fig)
        method_used = "plt.show"
        print(f"[Success] Interactive dashboard displayed via {method_used}.")
        return method_used, None
