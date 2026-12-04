"""
Executive PDF Financial Report Generator for Smart Personal Finance Manager.

Generates a publication-grade, 2-page PDF financial statement:
- Page 1: High-resolution visual dashboard with KPI strip, category donut,
          income/expense trend lines, budget vs actual bars, and savings rate.
- Page 2: Financial Health Score scorecard with component breakdown,
          actionable data-driven recommendations, top 5 expenses,
          budget vs actual audit table, and savings goals progress tracking.

Uses matplotlib.backends.backend_pdf.PdfPages without requiring external PDF libraries.
"""

from datetime import datetime
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

try:
    from analytics import (
        budget_vs_actual,
        health_score,
        load_budgets,
        monthly_summary,
        top_expenses,
    )
    from dashboard import build_dashboard, parse_month
    from finance_utils import format_inr
    from goals import goal_progress, list_goals
except ImportError:
    from finance_manager.analytics import (
        budget_vs_actual,
        health_score,
        load_budgets,
        monthly_summary,
        top_expenses,
    )
    from finance_manager.dashboard import build_dashboard, parse_month
    from finance_manager.finance_utils import format_inr
    from finance_manager.goals import goal_progress, list_goals

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_REPORTS_DIR = (BASE_DIR / "reports").resolve()


def _render_page2_summary(
    df: pd.DataFrame,
    budgets: Dict[str, float],
    goals: List[Dict[str, Any]],
    target_period: pd.Period,
) -> plt.Figure:
    """
    Render Page 2 of the financial report containing Health Score, Top Expenses,
    Budget table, and Savings Goals progress.
    """
    fig = plt.figure(figsize=(16, 11), facecolor="#F8F9FA")
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.06,
        right=0.94,
        top=0.91,
        bottom=0.06,
        wspace=0.22,
        hspace=0.28,
    )

    # Header title
    month_str = str(target_period)
    fig.text(
        0.06,
        0.965,
        f"Executive Financial Audit & Performance Report — {month_str}",
        fontsize=17,
        fontweight="bold",
        color="#2C3E50",
    )
    fig.text(
        0.06,
        0.940,
        f"Generated on {datetime.now().strftime('%d-%b-%Y %H:%M')} | Smart Personal Finance Manager",
        fontsize=10,
        color="#7F8C8D",
    )

    # -------------------------------------------------------------------------
    # 1. TOP-LEFT: FINANCIAL HEALTH SCORECARD & RECOMMENDATIONS
    # -------------------------------------------------------------------------
    ax_health = fig.add_subplot(gs[0, 0])
    ax_health.axis("off")

    hs = health_score(df, budgets, month=target_period)
    score_val = hs.get("score")
    band_val = hs.get("band", "N/A")
    bk = hs.get("breakdown", {})
    tips = hs.get("tips", [])

    band_colors = {
        "Excellent": "#27AE60",
        "Good": "#2980B9",
        "Fair": "#E67E22",
        "Needs attention": "#C0392B",
    }
    badge_color = band_colors.get(band_val, "#7F8C8D")

    # Health score card box
    rect_score = plt.Rectangle(
        (0.0, 0.0), 1.0, 1.0,
        facecolor="#FFFFFF",
        edgecolor="#BDC3C7",
        linewidth=1.2,
        transform=ax_health.transAxes,
        zorder=1,
    )
    ax_health.add_patch(rect_score)

    ax_health.text(
        0.05, 0.92,
        "Financial Health Score",
        fontsize=13,
        fontweight="bold",
        color="#2C3E50",
        transform=ax_health.transAxes,
    )

    # Score pill and band
    score_display = f"{score_val:.1f} / 100" if score_val is not None else "N/A"
    ax_health.text(
        0.05, 0.81,
        score_display,
        fontsize=20,
        fontweight="bold",
        color=badge_color,
        transform=ax_health.transAxes,
    )
    ax_health.text(
        0.50, 0.82,
        f"Rating: {band_val}",
        fontsize=12,
        fontweight="bold",
        color=badge_color,
        transform=ax_health.transAxes,
    )

    # Pillar Breakdown
    sr_info = bk.get("savings_rate", {})
    ba_info = bk.get("budget_adherence", {})
    st_info = bk.get("spending_trend", {})
    sc_info = bk.get("consistency", {})

    sr_str = f"Savings Rate: {sr_info.get('points', 0):.1f}/40 pts ({sr_info.get('value', 0)}%)"
    ba_str = f"Budget Adherence: {ba_info.get('points', 0):.1f}/30 pts ({ba_info.get('on_track', 0)}/{ba_info.get('total', 0)} OK)"
    st_str = f"Spending Trajectory: {st_info.get('points', 0):.1f}/15 pts ({st_info.get('trend', 'Stable')})"
    sc_str = f"Spending Consistency: {sc_info.get('points', 0):.1f}/15 pts (CV: {sc_info.get('cv', 0):.2f})"

    ax_health.text(0.05, 0.68, "• " + sr_str, fontsize=9.5, color="#34495E", transform=ax_health.transAxes)
    ax_health.text(0.05, 0.58, "• " + ba_str, fontsize=9.5, color="#34495E", transform=ax_health.transAxes)
    ax_health.text(0.05, 0.48, "• " + st_str, fontsize=9.5, color="#34495E", transform=ax_health.transAxes)
    ax_health.text(0.05, 0.38, "• " + sc_str, fontsize=9.5, color="#34495E", transform=ax_health.transAxes)

    # Divider line
    ax_health.plot([0.05, 0.95], [0.32, 0.32], color="#ECF0F1", linewidth=1.5, transform=ax_health.transAxes)

    ax_health.text(
        0.05, 0.24,
        "Actionable Recommendations:",
        fontsize=10.5,
        fontweight="bold",
        color="#2C3E50",
        transform=ax_health.transAxes,
    )
    tip1 = tips[0] if len(tips) > 0 else "Continue tracking expenses and saving toward key milestones."
    tip2 = tips[1] if len(tips) > 1 else "Review recurring subscriptions and bills periodically."
    ax_health.text(0.05, 0.14, "1. " + tip1, fontsize=8.5, color="#555555", wrap=True, transform=ax_health.transAxes)
    ax_health.text(0.05, 0.05, "2. " + tip2, fontsize=8.5, color="#555555", wrap=True, transform=ax_health.transAxes)

    # -------------------------------------------------------------------------
    # 2. TOP-RIGHT: TOP 5 EXPENSES IN MONTH
    # -------------------------------------------------------------------------
    ax_top = fig.add_subplot(gs[0, 1])
    ax_top.axis("off")

    rect_top = plt.Rectangle(
        (0.0, 0.0), 1.0, 1.0,
        facecolor="#FFFFFF",
        edgecolor="#BDC3C7",
        linewidth=1.2,
        transform=ax_top.transAxes,
        zorder=1,
    )
    ax_top.add_patch(rect_top)

    ax_top.text(
        0.05, 0.92,
        f"Top 5 Expenses ({month_str})",
        fontsize=13,
        fontweight="bold",
        color="#2C3E50",
        transform=ax_top.transAxes,
    )

    top5_df = top_expenses(df, n=5, month=target_period)
    if top5_df.empty:
        ax_top.text(0.05, 0.50, "No expense records found for this period.", fontsize=10, color="#7F8C8D", transform=ax_top.transAxes)
    else:
        # Render clean table
        col_labels = ["Date", "Description", "Category", "Amount"]
        table_data = []
        for _, row in top5_df.iterrows():
            d_txt = str(row.get("date", ""))[:10]
            desc_txt = str(row.get("description", ""))
            if len(desc_txt) > 22:
                desc_txt = desc_txt[:20] + ".."
            cat_txt = str(row.get("category", ""))
            amt_txt = format_inr(float(row.get("amount", 0.0)))
            table_data.append([d_txt, desc_txt, cat_txt, amt_txt])

        table = ax_top.table(
            cellText=table_data,
            colLabels=col_labels,
            loc="center",
            bbox=[0.04, 0.08, 0.92, 0.76],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8.5)
        for (r_idx, c_idx), cell in table.get_celld().items():
            cell.set_edgecolor("#ECF0F1")
            if r_idx == 0:
                cell.set_facecolor("#2C3E50")
                cell.set_text_props(color="#FFFFFF", weight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r_idx % 2 == 1 else "#F8F9FA")
                if c_idx == 3:
                    cell.set_text_props(weight="bold", color="#C0392B")

    # -------------------------------------------------------------------------
    # 3. BOTTOM-LEFT: BUDGET AUDIT TABLE
    # -------------------------------------------------------------------------
    ax_bva = fig.add_subplot(gs[1, 0])
    ax_bva.axis("off")

    rect_bva = plt.Rectangle(
        (0.0, 0.0), 1.0, 1.0,
        facecolor="#FFFFFF",
        edgecolor="#BDC3C7",
        linewidth=1.2,
        transform=ax_bva.transAxes,
        zorder=1,
    )
    ax_bva.add_patch(rect_bva)

    ax_bva.text(
        0.05, 0.92,
        f"Budget vs. Actual Audit ({month_str})",
        fontsize=13,
        fontweight="bold",
        color="#2C3E50",
        transform=ax_bva.transAxes,
    )

    bva_df = budget_vs_actual(df, budgets, month=target_period)
    if bva_df.empty:
        ax_bva.text(0.05, 0.50, "No budgets or expense transactions recorded.", fontsize=10, color="#7F8C8D", transform=ax_bva.transAxes)
    else:
        col_labels = ["Category", "Budget", "Actual", "% Used", "Status"]
        table_data = []
        for cat_name, row in bva_df.head(7).iterrows():
            b_val = row.get("budget", np.nan)
            b_txt = format_inr(b_val) if not np.isnan(b_val) else "—"
            a_txt = format_inr(float(row.get("actual", 0.0)))
            pct_val = float(row.get("pct_used", 0.0))
            pct_txt = f"{pct_val:.0f}%" if not np.isnan(b_val) else "—"
            st_txt = str(row.get("status", "No budget"))
            table_data.append([str(cat_name), b_txt, a_txt, pct_txt, st_txt])

        table_bva = ax_bva.table(
            cellText=table_data,
            colLabels=col_labels,
            loc="center",
            bbox=[0.04, 0.06, 0.92, 0.78],
        )
        table_bva.auto_set_font_size(False)
        table_bva.set_fontsize(8.5)
        status_text_colors = {"OK": "#27AE60", "Warning": "#D35400", "Over": "#C0392B", "No budget": "#7F8C8D"}

        for (r_idx, c_idx), cell in table_bva.get_celld().items():
            cell.set_edgecolor("#ECF0F1")
            if r_idx == 0:
                cell.set_facecolor("#2C3E50")
                cell.set_text_props(color="#FFFFFF", weight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r_idx % 2 == 1 else "#F8F9FA")
                if c_idx == 4:
                    raw_status = table_data[r_idx - 1][4]
                    cell.set_text_props(weight="bold", color=status_text_colors.get(raw_status, "#2C3E50"))

    # -------------------------------------------------------------------------
    # 4. BOTTOM-RIGHT: SAVINGS GOALS PROGRESS
    # -------------------------------------------------------------------------
    ax_goals = fig.add_subplot(gs[1, 1])
    ax_goals.axis("off")

    rect_goals = plt.Rectangle(
        (0.0, 0.0), 1.0, 1.0,
        facecolor="#FFFFFF",
        edgecolor="#BDC3C7",
        linewidth=1.2,
        transform=ax_goals.transAxes,
        zorder=1,
    )
    ax_goals.add_patch(rect_goals)

    ax_goals.text(
        0.05, 0.92,
        "Savings Goals & Target Milestones",
        fontsize=13,
        fontweight="bold",
        color="#2C3E50",
        transform=ax_goals.transAxes,
    )

    if not goals:
        ax_goals.text(
            0.05, 0.50,
            "No savings goals configured yet.\nSet up targets in Menu 14 to track progress.",
            fontsize=10,
            color="#7F8C8D",
            transform=ax_goals.transAxes,
        )
    else:
        col_labels = ["Goal", "Target", "Saved", "% Done", "Req/Mo", "Status"]
        table_data = []
        for g in goals[:6]:
            prog = goal_progress(df, g)
            g_name = str(g.get("name", ""))
            if len(g_name) > 16:
                g_name = g_name[:14] + ".."
            tgt_txt = format_inr(float(prog.get("target_amount", 0.0)))
            saved_txt = format_inr(float(prog.get("amount_saved", 0.0)))
            pct_txt = f"{prog.get('percent_done', 0.0):.0f}%"
            req_txt = format_inr(float(prog.get("required_monthly_saving", 0.0)))
            st_txt = str(prog.get("status", "On track"))
            table_data.append([g_name, tgt_txt, saved_txt, pct_txt, req_txt, st_txt])

        table_goals = ax_goals.table(
            cellText=table_data,
            colLabels=col_labels,
            loc="center",
            bbox=[0.04, 0.06, 0.92, 0.78],
        )
        table_goals.auto_set_font_size(False)
        table_goals.set_fontsize(8.0)
        for (r_idx, c_idx), cell in table_goals.get_celld().items():
            cell.set_edgecolor("#ECF0F1")
            if r_idx == 0:
                cell.set_facecolor("#2C3E50")
                cell.set_text_props(color="#FFFFFF", weight="bold")
            else:
                cell.set_facecolor("#FFFFFF" if r_idx % 2 == 1 else "#F8F9FA")
                if c_idx == 5:
                    raw_st = table_data[r_idx - 1][5]
                    color_val = "#27AE60" if raw_st == "On track" else "#C0392B"
                    cell.set_text_props(weight="bold", color=color_val)

    return fig


def build_pdf_report(
    df: pd.DataFrame,
    budgets: Optional[Dict[str, float]] = None,
    goals: Optional[List[Dict[str, Any]]] = None,
    month: Optional[Union[str, pd.Period]] = None,
    save_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Generate a 2-page PDF financial report using Matplotlib PdfPages:
    - Page 1: Financial Dashboard (visual charts & KPIs).
    - Page 2: Executive Summary (Health Scorecard, Top 5 Expenses, Budget Audit, Goals).

    Args:
        df: Processed transaction DataFrame.
        budgets: Category budgets dictionary.
        goals: List of savings goals.
        month: Target month to report (YYYY-MM, MM-YYYY, or pd.Period).
        save_path: Output file path. Defaults to reports/report_<YYYY-MM>.pdf.

    Returns:
        Resolved Path to the generated PDF report.
    """
    # Resolve target month
    if month is None:
        if df is not None and not df.empty and "month" in df.columns:
            target_period = df["month"].max()
        else:
            target_period = pd.Period(datetime.now().strftime("%Y-%m"), freq="M")
    else:
        target_period = parse_month(month)

    # Load defaults if not provided
    if budgets is None:
        budgets = load_budgets()
    if goals is None:
        goals = list_goals()

    # Determine destination path
    if save_path is None:
        dest_path = (DEFAULT_REPORTS_DIR / f"report_{target_period}.pdf").resolve()
    else:
        p = Path(save_path)
        dest_path = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(dest_path) as pdf:
        # Page 1: Dashboard Figure
        fig1 = build_dashboard(
            df,
            budgets=budgets,
            month=target_period,
            save_path=None,
            show=False,
        )
        pdf.savefig(fig1, dpi=180)
        plt.close(fig1)

        # Page 2: Summary Figure
        fig2 = _render_page2_summary(
            df=df,
            budgets=budgets,
            goals=goals,
            target_period=target_period,
        )
        pdf.savefig(fig2, dpi=180)
        plt.close(fig2)

    return dest_path
