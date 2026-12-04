"""
UI and Styling module for Smart Personal Finance Manager.

Provides:
- Comprehensive Glassmorphism visual system with dark navy theme
- Responsive Bento Grid styling and SVG components (sparklines, score gauges)
- Robust KPI delta calculations with percentage point ('pts') support and sign formatting
- Shared category color palette matching dashboard.py
- Altair interactive charts with custom dark/transparent themes
"""

from datetime import datetime
import html
import math
from typing import Any, Dict, List, Optional, Tuple, Union
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# FIXED PALETTES & CONSTANTS (IDENTICAL TO dashboard.py)
# =============================================================================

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

STATUS_COLORS: Dict[str, str] = {
    "OK": "#27AE60",        # Green
    "Warning": "#F39C12",   # Amber
    "Over": "#E74C3C",      # Red
    "No budget": "#95A5A6", # Gray
}

SAVINGS_GOAL: float = 20.0


# =============================================================================
# CSS INJECTION (DATA-TESTID SELECTORS & ZERO GENERATED CLASSES)
# =============================================================================

CUSTOM_CSS = """
<style>
/* Font Inter with Safe System Fallback Stack */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [data-testid="stApp"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;
    background: radial-gradient(circle at 50% 0%, #151F38 0%, #0B1220 70%, #070B14 100%) !important;
    background-attachment: fixed !important;
    color: #E5E7EB !important;
}

/* Tabular Numerals for Financial Accuracy */
.tabular-nums, .kpi-val, .metric-val, table, [data-testid="stMetricValue"] {
    font-variant-numeric: tabular-nums !important;
}

/* Hide Streamlit Header Deploy Button, Main Menu, and Footer */
[data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stMainMenu"] { display: none !important; }
footer { display: none !important; }

/* Keep header non-obstructive and transparent without hiding it wholesale */
[data-testid="stHeader"] {
    background: transparent !important;
    background-color: transparent !important;
}

/* Remove Sidebar completely & hide collapse chevron */
[data-testid="stSidebar"] { display: none !important; }
[data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }

/* Page Constraints - 4.5rem padding-top ensures top navigation is fully visible and not clipped by header */
[data-testid="stMainBlockContainer"] {
    max-width: 1240px !important;
    padding-top: 4.5rem !important;
    padding-bottom: 3.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
}

/* Glassmorphism Card System */
.glass-card {
    background: rgba(17, 26, 46, 0.72);
    border: 1px solid rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border-radius: 20px;
    padding: 1.4rem;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.38);
    transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.22s ease, border-color 0.22s ease;
    animation: fadeInUp 0.4s cubic-bezier(0.16, 1, 0.3, 1);
}

.glass-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 14px 40px -4px rgba(0, 0, 0, 0.55);
    border-color: rgba(99, 102, 241, 0.35);
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(10px); }
    to { opacity: 1; transform: translateY(0); }
}

/* Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.15) 0%, rgba(139, 92, 246, 0.08) 50%, rgba(17, 26, 46, 0.6) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    backdrop-filter: blur(16px);
    border-radius: 20px;
    padding: 1.3rem 1.6rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 8px 24px -4px rgba(0, 0, 0, 0.35);
}
.hero-greeting {
    font-size: 1.25rem;
    font-weight: 700;
    color: #F8FAFC;
    margin-bottom: 0.2rem;
}
.hero-sentence {
    font-size: 0.95rem;
    color: #C7D2FE;
    font-weight: 500;
}

/* KPI Card */
.kpi-bento {
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-height: 140px;
}
.kpi-lbl {
    font-size: 0.75rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 0.4rem;
}
.kpi-val {
    font-size: 1.75rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.15;
    margin-bottom: 0.6rem;
}
.kpi-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: auto;
}
.kpi-delta-pill {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 8px;
}
.delta-pos {
    color: #34D399;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.25);
}
.delta-neg {
    color: #F87171;
    background: rgba(239, 68, 68, 0.14);
    border: 1px solid rgba(239, 68, 68, 0.25);
}
.delta-flat {
    color: #94A3B8;
    background: rgba(148, 163, 184, 0.12);
}

/* Category & Status Chips */
.cat-chip {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 6px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #F8FAFC;
}
.status-pill {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 9999px;
    font-size: 0.72rem;
    font-weight: 700;
}
.status-ok { background: rgba(39, 174, 96, 0.2); color: #2ECC71; border: 1px solid rgba(39, 174, 96, 0.4); }
.status-warn { background: rgba(243, 156, 18, 0.2); color: #F39C12; border: 1px solid rgba(243, 156, 18, 0.4); }
.status-over { background: rgba(231, 76, 60, 0.2); color: #E74C3C; border: 1px solid rgba(231, 76, 60, 0.4); }

/* Buttons */
[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #6366F1 0%, #8B5CF6 100%) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 14px rgba(99, 102, 241, 0.4) !important;
    transition: all 0.2s ease !important;
}
[data-testid="baseButton-primary"]:hover {
    box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6) !important;
    transform: translateY(-1px);
}

/* Top Filter Bar */
.filter-bar-container {
    background: rgba(17, 26, 46, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(12px);
    border-radius: 14px;
    padding: 0.6rem 1rem;
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    gap: 16px;
}

/* Segmented Control / Navigation bar */
[data-testid="stSegmentedControl"] {
    background: rgba(17, 26, 46, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 12px !important;
    padding: 4px !important;
}
</style>
"""


def inject_css() -> None:
    """Inject glassmorphism styling into the Streamlit application."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# =============================================================================
# ROBUST KPI DELTA CALCULATION
# =============================================================================

def compute_kpi_delta(
    current: float,
    previous: Optional[float],
    is_percent: bool = False,
    prev_label: Optional[str] = None,
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """
    Compute delta vs previous period for financial KPIs.

    Guarantees:
    - No double signs (e.g. '+-₹4,000' or '--₹2,000' is impossible)
    - Savings rate deltas are reported in 'pts' (percentage points) computed from displayed rounded values
    - Higher expense is flagged red (unfavorable), lower expense green (favorable)
    - When previous is None (first period), has_delta is False with an empty delta string
    - Handles zero previous values safely without DivisionByZero
    """
    if previous is None:
        return {
            "has_delta": False,
            "delta_val": 0.0,
            "delta_text": "",
            "arrow": "",
            "css_class": "delta-flat",
            "is_favorable": None,
        }

    label_suffix = f" vs {prev_label}" if prev_label else " vs prior"

    if is_percent:
        # Savings rate in percentage points (pts) using displayed 1-decimal rounded values
        cur_rnd = round(float(current), 1)
        prev_rnd = round(float(previous), 1)
        diff_pts = cur_rnd - prev_rnd

        if abs(diff_pts) < 1e-6:
            return {
                "has_delta": True,
                "delta_val": 0.0,
                "delta_text": f"0.0 pts{label_suffix}",
                "arrow": "→",
                "css_class": "delta-flat",
                "is_favorable": True,
            }

        sign = "+" if diff_pts > 0 else "-"
        abs_pts = abs(diff_pts)
        delta_text = f"{sign}{abs_pts:.1f} pts{label_suffix}"
        is_favorable = diff_pts > 0 if higher_is_better else diff_pts < 0
        arrow = "↑" if diff_pts > 0 else "↓"
        css_class = "delta-pos" if is_favorable else "delta-neg"

        return {
            "has_delta": True,
            "delta_val": diff_pts,
            "delta_text": delta_text,
            "arrow": arrow,
            "css_class": css_class,
            "is_favorable": is_favorable,
        }

    # Currency metrics (Income, Expense, Net)
    diff = float(current) - float(previous)
    if abs(diff) < 1e-6:
        return {
            "has_delta": True,
            "delta_val": 0.0,
            "delta_text": f"₹0{label_suffix}",
            "arrow": "→",
            "css_class": "delta-flat",
            "is_favorable": True,
        }

    sign = "+" if diff > 0 else "-"
    abs_diff = abs(diff)
    if abs_diff >= 10000000:
        formatted_amt = f"₹{abs_diff/10000000:.2f}Cr"
    elif abs_diff >= 100000:
        formatted_amt = f"₹{abs_diff/100000:.1f}L"
    elif abs_diff >= 1000:
        formatted_amt = f"₹{abs_diff:,.0f}"
    else:
        formatted_amt = f"₹{abs_diff:.0f}"

    delta_text = f"{sign}{formatted_amt}{label_suffix}"
    is_favorable = diff > 0 if higher_is_better else diff < 0
    arrow = "↑" if diff > 0 else "↓"
    css_class = "delta-pos" if is_favorable else "delta-neg"

    return {
        "has_delta": True,
        "delta_val": diff,
        "delta_text": delta_text,
        "arrow": arrow,
        "css_class": css_class,
        "is_favorable": is_favorable,
    }


# =============================================================================
# SVG MINI SPARKLINE GENERATOR
# =============================================================================

def generate_sparkline_svg(values: List[float], stroke_color: str = "#6366F1", width: int = 80, height: int = 24) -> str:
    """Generate inline lightweight SVG sparkline polyline for the last 8 months."""
    if not values or len(values) < 2:
        return ""
    
    # Take last 8 values
    vals = values[-8:]
    min_v = min(vals)
    max_v = max(vals)
    span = (max_v - min_v) if max_v != min_v else 1.0

    step = width / (len(vals) - 1)
    pts = []
    for i, v in enumerate(vals):
        x = i * step
        # Invert y because SVG 0 is at top
        y = height - 2 - (((v - min_v) / span) * (height - 6))
        pts.append(f"{x:.1f},{y:.1f}")

    poly_pts = " ".join(pts)
    return f"""
    <svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="overflow: visible;">
        <polyline fill="none" stroke="{stroke_color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" points="{poly_pts}" />
    </svg>
    """


# =============================================================================
# COMPONENT HTML GENERATORS
# =============================================================================

def render_kpi_card_html(
    label: str,
    value: str,
    delta_info: Dict[str, Any],
    sparkline_values: Optional[List[float]] = None,
    sparkline_color: str = "#6366F1",
) -> str:
    """Generate Bento-styled glass KPI card with delta pill and sparkline."""
    if delta_info.get("has_delta"):
        css_cls = delta_info.get("css_class", "delta-flat")
        arrow = delta_info.get("arrow", "")
        text = html.escape(delta_info.get("delta_text", ""))
        delta_html = f'<div class="kpi-delta-pill {css_cls}">{arrow} {text}</div>'
    else:
        delta_html = '<div class="kpi-delta-pill delta-flat">— initial period</div>'

    sparkline_svg = generate_sparkline_svg(sparkline_values or [], stroke_color=sparkline_color)

    return f"""
    <div class="glass-card kpi-bento">
        <div>
            <div class="kpi-lbl">{html.escape(label)}</div>
            <div class="kpi-val">{html.escape(value)}</div>
        </div>
        <div class="kpi-footer">
            {delta_html}
            <div>{sparkline_svg}</div>
        </div>
    </div>
    """


def render_hero_banner_html(greeting: str, period_label: str, insight_sentence: str) -> str:
    """Generate Bento hero greeting row with computed period context."""
    return f"""
    <div class="hero-card">
        <div class="hero-greeting">{html.escape(greeting)} · <span style="color: #A5B4FC; font-weight: 600;">{html.escape(period_label)}</span></div>
        <div class="hero-sentence">{html.escape(insight_sentence)}</div>
    </div>
    """


def render_budget_progress_list_html(bva_df: pd.DataFrame, max_items: int = 5) -> str:
    """Generate HTML list of budget progress meters with status pills and % used."""
    if bva_df.empty:
        return "<div style='color: #94A3B8; font-size: 0.9rem;'>No active budget allocations.</div>"

    rows = []
    # Filter for active budgets or actual spending
    active = bva_df[(bva_df["budget"] > 0) | (bva_df["actual"] > 0)].copy()
    if active.empty:
        return "<div style='color: #94A3B8; font-size: 0.9rem;'>No budget allocations for this period.</div>"

    sorted_active = active.sort_values(by="pct_used", ascending=False).head(max_items)
    for cat, r in sorted_active.iterrows():
        b_val = float(r["budget"])
        a_val = float(r["actual"])
        pct = float(r["pct_used"]) if pd.notna(r["pct_used"]) else 0.0
        status = str(r["status"])

        pill_cls = "status-ok" if status == "OK" else ("status-warn" if status == "Warning" else "status-over")
        bar_color = "#27AE60" if status == "OK" else ("#F39C12" if status == "Warning" else "#E74C3C")
        fill_pct = min(100.0, pct)

        rows.append(f"""
        <div style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">
                <span style="font-weight: 600; font-size: 0.88rem; color: #F1F5F9;">{html.escape(str(cat))}</span>
                <div>
                    <span class="status-pill {pill_cls}" style="margin-right: 6px;">{status}</span>
                    <span style="font-size: 0.82rem; font-weight: 700; color: #F8FAFC;">{pct:.0f}% used</span>
                </div>
            </div>
            <div style="height: 7px; background: rgba(255,255,255,0.08); border-radius: 9999px; overflow: hidden;">
                <div style="height: 100%; width: {fill_pct:.1f}%; background: {bar_color}; border-radius: 9999px;"></div>
            </div>
            <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #94A3B8; margin-top: 2px;">
                <span>Spent: ₹{a_val:,.0f}</span>
                <span>Budget: ₹{b_val:,.0f}</span>
            </div>
        </div>
        """)

    return "".join(rows)


def render_recent_transactions_html(records: List[Dict[str, Any]], limit: int = 8) -> str:
    """Generate HTML list of recent transactions with category chips and amount coloring."""
    if not records:
        return "<div style='color: #94A3B8; font-size: 0.9rem;'>No transactions recorded in this period.</div>"

    rows = []
    # Take latest limit transactions
    for r in records[:limit]:
        t_type = r.get("type", "Expense")
        amt = float(r.get("amount", 0.0))
        amt_str = f"+₹{amt:,.0f}" if t_type == "Income" else f"-₹{amt:,.0f}"
        amt_color = "#34D399" if t_type == "Income" else "#F87171"
        cat = r.get("category", "Uncategorized")
        cat_color = CATEGORY_COLORS.get(cat, "#64748B")
        desc = html.escape(str(r.get("description", ""))[:32])
        date_str = html.escape(str(r.get("date", "")))

        rows.append(f"""
        <div style="display: flex; justify-content: space-between; align-items: center; padding: 7px 0; border-bottom: 1px solid rgba(255,255,255,0.05);">
            <div style="display: flex; align-items: center; gap: 8px;">
                <span class="cat-chip" style="background: {cat_color}30; border: 1px solid {cat_color}60; color: #F8FAFC;">{html.escape(cat)}</span>
                <div>
                    <div style="font-size: 0.82rem; font-weight: 600; color: #F1F5F9;">{desc}</div>
                    <div style="font-size: 0.70rem; color: #94A3B8;">{date_str}</div>
                </div>
            </div>
            <span style="font-weight: 700; font-size: 0.88rem; color: {amt_color};">{amt_str}</span>
        </div>
        """)

    return "".join(rows)


# =============================================================================
# ALTAIR INTERACTIVE CHARTS
# =============================================================================

def build_altair_donut_with_center(
    cat_summary_df: pd.DataFrame,
    total_expense: float,
    threshold_pct: float = 3.0,
) -> alt.Chart:
    """
    Build large donut chart with total expense displayed in center and external legend
    displaying both category name, amount, and percent. Slices < 3% merged into 'Other'.
    """
    if cat_summary_df.empty or total_expense <= 0.0:
        return alt.Chart(pd.DataFrame({"msg": ["No expenses this period"]})).mark_text(color="#94A3B8").encode(text="msg")

    df_plot = cat_summary_df.reset_index().copy()
    if "index" in df_plot.columns:
        df_plot = df_plot.rename(columns={"index": "category"})

    above = df_plot[df_plot["share_pct"] >= threshold_pct].copy()
    below = df_plot[df_plot["share_pct"] < threshold_pct]

    if not below.empty:
        other_total = below["total"].sum()
        other_share = (other_total / total_expense) * 100.0
        other_row = pd.DataFrame([{"category": "Other", "total": other_total, "share_pct": other_share}])
        df_plot = pd.concat([above, other_row], ignore_index=True)
    else:
        df_plot = above

    # Label format for legend: 'Food (₹18,000 · 35%)'
    df_plot["legend_label"] = df_plot.apply(
        lambda r: f"{r['category']} (₹{r['total']:,.0f} · {r['share_pct']:.0f}%)", axis=1
    )
    df_plot["amount_formatted"] = df_plot["total"].apply(lambda x: f"₹{x:,.2f}")
    df_plot["share_formatted"] = df_plot["share_pct"].apply(lambda x: f"{x:.1f}%")

    categories = list(df_plot["category"])
    color_range = [CATEGORY_COLORS.get(c, "#95A5A6") for c in categories]

    # Donut Arc
    arc = (
        alt.Chart(df_plot)
        .mark_arc(innerRadius=75, outerRadius=115, stroke="#0B1220", strokeWidth=2)
        .encode(
            theta=alt.Theta("total:Q", stack=True),
            color=alt.Color(
                "category:N",
                scale=alt.Scale(domain=categories, range=color_range),
                legend=alt.Legend(
                    title=None,
                    orient="right",
                    labelColor="#E5E7EB",
                    labelFontSize=11,
                    symbolType="circle",
                ),
            ),
            tooltip=[
                alt.Tooltip("category:N", title="Category"),
                alt.Tooltip("amount_formatted:N", title="Total Spent"),
                alt.Tooltip("share_formatted:N", title="Share"),
            ],
        )
    )

    # Center Text
    center_label = pd.DataFrame([{"label": "TOTAL EXPENSE", "val": f"₹{total_expense:,.0f}"}])
    text1 = (
        alt.Chart(center_label)
        .mark_text(dy=-10, fontSize=10, fontWeight=700, color="#94A3B8")
        .encode(text="label:N")
    )
    text2 = (
        alt.Chart(center_label)
        .mark_text(dy=10, fontSize=16, fontWeight=800, color="#F8FAFC")
        .encode(text="val:N")
    )

    combined = (arc + text1 + text2).properties(height=280)
    return combined.configure_view(stroke=None).configure(background="transparent")


def build_altair_spending_trend(df_monthly: pd.DataFrame, selected_month_str: Optional[str] = None) -> alt.Chart:
    """
    Build multi-series 'Spending trend' chart with Income, Expense, Net,
    dashed expense trend line, peak expense annotation, and highlighted selected month.
    """
    if df_monthly.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No history available"]})).mark_text(color="#94A3B8").encode(text="msg")

    data = df_monthly.reset_index().copy()
    if "index" in data.columns:
        data = data.rename(columns={"index": "month"})
    data["month_str"] = data["month"].astype(str)

    # Trend line over expenses
    n_pts = len(data)
    if n_pts >= 2:
        x_vals = np.arange(n_pts)
        y_exp = data["expense"].to_numpy(dtype=float)
        slope, intercept = np.polyfit(x_vals, y_exp, 1)
        data["expense_trend"] = slope * x_vals + intercept
    else:
        data["expense_trend"] = data["expense"]

    # Peak expense annotation placed non-overlapping
    peak_idx = data["expense"].idxmax()
    data["is_peak"] = False
    data.loc[peak_idx, "is_peak"] = True
    data["peak_label"] = np.where(
        data["is_peak"],
        data["expense"].apply(lambda v: f"Peak: ₹{v:,.0f}"),
        "",
    )

    # Selected month highlight
    data["is_selected"] = data["month_str"] == selected_month_str

    melted = pd.melt(
        data,
        id_vars=["month_str"],
        value_vars=["income", "expense", "net"],
        var_name="metric",
        value_name="amount",
    )
    metric_labels = {"income": "Income", "expense": "Expense", "net": "Net"}
    melted["metric_label"] = melted["metric"].map(metric_labels)
    melted["amount_formatted"] = melted["amount"].apply(lambda x: f"₹{x:,.2f}")

    domain = ["Income", "Expense", "Net"]
    color_range = ["#2ECC71", "#FF6B6B", "#3498DB"]

    lines = (
        alt.Chart(melted)
        .mark_line(point=alt.OverlayMarkDef(size=50, filled=True), strokeWidth=2.2)
        .encode(
            x=alt.X("month_str:N", title=None, axis=alt.Axis(labelColor="#94A3B8", labelAngle=0, grid=False)),
            y=alt.Y("amount:Q", title="Amount (₹)", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="rgba(255,255,255,0.06)")),
            color=alt.Color("metric_label:N", scale=alt.Scale(domain=domain, range=color_range), legend=alt.Legend(title=None, orient="top", direction="horizontal", labelColor="#E5E7EB")),
            tooltip=[
                alt.Tooltip("month_str:N", title="Month"),
                alt.Tooltip("metric_label:N", title="Metric"),
                alt.Tooltip("amount_formatted:N", title="Amount"),
            ],
        )
    )

    trend = (
        alt.Chart(data)
        .mark_line(strokeDash=[5, 4], stroke="#FCA5A5", strokeWidth=1.8, opacity=0.85)
        .encode(
            x=alt.X("month_str:N"),
            y=alt.Y("expense_trend:Q"),
            tooltip=[alt.Tooltip("month_str:N", title="Month"), alt.Tooltip("expense_trend:Q", format=",.0f", title="Expense Trend (₹)")],
        )
    )

    peak_data = data[data["is_peak"]].copy()
    peak_text = (
        alt.Chart(peak_data)
        .mark_text(dy=-12, dx=-10, color="#FCA5A5", fontWeight="bold", fontSize=10)
        .encode(
            x=alt.X("month_str:N"),
            y=alt.Y("expense:Q"),
            text="peak_label:N",
        )
    )

    # Highlight rule for selected month if specified
    if selected_month_str and selected_month_str in data["month_str"].values:
        sel_rule_df = pd.DataFrame([{"month_str": selected_month_str}])
        sel_rule = (
            alt.Chart(sel_rule_df)
            .mark_rule(stroke="#818CF8", strokeWidth=2, strokeDash=[4, 4], opacity=0.8)
            .encode(x="month_str:N")
        )
        combined = (lines + trend + peak_text + sel_rule).properties(height=280)
    else:
        combined = (lines + trend + peak_text).properties(height=280)

    return combined.configure_view(stroke=None).configure(background="transparent")


def build_altair_savings_rate(df_monthly: pd.DataFrame, goal_pct: float = 20.0) -> alt.Chart:
    """Build savings rate bar chart with 20% target rule and percentage values."""
    if df_monthly.empty:
        return alt.Chart(pd.DataFrame({"msg": ["No savings data"]})).mark_text().encode(text="msg")

    data = df_monthly.reset_index().copy()
    if "index" in data.columns:
        data = data.rename(columns={"index": "month"})
    data["month_str"] = data["month"].astype(str)
    data["goal_met"] = data["savings_rate"] >= goal_pct
    data["status_label"] = np.where(data["goal_met"], "At or above goal", "Below goal")
    data["val_label"] = data["savings_rate"].apply(lambda r: f"{r:.1f}%")
    data["income_formatted"] = data["income"].apply(lambda x: f"₹{x:,.2f}")
    data["expense_formatted"] = data["expense"].apply(lambda x: f"₹{x:,.2f}")

    domain = ["At or above goal", "Below goal"]
    color_range = ["#2ECC71", "#F59E0B"]

    bars = (
        alt.Chart(data)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, size=24)
        .encode(
            x=alt.X("month_str:N", title=None, axis=alt.Axis(labelColor="#94A3B8", labelAngle=0, grid=False)),
            y=alt.Y("savings_rate:Q", title="Savings Rate (%)", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8", gridColor="rgba(255,255,255,0.06)")),
            color=alt.Color("status_label:N", scale=alt.Scale(domain=domain, range=color_range), legend=alt.Legend(title=None, orient="bottom", direction="horizontal", labelColor="#E5E7EB")),
            tooltip=[
                alt.Tooltip("month_str:N", title="Month"),
                alt.Tooltip("val_label:N", title="Savings Rate"),
                alt.Tooltip("income_formatted:N", title="Income"),
                alt.Tooltip("expense_formatted:N", title="Expense"),
            ],
        )
    )

    text = (
        alt.Chart(data)
        .mark_text(dy=-8, color="#E5E7EB", fontSize=10, fontWeight=600)
        .encode(x=alt.X("month_str:N"), y=alt.Y("savings_rate:Q"), text="val_label:N")
    )

    rule_data = pd.DataFrame([{"goal": goal_pct}])
    rule = alt.Chart(rule_data).mark_rule(strokeDash=[5, 4], stroke="#818CF8", strokeWidth=1.5, opacity=0.9).encode(y="goal:Q")

    combined = (bars + text + rule).properties(height=260)
    return combined.configure_view(stroke=None).configure(background="transparent")


def render_health_score_gauge_html(hs: Dict[str, Any]) -> str:
    """Render SVG circular gauge for health score and 4 breakdown progress bars."""
    score = int(hs.get("score", 0))
    band = hs.get("band", "Needs Attention")

    if score >= 80:
        band_color = "#10B981"
    elif score >= 65:
        band_color = "#3B82F6"
    elif score >= 50:
        band_color = "#F59E0B"
    else:
        band_color = "#EF4444"

    radius = 58
    circumference = 2 * math.pi * radius
    dash_offset = circumference * (1 - (score / 100.0))

    pillars = hs.get("breakdown", {})
    p1 = pillars.get("savings_rate", {"score": 0, "max": 35})
    p2 = pillars.get("budget_discipline", {"score": 0, "max": 30})
    p3 = pillars.get("expense_trend", {"score": 0, "max": 20})
    p4 = pillars.get("consistency", {"score": 0, "max": 15})

    def make_pillar_bar(label: str, cur: float, mx: float, color: str) -> str:
        pct = min(100.0, (cur / mx) * 100.0) if mx > 0 else 0.0
        return f"""
        <div style="margin-bottom: 12px;">
            <div style="display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px;">
                <span style="color: #94A3B8; font-weight: 500;">{html.escape(label)}</span>
                <span style="color: #F8FAFC; font-weight: 600;">{cur:.1f} / {mx:.0f} pts</span>
            </div>
            <div style="height: 8px; background: rgba(255,255,255,0.08); border-radius: 9999px; overflow: hidden;">
                <div style="height: 100%; width: {pct:.1f}%; background: {color}; border-radius: 9999px;"></div>
            </div>
        </div>
        """

    b1 = make_pillar_bar("Savings Rate", p1.get("score", 0), p1.get("max", 35), "#2ECC71")
    b2 = make_pillar_bar("Budget Discipline", p2.get("score", 0), p2.get("max", 30), "#3498DB")
    b3 = make_pillar_bar("Expense Trajectory", p3.get("score", 0), p3.get("max", 20), "#9B59B6")
    b4 = make_pillar_bar("Spending Consistency", p4.get("score", 0), p4.get("max", 15), "#F1C40F")

    return f"""
    <div class="glass-card" style="display: flex; flex-wrap: wrap; gap: 32px; align-items: center;">
        <div style="display: flex; flex-direction: column; align-items: center; min-width: 170px;">
            <svg width="150" height="150" viewBox="0 0 150 150">
                <circle cx="75" cy="75" r="{radius}" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="12" />
                <circle cx="75" cy="75" r="{radius}" fill="none" stroke="{band_color}" stroke-width="12"
                        stroke-dasharray="{circumference:.2f}" stroke-dashoffset="{dash_offset:.2f}"
                        stroke-linecap="round" transform="rotate(-90 75 75)" style="transition: stroke-dashoffset 0.8s ease;" />
                <text x="75" y="70" text-anchor="middle" font-size="34" font-weight="800" fill="#F8FAFC" font-family="Inter, sans-serif">{score}</text>
                <text x="75" y="92" text-anchor="middle" font-size="12" font-weight="600" fill="#94A3B8" font-family="Inter, sans-serif">OUT OF 100</text>
            </svg>
            <div style="margin-top: 10px; font-size: 0.95rem; font-weight: 700; color: {band_color};
                        background: rgba(255,255,255,0.05); padding: 4px 14px; border-radius: 9999px; border: 1px solid {band_color}40;">
                {html.escape(band)}
            </div>
        </div>
        <div style="flex: 1; min-width: 260px;">
            <div style="font-size: 1.0rem; font-weight: 700; color: #F1F5F9; margin-bottom: 16px;">
                4-Pillar Financial Health Breakdown
            </div>
            {b1}
            {b2}
            {b3}
            {b4}
        </div>
    </div>
    """
