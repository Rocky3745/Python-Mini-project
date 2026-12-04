"""
Smart Personal Finance Manager - Full Premium Web Application.

Features:
- Sidebar-free glassmorphic design with top navigation and global filter bar
- Modal transaction creator (st.dialog) with inline validation and auto-categorization
- Bento Grid Overview with SVG sparklines, donut center stats, and spending trend analytics
- Interactive ledger with column_config formatting and chronological date sorting
- Budget utilization meters, savings milestone tracking, and 4-pillar health scorecard
"""

from datetime import datetime
import io
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# ENVIRONMENT & PATH CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR

for p in (str(ROOT_DIR), str(BASE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

ENV_DATA = os.environ.get("FINANCE_DATA_PATH")
ENV_BUDGET = os.environ.get("FINANCE_BUDGET_PATH")
ENV_GOALS = os.environ.get("FINANCE_GOALS_PATH")

DATA_DIR = BASE_DIR / "data"
DEFAULT_DATA_PATH = Path(ENV_DATA).resolve() if ENV_DATA else (DATA_DIR / "transactions.csv").resolve()
DEFAULT_BUDGET_PATH = Path(ENV_BUDGET).resolve() if ENV_BUDGET else (DATA_DIR / "budgets.json").resolve()
DEFAULT_GOALS_PATH = Path(ENV_GOALS).resolve() if ENV_GOALS else (DATA_DIR / "goals.json").resolve()

SAMPLE_DATA_PATH = (DATA_DIR / "sample_transactions.csv").resolve()
if not SAMPLE_DATA_PATH.exists():
    root_sample = (BASE_DIR / "data" / "sample_transactions.csv").resolve()
    if root_sample.exists():
        SAMPLE_DATA_PATH = root_sample

# =============================================================================
# MODULE IMPORTS
# =============================================================================

try:
    from analytics import (
        budget_vs_actual,
        category_summary,
        check_budget_alert,
        health_score,
        load_budgets,
        load_df,
        monthly_summary,
        pivot_month_category,
        save_budgets,
        spending_trend,
        top_expenses,
    )
    from dashboard import (
        build_dashboard,
        compute_budget_insight,
        parse_month,
    )
    from finance_utils import (
        CATEGORIES,
        build_record,
        categorize_transaction,
        find_by_id,
        format_inr,
        load_custom_keywords,
        save_custom_keywords,
        sort_records_by_date,
    )
    from storage import (
        StorageError,
        add_transaction,
        delete_transaction,
        edit_transaction,
        export_csv,
        import_csv,
        load_transactions,
        save_transactions,
    )
    from validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )
except ImportError:
    from finance_manager.analytics import (
        budget_vs_actual,
        category_summary,
        check_budget_alert,
        health_score,
        load_budgets,
        load_df,
        monthly_summary,
        pivot_month_category,
        save_budgets,
        spending_trend,
        top_expenses,
    )
    from finance_manager.dashboard import (
        build_dashboard,
        compute_budget_insight,
        parse_month,
    )
    from finance_manager.finance_utils import (
        CATEGORIES,
        build_record,
        categorize_transaction,
        find_by_id,
        format_inr,
        load_custom_keywords,
        save_custom_keywords,
        sort_records_by_date,
    )
    from finance_manager.storage import (
        StorageError,
        add_transaction,
        delete_transaction,
        edit_transaction,
        export_csv,
        import_csv,
        load_transactions,
        save_transactions,
    )
    from finance_manager.validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )

try:
    from ui import (
        CATEGORY_COLORS,
        SAVINGS_GOAL,
        STATUS_COLORS,
        build_altair_donut_with_center,
        build_altair_savings_rate,
        build_altair_spending_trend,
        compute_kpi_delta,
        generate_sparkline_svg,
        inject_css,
        render_budget_progress_list_html,
        render_health_score_gauge_html,
        render_hero_banner_html,
        render_kpi_card_html,
        render_recent_transactions_html,
    )
except ImportError:
    from finance_manager.ui import (
        CATEGORY_COLORS,
        SAVINGS_GOAL,
        STATUS_COLORS,
        build_altair_donut_with_center,
        build_altair_savings_rate,
        build_altair_spending_trend,
        compute_kpi_delta,
        generate_sparkline_svg,
        inject_css,
        render_budget_progress_list_html,
        render_health_score_gauge_html,
        render_hero_banner_html,
        render_kpi_card_html,
        render_recent_transactions_html,
    )

# Optional Phase 5 modules
try:
    from goals import add_goal, delete_goal, goal_progress, list_goals
    HAS_GOALS = True
except ImportError:
    try:
        from finance_manager.goals import add_goal, delete_goal, goal_progress, list_goals
        HAS_GOALS = True
    except ImportError:
        HAS_GOALS = False
        add_goal = delete_goal = goal_progress = list_goals = None

HAS_HEALTH = "health_score" in globals() and health_score is not None


# =============================================================================
# CACHED DATA LOADERS
# =============================================================================

@st.cache_data
def get_transactions_data(path_str: str) -> List[Dict[str, Any]]:
    """Cached loader for raw transactions."""
    try:
        return load_transactions(path_str)
    except Exception:
        return []


@st.cache_data
def get_dataframe(path_str: str) -> pd.DataFrame:
    """Cached loader for enriched analytics DataFrame."""
    records = get_transactions_data(path_str)
    return load_df(records)


@st.cache_data
def get_budgets_data(path_str: str) -> Dict[str, float]:
    """Cached loader for budgets."""
    try:
        return load_budgets(path_str)
    except Exception:
        return {}


@st.cache_data
def get_goals_data(path_str: str) -> List[Dict[str, Any]]:
    """Cached loader for savings goals."""
    if not HAS_GOALS or list_goals is None:
        return []
    try:
        return list_goals(path_str)
    except Exception:
        return []


def clear_all_caches() -> None:
    """Clear Streamlit data caches after mutations."""
    st.cache_data.clear()


# =============================================================================
# GLOBAL FILTERING LOGIC
# =============================================================================

MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

def apply_global_period_filter(
    df: pd.DataFrame,
    year_choice: str,
    month_choice: str,
) -> Tuple[pd.DataFrame, Optional[pd.Period], str]:
    """
    Filter DataFrame according to shared Year and Month filter state.

    Returns:
        Tuple of (filtered_df, active_target_period_or_None, period_display_label).
    """
    if df.empty or "year" not in df.columns or "month" not in df.columns:
        return df, None, "All Time"

    filtered = df.copy()

    # Filter Year
    if year_choice != "All":
        try:
            y_int = int(year_choice)
            filtered = filtered[filtered["year"] == y_int]
        except ValueError:
            pass

    # Filter Month
    active_period: Optional[pd.Period] = None
    if month_choice != "Full year":
        try:
            m_idx = MONTH_NAMES.index(month_choice) + 1
            if year_choice != "All":
                active_period = pd.Period(f"{year_choice}-{m_idx:02d}", freq="M")
            else:
                # If year is All, choose the most recent year with that month
                matching_periods = [p for p in filtered["month"].unique() if p.month == m_idx]
                active_period = max(matching_periods) if matching_periods else None

            if active_period is not None:
                filtered = filtered[filtered["month"] == active_period]
                period_label = active_period.strftime("%B %Y")
            else:
                period_label = f"{month_choice} {year_choice}"
        except (ValueError, KeyError):
            period_label = f"{year_choice} (Full year)"
    else:
        period_label = f"{year_choice} (Full year)" if year_choice != "All" else "All Time"
        if not filtered.empty and "month" in filtered.columns:
            active_period = filtered["month"].max()

    return filtered, active_period, period_label


# =============================================================================
# ADD TRANSACTION MODAL DIALOG
# =============================================================================

@st.dialog("➕ Add New Transaction")
def show_add_transaction_dialog() -> None:
    """Modal dialog for recording transactions with inline validation."""
    desc_val = st.text_input("Description *", placeholder="e.g. Swiggy lunch, Client retainer", key="dlg_desc")
    col1, col2 = st.columns(2)
    with col1:
        amt_val = st.text_input("Amount * (₹)", placeholder="e.g. 1500, ₹1,500.00", key="dlg_amt")
    with col2:
        date_val = st.date_input("Date *", value=datetime.now().date(), key="dlg_date")

    # Auto-detect category dynamically
    custom_map = load_custom_keywords(BASE_DIR / "data" / "learned_keywords.json")
    detected_cat = categorize_transaction(desc_val, custom_map) if desc_val.strip() else "Uncategorized"

    col3, col4, col5 = st.columns(3)
    with col3:
        cat_list = CATEGORIES
        default_idx = cat_list.index(detected_cat) if detected_cat in cat_list else 0
        cat_val = st.selectbox("Category", cat_list, index=default_idx, key="dlg_cat")
    with col4:
        default_type = "Income" if cat_val == "Income" else "Expense"
        type_val = st.selectbox("Type", ["Expense", "Income"], index=0 if default_type == "Expense" else 1, key="dlg_type")
    with col5:
        mode_val = st.selectbox("Payment Mode", ["UPI", "Cash", "Card", "NetBanking"], index=0, key="dlg_mode")

    if st.button("Save Transaction", type="primary", use_container_width=True, key="dlg_submit"):
        d_str = date_val.strftime("%d-%m-%Y")
        try:
            new_record = build_record(
                date=d_str,
                amount=amt_val,
                description=desc_val,
                payment_mode=mode_val,
                category=cat_val,
                type_=type_val,
            )
            rec = add_transaction(DEFAULT_DATA_PATH, new_record)
            clear_all_caches()

            if type_val == "Expense":
                updated_recs = get_transactions_data(str(DEFAULT_DATA_PATH))
                b_limits = get_budgets_data(str(DEFAULT_BUDGET_PATH))
                alert_msg = check_budget_alert(updated_recs, rec, b_limits)
                if alert_msg:
                    st.warning(f"⚠️ {alert_msg}")

            st.success(f"Transaction #{rec['id']} recorded successfully!")
            st.rerun()
        except Exception as err:
            st.error(f"Validation Error: {err}")


# =============================================================================
# EMPTY STATE CARD COMPONENT
# =============================================================================

def render_empty_state() -> None:
    """Friendly glassmorphic empty state card."""
    st.markdown(
        """
        <div class="glass-card" style="text-align: center; padding: 3rem 2rem; margin: 1.5rem 0;">
            <div style="font-size: 3rem; margin-bottom: 0.8rem;">📊</div>
            <div style="font-size: 1.35rem; font-weight: 700; color: #F8FAFC; margin-bottom: 0.4rem;">
                No Transactions Found
            </div>
            <div style="font-size: 0.92rem; color: #94A3B8; max-width: 480px; margin: 0 auto 1.5rem auto;">
                No financial activity recorded for the selected period filter. Adjust your filter,
                add a transaction above, or load pre-curated sample data.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("No data yet, add a transaction or import the sample file.")
    if SAMPLE_DATA_PATH and SAMPLE_DATA_PATH.exists():
        if st.button("📂 Load Sample Data", key="btn_empty_load_sample", type="primary"):
            try:
                sample_records = load_transactions(SAMPLE_DATA_PATH)
                save_transactions(DEFAULT_DATA_PATH, sample_records)
                clear_all_caches()
                st.success("Sample data loaded successfully!")
                st.rerun()
            except Exception as err:
                st.error(f"Failed to load sample data: {err}")


# =============================================================================
# PAGE 1: BENTO GRID OVERVIEW
# =============================================================================

def page_overview(df: pd.DataFrame, budgets: Dict[str, float], target_period: Optional[pd.Period], period_label: str) -> None:
    """Render Bento Grid Executive Financial Overview."""
    if df.empty or "month" not in df.columns:
        render_empty_state()
        return

    # Extract monthly summaries across entire dataset for sparklines and trends
    df_monthly_full = monthly_summary(df)
    chron_months = sorted(list(df["month"].unique()))

    if target_period is None:
        target_period = df["month"].max()

    target_month_str = str(target_period)

    # 1. Period Metrics
    m_df = df[df["month"] == target_period]
    inc = float(m_df[m_df["type"] == "Income"]["amount"].sum()) if not m_df.empty else 0.0
    exp = float(m_df[m_df["type"] == "Expense"]["amount"].sum()) if not m_df.empty else 0.0
    net = inc - exp
    sr = ((inc - exp) / inc * 100.0) if inc > 0 else 0.0

    # 2. Previous Month Metrics for Deltas
    curr_idx = chron_months.index(target_period) if target_period in chron_months else -1
    if curr_idx > 0:
        prev_period = chron_months[curr_idx - 1]
        prev_label = prev_period.strftime("%b")
        prev_df = df[df["month"] == prev_period]
        prev_inc: Optional[float] = float(prev_df[prev_df["type"] == "Income"]["amount"].sum()) if not prev_df.empty else 0.0
        prev_exp: Optional[float] = float(prev_df[prev_df["type"] == "Expense"]["amount"].sum()) if not prev_df.empty else 0.0
        prev_net: Optional[float] = prev_inc - prev_exp
        prev_sr: Optional[float] = ((prev_inc - prev_exp) / prev_inc * 100.0) if prev_inc > 0 else 0.0
    else:
        prev_inc = prev_exp = prev_net = prev_sr = None
        prev_label = None

    d_inc = compute_kpi_delta(inc, prev_inc, is_percent=False, prev_label=prev_label, higher_is_better=True)
    d_exp = compute_kpi_delta(exp, prev_exp, is_percent=False, prev_label=prev_label, higher_is_better=False)
    d_net = compute_kpi_delta(net, prev_net, is_percent=False, prev_label=prev_label, higher_is_better=True)
    d_sr = compute_kpi_delta(sr, prev_sr, is_percent=True, prev_label=prev_label, higher_is_better=True)

    # 3. Dynamic Hero Sentence
    month_name = target_period.strftime("%B") if target_period else "this period"
    if prev_exp is not None and prev_label:
        exp_diff = exp - prev_exp
        if exp_diff > 0:
            exp_comp = f"spending was ₹{exp_diff:,.0f} above {prev_label}"
        elif exp_diff < 0:
            exp_comp = f"spending was ₹{abs(exp_diff):,.0f} below {prev_label}"
        else:
            exp_comp = f"spending was on par with {prev_label}"
        hero_sentence = f"In {month_name} you saved {sr:.0f}% of income; {exp_comp}."
    else:
        hero_sentence = f"In {month_name} you generated {format_inr(inc)} in income and maintained a {sr:.0f}% savings rate."

    st.markdown(render_hero_banner_html("Financial Overview", period_label, hero_sentence), unsafe_allow_html=True)

    # 4. Sparkline Arrays (Last 8 months)
    recent_months = chron_months[max(0, curr_idx - 7): curr_idx + 1] if curr_idx >= 0 else chron_months[-8:]
    spk_inc = [float(df[(df['month'] == m) & (df['type'] == 'Income')]['amount'].sum()) for m in recent_months]
    spk_exp = [float(df[(df['month'] == m) & (df['type'] == 'Expense')]['amount'].sum()) for m in recent_months]
    spk_net = [spk_inc[i] - spk_exp[i] for i in range(len(recent_months))]
    spk_sr = [((spk_inc[i] - spk_exp[i]) / spk_inc[i] * 100.0) if spk_inc[i] > 0 else 0.0 for i in range(len(recent_months))]

    # 5. Row 1: KPI Row (4 Cards)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(render_kpi_card_html("Total Income", format_inr(inc), d_inc, spk_inc, "#2ECC71"), unsafe_allow_html=True)
    with k2:
        st.markdown(render_kpi_card_html("Total Expenses", format_inr(exp), d_exp, spk_exp, "#EF4444"), unsafe_allow_html=True)
    with k3:
        st.markdown(render_kpi_card_html("Net Cash Flow", format_inr(net), d_net, spk_net, "#3B82F6"), unsafe_allow_html=True)
    with k4:
        st.markdown(render_kpi_card_html("Savings Rate", f"{sr:.1f}%", d_sr, spk_sr, "#818CF8"), unsafe_allow_html=True)

    st.write("")  # Spacing

    # 6. Row 2: Large Donut + Spending Trend
    r2_col1, r2_col2 = st.columns([5, 7])
    cat_sum = category_summary(df, month=target_period)

    with r2_col1:
        st.markdown("<div class='glass-card'><div style='font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.8rem;'>Expense by Category</div>", unsafe_allow_html=True)
        donut_chart = build_altair_donut_with_center(cat_sum, exp, threshold_pct=3.0)
        st.altair_chart(donut_chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r2_col2:
        st.markdown("<div class='glass-card'><div style='font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.8rem;'>Spending Trend</div>", unsafe_allow_html=True)
        trend_chart = build_altair_spending_trend(df_monthly_full, selected_month_str=target_month_str)
        st.altair_chart(trend_chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")  # Spacing

    # 7. Row 3: Budget Progress List + Savings Rate Goal Chart
    r3_col1, r3_col2 = st.columns([5, 7])
    bva_df = budget_vs_actual(df, budgets, month=target_period)

    with r3_col1:
        st.markdown(f"<div class='glass-card'><div style='font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.8rem;'>Budget Utilization · {month_name}</div>", unsafe_allow_html=True)
        st.markdown(render_budget_progress_list_html(bva_df, max_items=5), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r3_col2:
        st.markdown("<div class='glass-card'><div style='font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.8rem;'>Monthly Savings Rate vs. 20% Target</div>", unsafe_allow_html=True)
        sr_chart = build_altair_savings_rate(df_monthly_full, goal_pct=20.0)
        st.altair_chart(sr_chart, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")  # Spacing

    # 8. Row 4: Recent Transactions List + Top 5 Expenses
    r4_col1, r4_col2 = st.columns([6, 6])
    sorted_period_recs = sort_records_by_date(m_df.to_dict("records"))
    # Reverse so latest are on top
    recent_period_recs = list(reversed(sorted_period_recs))

    with r4_col1:
        st.markdown(f"<div class='glass-card'><div style='font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.8rem;'>Recent Activity ({month_name})</div>", unsafe_allow_html=True)
        st.markdown(render_recent_transactions_html(recent_period_recs, limit=8), unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with r4_col2:
        st.markdown(f"<div class='glass-card'><div style='font-size: 1.05rem; font-weight: 700; color: #F1F5F9; margin-bottom: 0.8rem;'>Top Expenses ({month_name})</div>", unsafe_allow_html=True)
        top_exp_df = top_expenses(df, n=5, month=target_period)
        if top_exp_df.empty:
            st.caption("No expense transactions recorded.")
        else:
            show_top = top_exp_df.copy()
            st.dataframe(
                show_top,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "date": st.column_config.TextColumn("Date"),
                    "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
                    "category": st.column_config.TextColumn("Category"),
                    "description": st.column_config.TextColumn("Description"),
                },
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # 9. Static Report (Matplotlib) Expander
    st.write("")
    with st.expander("📄 Static report (Matplotlib)", expanded=False):
        fig = build_dashboard(df, budgets=budgets, month=target_period, show=False)
        st.pyplot(fig, use_container_width=True)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=200, bbox_inches="tight")
        buf.seek(0)
        plt.close(fig)

        st.download_button(
            label="📥 Download PNG Report",
            data=buf.getvalue(),
            file_name=f"dashboard_{target_period}.png",
            mime="image/png",
            key=f"dl_dash_{target_period}",
        )


# =============================================================================
# PAGE 2: TRANSACTIONS
# =============================================================================

def page_transactions(records: List[Dict[str, Any]], df: pd.DataFrame, target_period: Optional[pd.Period]) -> None:
    """Render Ledger with filters, column_config formatting, and CRUD."""
    st.subheader("💳 Transaction Ledger")

    tab_view, tab_edit, tab_del = st.tabs(["📋 Ledger View", "✏️ Edit Record", "🗑️ Delete Record"])

    with tab_view:
        if not records or df.empty:
            render_empty_state()
        else:
            col_f1, col_f2, col_f3 = st.columns([2, 2, 2])
            avail_cats = sorted(list(df["category"].unique()))
            with col_f1:
                selected_cats = st.multiselect("Category Filter", avail_cats, default=avail_cats, key="f_cats_multi")
            avail_modes = sorted(list(df["payment_mode"].unique()))
            with col_f2:
                selected_modes = st.multiselect("Payment Mode", avail_modes, default=avail_modes, key="f_modes_multi")
            with col_f3:
                search_kw = st.text_input("Keyword Search", "", placeholder="Search description...", key="f_kw")

            mask = pd.Series(True, index=df.index)
            if selected_cats:
                mask = mask & (df["category"].isin(selected_cats))
            if selected_modes:
                mask = mask & (df["payment_mode"].isin(selected_modes))
            if search_kw.strip():
                mask = mask & (df["description"].str.contains(search_kw.strip(), case=False, na=False))

            filtered_df = df[mask].copy()

            # Sort chronologically by parsed datetime, then by integer ID
            sorted_filtered = filtered_df.sort_values(
                by=["date", "id"], ascending=[True, True], na_position="last"
            ).copy()

            if "date" in sorted_filtered.columns:
                sorted_filtered["date"] = pd.to_datetime(sorted_filtered["date"]).dt.strftime("%d-%m-%Y")

            display_cols = ["id", "date", "type", "amount", "category", "payment_mode", "description"]
            cols_to_show = [c for c in display_cols if c in sorted_filtered.columns]

            st.caption(f"Showing {len(sorted_filtered)} of {len(df)} transactions")
            st.dataframe(
                sorted_filtered[cols_to_show],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "id": st.column_config.NumberColumn("ID", format="%d"),
                    "date": st.column_config.TextColumn("Date"),
                    "type": st.column_config.TextColumn("Type"),
                    "amount": st.column_config.NumberColumn("Amount (₹)", format="₹%.2f"),
                    "category": st.column_config.TextColumn("Category"),
                    "payment_mode": st.column_config.TextColumn("Payment Mode"),
                    "description": st.column_config.TextColumn("Description"),
                },
            )

    with tab_edit:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Edit Transaction")
        if not records:
            st.info("No records available to edit.")
        else:
            avail_ids = [r["id"] for r in records if "id" in r]
            selected_id = st.selectbox("Select Transaction ID", sorted(avail_ids, reverse=True), key="edit_sel_id")
            existing = find_by_id(records, selected_id)

            if existing:
                with st.form("edit_txn_form"):
                    c1, c2 = st.columns(2)
                    with c1:
                        e_desc = st.text_input("Description", value=str(existing.get("description", "")))
                        e_amt = st.text_input("Amount", value=str(existing.get("amount", "")))
                        e_date = st.text_input("Date (DD-MM-YYYY)", value=str(existing.get("date", "")))
                    with c2:
                        curr_cat = existing.get("category", "Uncategorized")
                        cat_idx = CATEGORIES.index(curr_cat) if curr_cat in CATEGORIES else 0
                        e_cat = st.selectbox("Category", CATEGORIES, index=cat_idx)
                        curr_type = existing.get("type", "Expense")
                        e_type = st.selectbox("Type", ["Expense", "Income"], index=0 if curr_type == "Expense" else 1)
                        modes_list = ["Cash", "UPI", "Card", "NetBanking"]
                        curr_mode = existing.get("payment_mode", "UPI")
                        mode_idx = modes_list.index(curr_mode) if curr_mode in modes_list else 1
                        e_mode = st.selectbox("Payment Mode", modes_list, index=mode_idx)

                    if st.form_submit_button("Update Record", type="primary"):
                        try:
                            edit_transaction(
                                DEFAULT_DATA_PATH,
                                selected_id,
                                date=e_date,
                                amount=e_amt,
                                category=e_cat,
                                payment_mode=e_mode,
                                description=e_desc,
                                type_=e_type,
                            )
                            clear_all_caches()
                            st.success(f"Transaction #{selected_id} updated successfully!")
                            st.rerun()
                        except Exception as err:
                            st.error(f"Failed to update transaction: {err}")
        st.markdown("</div>", unsafe_allow_html=True)

    with tab_del:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Delete Transaction")
        if not records:
            st.info("No records available to delete.")
        else:
            avail_ids = [r["id"] for r in records if "id" in r]
            del_id = st.selectbox("Select ID to Delete", sorted(avail_ids, reverse=True), key="del_sel_id")
            rec_to_del = find_by_id(records, del_id)
            if rec_to_del:
                st.warning(
                    f"Selected: #{rec_to_del['id']} | Date: {rec_to_del['date']} | "
                    f"Amount: {format_inr(rec_to_del['amount'])} | Category: {rec_to_del['category']}"
                )

            confirm_del = st.checkbox(
                f"Confirm permanent deletion of Transaction #{del_id}",
                key="chk_confirm_delete",
            )

            if st.button("Delete Transaction", type="secondary", key="btn_exec_delete"):
                if not confirm_del:
                    st.warning("Please confirm deletion before proceeding.")
                else:
                    try:
                        ok = delete_transaction(DEFAULT_DATA_PATH, del_id)
                        if ok:
                            clear_all_caches()
                            st.success(f"Transaction #{del_id} deleted successfully.")
                            st.rerun()
                        else:
                            st.error("Transaction not found.")
                    except Exception as err:
                        st.error(f"Deletion failed: {err}")
        st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 3: BUDGETS
# =============================================================================

def page_budgets(df: pd.DataFrame, budgets: Dict[str, float], target_period: Optional[pd.Period]) -> None:
    """Render Budgets and Variance Analysis."""
    st.subheader("🎯 Category Budgets & Variance")

    tab_audit, tab_edit = st.tabs(["📊 Variance Overview", "⚙️ Configure Budgets"])

    with tab_audit:
        if df.empty:
            render_empty_state()
        else:
            if target_period is None:
                target_period = df["month"].max()

            bva_df = budget_vs_actual(df, budgets, month=target_period)
            if bva_df.empty:
                st.info("No budget allocations or actual transactions found for this period.")
            else:
                st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                st.write(f"### Budget Progress for {target_period.strftime('%B %Y')}")
                st.markdown(render_budget_progress_list_html(bva_df, max_items=10), unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

                st.write("")
                bva_view = bva_df.reset_index().rename(columns={"index": "category"}).copy()
                st.dataframe(
                    bva_view,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "category": st.column_config.TextColumn("Category"),
                        "budget": st.column_config.NumberColumn("Allocated Budget", format="₹%.2f"),
                        "actual": st.column_config.NumberColumn("Actual Spend", format="₹%.2f"),
                        "variance": st.column_config.NumberColumn("Variance", format="₹%.2f"),
                        "pct_used": st.column_config.ProgressColumn("% Used", format="%.0f%%", min_value=0, max_value=150),
                        "status": st.column_config.TextColumn("Status"),
                    },
                )

    with tab_edit:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.subheader("Set Monthly Category Limits")
        budget_categories = [c for c in CATEGORIES if c not in ("Income", "Uncategorized")]

        with st.form("form_edit_budgets"):
            new_budgets: Dict[str, float] = {}
            cols = st.columns(2)
            for idx, cat in enumerate(budget_categories):
                with cols[idx % 2]:
                    curr_val = float(budgets.get(cat, 0.0))
                    new_val = st.number_input(
                        f"{cat} Budget (₹)",
                        min_value=0.0,
                        value=curr_val,
                        step=500.0,
                        key=f"bgt_in_{cat}",
                    )
                    if new_val > 0.0:
                        new_budgets[cat] = new_val

            if st.form_submit_button("Save Budget Configuration", type="primary"):
                try:
                    save_budgets(new_budgets, DEFAULT_BUDGET_PATH)
                    clear_all_caches()
                    st.success("Budgets saved successfully!")
                    st.rerun()
                except Exception as err:
                    st.error(f"Failed to save budgets: {err}")
        st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 4: GOALS
# =============================================================================

def page_goals(df: pd.DataFrame, goals: List[Dict[str, Any]]) -> None:
    """Render Savings Goals and Feasibility Run-Rates."""
    st.subheader("🏆 Savings Goals Tracker")

    col_view, col_add = st.columns([3, 2])

    with col_view:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("### Active Goals Progress")
        if not goals:
            st.info("No savings targets defined yet. Add your first goal on the right!")
        else:
            for g in goals:
                prog = goal_progress(df, g)
                with st.container():
                    st.write(f"#### {prog['name']}")
                    pct = float(prog.get("percent_done", 0.0))
                    st.progress(min(pct / 100.0, 1.0))

                    k1, k2, k3, k4 = st.columns(4)
                    with k1:
                        st.caption("Target")
                        st.write(f"**{format_inr(prog['target_amount'])}**")
                    with k2:
                        st.caption("Saved")
                        st.write(f"**{format_inr(prog['amount_saved'])}**")
                    with k3:
                        st.caption("Remaining")
                        st.write(f"**{format_inr(prog['amount_remaining'])}**")
                    with k4:
                        st.caption("Status")
                        st_pill = "🟢 On track" if prog["status"] == "On track" else "🟠 Behind"
                        st.write(f"**{st_pill}**")

                    st.caption(
                        f"Deadline: {prog['deadline']} | Months Left: {prog['months_left']} | "
                        f"Req. Monthly: {format_inr(prog['required_monthly_saving'])}"
                    )
                    st.divider()
        st.markdown("</div>", unsafe_allow_html=True)

    with col_add:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("### Add Savings Goal")
        with st.form("form_add_goal"):
            g_name = st.text_input("Goal Name (e.g. Emergency Fund, Laptop)")
            g_target = st.text_input("Target Amount (₹)")
            g_deadline = st.date_input("Target Deadline", value=datetime.now().date())

            if st.form_submit_button("Set Goal", type="primary"):
                dl_str = g_deadline.strftime("%d-%m-%Y")
                try:
                    added = add_goal(g_name, g_target, dl_str, path=DEFAULT_GOALS_PATH)
                    clear_all_caches()
                    st.success(f"Goal '{added['name']}' set successfully!")
                    st.rerun()
                except Exception as err:
                    st.error(f"Error setting goal: {err}")

        if goals:
            st.divider()
            st.write("### Delete Goal")
            del_goal_name = st.selectbox("Select Goal to Remove", [g["name"] for g in goals])
            if st.button("Delete Goal", type="secondary"):
                if delete_goal(del_goal_name, path=DEFAULT_GOALS_PATH):
                    clear_all_caches()
                    st.success(f"Goal '{del_goal_name}' deleted.")
                    st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 5: HEALTH SCORE
# =============================================================================

def page_health_score(df: pd.DataFrame, budgets: Dict[str, float], target_period: Optional[pd.Period]) -> None:
    """Render 0-100 Financial Health Scorecard."""
    st.subheader("🩺 Financial Health Scorecard")

    if df.empty:
        render_empty_state()
        return

    if target_period is None:
        target_period = df["month"].max()

    hs = health_score(df, budgets, month=target_period)
    score = hs.get("score")
    if score is None:
        st.info("Insufficient transaction history to compute Health Score.")
        return

    # Render Glass Gauge Component
    st.markdown(render_health_score_gauge_html(hs), unsafe_allow_html=True)

    st.write("")
    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
    st.subheader("💡 Actionable Insights & Recommendations")
    tips = hs.get("tips", [])
    if tips:
        for t in tips:
            st.info(f"👉 {t}")
    else:
        st.success("🌟 Exemplary financial health! No critical risks detected for this period.")
    st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# PAGE 6: IMPORT / EXPORT
# =============================================================================

def page_import_export() -> None:
    """Render CSV data migration tools."""
    st.subheader("📁 Data Import & Export")

    col_imp, col_exp = st.columns(2)

    with col_imp:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("### Import Transactions")
        st.caption("Upload external transaction CSV with automatic deduplication.")
        uploaded_file = st.file_uploader("Select CSV File", type=["csv"], key="csv_file_uploader")

        if uploaded_file is not None:
            if st.button("Process Import", type="primary", key="btn_run_import"):
                try:
                    temp_import_path = BASE_DIR / "data" / "_temp_upload.csv"
                    temp_import_path.write_bytes(uploaded_file.getvalue())

                    imp_count, dup_count, rej_count = import_csv(DEFAULT_DATA_PATH, temp_import_path)
                    if temp_import_path.exists():
                        temp_import_path.unlink()

                    clear_all_caches()
                    st.success(f"Import Complete! Added: {imp_count} | Duplicates: {dup_count} | Rejected: {rej_count}")
                    st.rerun()
                except Exception as err:
                    st.error(f"Import failed: {err}")
        st.markdown("</div>", unsafe_allow_html=True)

    with col_exp:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.write("### Export Ledger")
        st.caption("Download your entire ledger in Excel-compatible UTF-8-sig encoding.")

        records = get_transactions_data(str(DEFAULT_DATA_PATH))
        if not records:
            st.info("No records recorded yet to export.")
        else:
            temp_exp_path = BASE_DIR / "data" / "_temp_export.csv"
            try:
                export_csv(DEFAULT_DATA_PATH, temp_exp_path)
                csv_bytes = temp_exp_path.read_bytes()
                if temp_exp_path.exists():
                    temp_exp_path.unlink()

                st.download_button(
                    label="📥 Download Transactions CSV",
                    data=csv_bytes,
                    file_name=f"transactions_export_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                    key="btn_download_export",
                )
            except Exception as err:
                st.error(f"Export failed: {err}")
        st.markdown("</div>", unsafe_allow_html=True)


# =============================================================================
# MAIN APPLICATION ROUTER
# =============================================================================

def main() -> None:
    """Streamlit Application Entry Point."""
    st.set_page_config(
        page_title="Smart Finance",
        page_icon="💰",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    # Inject glassmorphism styling
    inject_css()

    # Preload models
    records = get_transactions_data(str(DEFAULT_DATA_PATH))
    df = get_dataframe(str(DEFAULT_DATA_PATH))
    budgets = get_budgets_data(str(DEFAULT_BUDGET_PATH))
    goals = get_goals_data(str(DEFAULT_GOALS_PATH))

    # Header Row: Brand | Top Navigation | + Add Transaction Button
    col_nav1, col_nav2, col_nav3 = st.columns([3, 6, 2])

    with col_nav1:
        st.markdown(
            """
            <div style="display: flex; align-items: center; gap: 10px; padding: 4px 0;">
                <span style="font-size: 1.8rem;">💰</span>
                <div>
                    <div style="font-size: 1.25rem; font-weight: 800; color: #F8FAFC; letter-spacing: -0.02em;">Smart Finance</div>
                    <div style="font-size: 0.72rem; color: #94A3B8; font-weight: 600;">PERSONAL WEALTH ENGINE</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    nav_options = ["Overview", "Transactions", "Budgets", "Goals", "Health", "Import/Export"]
    
    # Query parameter sync - always honor query param if provided
    q_page = st.query_params.get("page")
    if q_page:
        for opt in nav_options:
            if q_page.lower() in opt.lower():
                st.session_state["nav_page"] = opt
                st.session_state["seg_nav_control"] = opt
                break
    elif "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Overview"

    with col_nav2:
        selected_nav = st.segmented_control(
            "Navigation",
            nav_options,
            default=st.session_state["nav_page"],
            key="seg_nav_control",
            label_visibility="collapsed",
        )
        if selected_nav:
            st.session_state["nav_page"] = selected_nav

    with col_nav3:
        if st.button("➕ Add transaction", type="primary", use_container_width=True, key="btn_top_add_txn"):
            show_add_transaction_dialog()

    # Global Period Filter Bar
    if not df.empty and "year" in df.columns and "month" in df.columns:
        avail_years = ["All"] + [str(y) for y in sorted(list(df["year"].unique()), reverse=True)]
        
        # Init session states for filters (default to All / Full year for comprehensive ledger view)
        if "filter_year" not in st.session_state:
            st.session_state["filter_year"] = "All"

        # Determine months available for selected year
        if st.session_state["filter_year"] != "All":
            sub_y = int(st.session_state["filter_year"])
            months_in_y = [m.month for m in df[df["year"] == sub_y]["month"].unique()]
            avail_months = ["Full year"] + [MONTH_NAMES[m - 1] for m in sorted(months_in_y)]
        else:
            avail_months = ["Full year"] + [MONTH_NAMES[m.month - 1] for m in sorted(df["month"].unique())]
            # Deduplicate keeping order
            avail_months = list(dict.fromkeys(avail_months))

        if "filter_month" not in st.session_state or st.session_state["filter_month"] not in avail_months:
            st.session_state["filter_month"] = "Full year"

        f_col1, f_col2, f_col3 = st.columns([2, 3, 7])
        with f_col1:
            sel_year = st.selectbox("Year", avail_years, index=avail_years.index(st.session_state["filter_year"]), key="sel_filter_yr")
            st.session_state["filter_year"] = sel_year

        with f_col2:
            cur_m_idx = avail_months.index(st.session_state["filter_month"]) if st.session_state["filter_month"] in avail_months else 0
            sel_month = st.selectbox("Month", avail_months, index=cur_m_idx, key="sel_filter_mo")
            st.session_state["filter_month"] = sel_month

        with f_col3:
            st.write("")  # Alignment spacer

        filtered_df, target_period, period_label = apply_global_period_filter(
            df, st.session_state["filter_year"], st.session_state["filter_month"]
        )
    else:
        filtered_df = df
        target_period = None
        period_label = "All Time"

    st.write("")  # Spacing

    # Page Routing
    active_page = st.session_state.get("nav_page", "Overview")

    try:
        if active_page == "Overview":
            page_overview(filtered_df, budgets, target_period, period_label)
        elif active_page == "Transactions":
            page_transactions(records, filtered_df, target_period)
        elif active_page == "Budgets":
            page_budgets(filtered_df, budgets, target_period)
        elif active_page == "Goals":
            page_goals(filtered_df, goals)
        elif active_page == "Health":
            page_health_score(filtered_df, budgets, target_period)
        elif active_page == "Import/Export":
            page_import_export()
    except Exception as err:
        st.error(f"Application Error: {err}")


if __name__ == "__main__":
    main()
