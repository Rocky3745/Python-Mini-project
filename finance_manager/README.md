# Smart Personal Finance Manager

A modular, production-grade Python CLI personal finance manager with automated categorization, machine-learned keywords, budget tracking, vectorized analytics, interactive data visualization, savings goals progress tracking, financial health scoring, and publication-ready multi-page PDF reporting.

---

## 🌟 Feature Overview

| Phase | Module | Key Capabilities |
| :--- | :--- | :--- |
| **Phase 1** | `validators.py` | Strict calendar date parsing (`DD-MM-YYYY`), currency & comma grouping parser (`parse_amount` with Western & Indian numbering), 2-tier keyword categorization, payment mode validation. |
| **Phase 2** | `storage.py`, `finance_utils.py` | Safe transactional storage (`utf-8-sig`), atomic writes, rolling `.bak` backups, `.skipped.csv` malformed row quarantine, Indian Rupee currency formatting (`format_inr`). |
| **Phase 3** | `analytics.py` | High-performance vectorized analytics with pandas/numpy: monthly cash flow summaries, category share analysis, cross-tabulated pivots, budget vs actual variance, linear regression trend. |
| **Phase 4** | `dashboard.py` | Publication-quality 2x2 Matplotlib dashboard: Top KPI strip, category expense donut chart, multi-month income/expense trajectory with polyfit trendline, horizontal budget vs actual bars, and savings rate bar chart. |
| **Phase 5** | `goals.py`, `report.py`, `main.py` | **Chronological Datetime Sort Proof**, **Real-Time Budget Crossing Alerts** (80% warning & 100% over budget), **Vectorized Savings Goals Tracker** (run-rate run rate), **0–100 Financial Health Score**, **Machine-Learned Keyword Memory**, and **2-Page Executive PDF Reports** via `PdfPages`. |
| **Phase 6** | `app.py`, `test_ui.py` | **Interactive Streamlit Web Dashboard**: Sidebar page navigation, live auto-categorization & validation, budget configuration & variance colors, CSV import/export, analytical insights, milestone goals, health scorecards, and graceful empty states. |

---

## 🏛️ Project Architecture

```
Fianance_Tracker/
├── main.py                     # Root CLI application runner
├── app.py                      # Interactive Streamlit Web UI application
├── requirements.txt             # Pinned production dependencies
├── README.md                    # System documentation and user manual
├── data/                        # Persistent application storage
│   ├── transactions.csv         # Ledger transactions (CSV with utf-8-sig)
│   ├── budgets.json             # Category budget allocations (atomic JSON)
│   ├── goals.json               # Savings target goals & deadlines
│   └── custom_keywords.json     # User-learned keyword category overrides
├── reports/                     # Generated visual assets & PDF statements
│   ├── dashboard_<YYYY-MM>.png  # High-resolution PNG visual dashboards
│   └── report_<YYYY-MM>.pdf     # 2-Page Executive PDF Financial Statements
├── finance_manager/             # Application source package
│   ├── __init__.py
│   ├── main.py                  # CLI menu controller and user workflows
│   ├── app.py                   # Streamlit runner proxy
│   ├── finance_utils.py         # Financial helpers, INR formatting, date sorting
│   ├── validators.py            # Regex validation engines & auto-categorization
│   ├── storage.py               # Transaction storage, backup, import/export
│   ├── analytics.py             # Vectorized pandas/numpy analytics & Health Score
│   ├── dashboard.py             # Matplotlib visual dashboard generator
│   ├── goals.py                 # Savings goals tracker and 3-month run-rate engine
│   ├── report.py                # Multi-page PDF report engine using PdfPages
│   └── tests/                   # Pytest test suite
│       ├── conftest.py          # Enforces headless matplotlib (MPLBACKEND=Agg)
│       ├── test_validators.py   # Regex validation unit tests
│       ├── test_storage.py      # Storage and corruption recovery tests
│       ├── test_paths.py        # Absolute path anchoring tests
│       ├── test_analytics.py    # Analytical summary & variance tests
│       ├── test_dashboard.py    # Visualization layout & formatting tests
│       ├── test_phase5.py       # Phase 5 integration & unit test suite
│       └── test_ui.py           # Streamlit AppTest integration tests
```

---

## 🔍 Validation & Regular Expression Engine (`validators.py`)

All transaction inputs pass through strict validation before entering the storage pipeline:

| Target | Regex / Validation Logic | Examples |
| :--- | :--- | :--- |
| **Date** | Strict calendar validation (1900–2100) handling leap years, 30/31-day months. | `15-08-2024`, `29-02-2024` |
| **Amount** | Currency strip (`₹`, `Rs.`, `INR`) followed by single fullmatch regex:<br>`^(?:\d+\|\d{1,3}(?:,\d{3})+\|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d{1,2})?$`<br>Accepts plain digits, Western grouping, or Indian grouping. Rejects spaces. | `1250`, `₹1,25,000.50`, `Rs. 1,000` |
| **Category** | Two-tier keyword detection: **Strong** (brands/specific terms) checked first, then **Weak** generic keywords (`recharge`, `fees`, `book`, `course`, `refund`). Plurals handled (`\b(?:kw)(?:s\|es)?\b`). | `swiggy` → Food, `metro` → Transport |
| **Payment Mode**| Case-insensitive whitelist matching: `Cash`, `UPI`, `Card`, `NetBanking`. | `upi`, `CARD` |

---

## 📊 Financial Health Score Formula (`analytics.py`)

The Financial Health Score provides a holistic **0–100 rating** computed across four fundamental pillars of personal financial resilience:

$$\text{Health Score} = S_{\text{rate}} + B_{\text{adherence}} + T_{\text{spending}} + C_{\text{consistency}}$$

1. **Savings Rate ($S_{\text{rate}}$, 0–40 pts)**:
   $$\text{rate} = \frac{\text{Income} - \text{Expense}}{\text{Income}} \times 100$$
   $$S_{\text{rate}} = \min\left(\frac{\text{rate}}{30}, 1.0\right) \times 40.0 \quad (\text{if } \text{rate} > 0 \text{ else } 0)$$

2. **Budget Adherence ($B_{\text{adherence}}$, 0–30 pts)**:
   $$B_{\text{adherence}} = \frac{\text{Categories Not Over Budget}}{\text{Total Budgeted Categories}} \times 30.0$$

3. **Spending Trajectory ($T_{\text{spending}}$, 0–15 pts)**:
   - **Falling** spend: $15.0\text{ pts}$
   - **Stable** spend: $10.0\text{ pts}$
   - **Rising** spend: $0.0\text{ pts}$

4. **Spending Consistency ($C_{\text{consistency}}$, 0–15 pts)**:
   $$CV = \frac{\sigma_{\text{expenses}}}{\mu_{\text{expenses}}}$$
   $$C_{\text{consistency}} = 15.0 \times (1.0 - \min(CV, 1.0))$$

### Rating Bands
- **80.0 – 100.0**: 🟢 **Excellent** (Strong savings, strict budget discipline, stable burn rate)
- **60.0 – 79.9**: 🔵 **Good** (Healthy cash flow, minor budget overruns)
- **40.0 – 59.9**: 🟡 **Fair** (Low savings rate or high expenditure variance)
- **< 40.0**: 🔴 **Needs Attention** (Spending exceeds income or accelerating deficit)

---

## 🎯 Savings Goals & Run-Rate Engine (`goals.py`)

Tracks persistent savings targets in `data/goals.json`:
- **Cumulative Net Savings**: Accrues net cash flow ($\sum \text{signed}$) from goal creation date up to the reporting date.
- **Run-Rate Feasibility**: Compares the required monthly saving ($\frac{\text{Remaining}}{\text{Months Left}}$) against the user's **3-month rolling average net cash flow**.
- **Status Determination**: Tagged as **"On track"** if 3-month average net savings meets or exceeds required monthly savings (or if target reached), otherwise **"Behind"**.

---

## 📑 Executive PDF Report Generation (`report.py`)

Generates a publication-grade 2-page PDF financial statement without third-party PDF dependencies using `matplotlib.backends.backend_pdf.PdfPages`:
- **Page 1**: High-resolution financial dashboard (KPI cards, Category donut chart, Income/Expense trendlines, Budget vs Actual comparison bars, Savings rate vs 20% benchmark).
- **Page 2**: Comprehensive financial health scorecard, pillar score breakdown, actionable data-driven recommendations, top 5 expenses table, budget audit table, and savings goals status.

---

## 🚀 Setup & Installation

Ensure Python 3.10+ is installed.

```bash
# Install pinned dependencies
python -m pip install -r requirements.txt
```

Pinned dependencies (`requirements.txt`):
```
pandas==3.1.1
numpy==2.5.5
matplotlib==3.11.2
pytest==9.2.0
streamlit==1.67.0
```

---

## 💻 Running the CLI Application

Launch the interactive CLI from the repository root or from within `finance_manager/`:

```bash
python main.py
```

### Main CLI Menu
```
==================================================
     Smart Personal Finance Manager (Phase 5)
==================================================
 1 Add Transaction
 2 View Transactions (Paginated, Sorted)
 3 Edit Transaction
 4 Delete Transaction
 5 Import CSV
 6 Export CSV
 7 Search Transactions
 8 Monthly Financial Report
 9 Category Expenditure Report
 10 Set / View Budgets
 11 Budget vs Actual
 12 View Dashboard
 13 Save Dashboard PNG
 14 Savings Goals
 15 Financial Health Score
 16 Generate PDF Report
 0 Exit
==================================================
```

---

## 🌐 Run the Web Dashboard (Streamlit UI)

Launch the interactive web UI:

```bash
streamlit run app.py
# Or if streamlit is not in your system PATH:
python -m streamlit run app.py
```

The Streamlit web dashboard provides:
- **Interactive Visual Dashboard**: Month selector with KPI cards (`st.metric`), rubric Matplotlib charts (`st.pyplot`), and dynamic "Biggest driver" insight banner.
- **Transaction Ledger**: Advanced filterable table by date range, category, payment mode, and keyword search. Form to add new transactions with live auto-categorization, category override, and validation alerts (`st.error`). Inline edit and delete with confirmation checkboxes.
- **Budget Tracking & Variance**: Real-time budget-vs-actual variance table with color-coded status badges, and an intuitive form to configure per-category monthly limits.
- **Data Import & Export**: One-click CSV import with detailed summary metrics (imported / duplicates / rejected) and instant CSV export download.
- **Financial Insights**: Vectorized monthly cash flow breakdowns, category share of wallet, and cross-tabulated month-by-category pivots.
- **Savings Goals & Health Score**: Goal milestone progress bars with run-rate feasibility checks, plus 0–100 health scoring with data-driven recommendations.

### Web Dashboard Preview
![Financial Dashboard](reports/dashboard_2024-08.png)

---

## 🧪 Running the Test Suite

Run the complete automated test suite across all phases:

```bash
python -m pytest -q
```
