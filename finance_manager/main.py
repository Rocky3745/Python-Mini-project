"""
Smart Personal Finance Manager - CLI Application.

Phase 3 Menu-driven Command Line Interface:
  1 Add Transaction
  2 View Transactions (Paginated, Sorted)
  3 Edit Transaction
  4 Delete Transaction
  5 Import CSV
  6 Export CSV
  7 Search Transactions
  8 Monthly Financial Report (Income, Expense, Net, Savings Rate, Trend)
  9 Category Report (Totals, Shares %, Counts)
  10 Set/View Budgets (JSON storage, atomic writes)
  11 Budget vs Actual (Variance, % Used, Status: OK, Warning, Over, No budget)
  0 Exit

Robust input handling: re-prompts on invalid input, handles Ctrl+C / EOF gracefully.
"""

from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Union
import pandas as pd

# Ensure parent and package paths are accessible
BASE_DIR = Path(__file__).resolve().parent
CURRENT_DIR = BASE_DIR
ROOT_DIR = CURRENT_DIR.parent

DATA_DIR = (BASE_DIR / "data").resolve()
DEFAULT_DATA_PATH = (DATA_DIR / "transactions.csv").resolve()
DEFAULT_BUDGET_PATH = (DATA_DIR / "budgets.json").resolve()
DEFAULT_REPORTS_DIR = (BASE_DIR / "reports").resolve()

for p in (str(CURRENT_DIR), str(ROOT_DIR)):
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
        save_budgets,
        spending_trend,
        top_expenses,
    )
    from dashboard import (
        build_dashboard,
        parse_month,
        save_dashboard,
        view_dashboard,
    )
    from finance_utils import (
        CATEGORIES,
        build_record,
        categorize_transaction,
        find_by_id,
        format_inr,
        load_custom_keywords,
        round_half_up,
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
    )
    from validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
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
        save_budgets,
        spending_trend,
        top_expenses,
    )
    from finance_manager.dashboard import (
        build_dashboard,
        parse_month,
        save_dashboard,
        view_dashboard,
    )
    from finance_manager.finance_utils import (
        CATEGORIES,
        build_record,
        categorize_transaction,
        find_by_id,
        format_inr,
        load_custom_keywords,
        round_half_up,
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
    )
    from finance_manager.validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )


# =============================================================================
# CLI HELPERS & INPUT UTILITIES
# =============================================================================

def prompt_input(
    prompt_text: str,
    validator: Optional[Callable[[str], bool]] = None,
    error_msg: str = "Invalid input. Please try again.",
    allow_empty: bool = False,
    default: Optional[str] = None,
) -> str:
    """Prompt user for input with validation and optional default."""
    while True:
        try:
            val = input(prompt_text).strip()
            if not val and default is not None:
                return default
            if not val and allow_empty:
                return ""
            if not val and not allow_empty:
                print("Input cannot be empty. Please enter a value.")
                continue

            if validator:
                if validator(val):
                    return val
                print(error_msg)
                continue

            return val
        except (KeyboardInterrupt, EOFError):
            print("\n[Operation cancelled by user]")
            raise


def render_table(records: List[Dict[str, Any]]) -> None:
    """Render a clean tabular view of transactions."""
    if not records:
        print("No transactions found.")
        return

    print("-" * 92)
    print(
        f"{'ID':<6} | {'Date':<11} | {'Type':<8} | {'Amount':<15} | {'Category':<15} | {'Mode':<11} | {'Description'}"
    )
    print("-" * 92)

    for r in records:
        inr = format_inr(r.get("amount", 0.0))
        print(
            f"{r.get('id', 0):<6} | "
            f"{r.get('date', ''):<11} | "
            f"{r.get('type', ''):<8} | "
            f"{inr:<15} | "
            f"{r.get('category', ''):<15} | "
            f"{r.get('payment_mode', ''):<11} | "
            f"{r.get('description', '')}"
        )
    print("-" * 92)


# =============================================================================
# CLI ACTION CONTROLLERS
# =============================================================================

class FinanceCLI:
    """State-free controller encapsulation for CLI actions."""

    def __init__(
        self,
        data_path: Optional[Union[str, Path]] = None,
        budget_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if data_path is None:
            self.data_path = DEFAULT_DATA_PATH
        else:
            p = Path(data_path)
            self.data_path = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()
        self.data_path.parent.mkdir(parents=True, exist_ok=True)

        if budget_path is not None:
            bp = Path(budget_path)
            self.budget_path = bp.resolve() if bp.is_absolute() else (BASE_DIR / bp).resolve()
        else:
            self.budget_path = (self.data_path.parent / "budgets.json").resolve()
        self.budget_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Core Transaction Actions (1-7) ---

    def action_add(self) -> None:
        """Add a new transaction record."""
        print("\n--- Add New Transaction ---")
        today_str = datetime.now().strftime("%d-%m-%Y")

        date_str = prompt_input(
            f"Enter Date (DD-MM-YYYY) [Press Enter for today: {today_str}]: ",
            validator=validate_date,
            error_msg="Invalid date format or non-existent calendar date (1900-2100).",
            default=today_str,
        )

        while True:
            amt_raw = prompt_input("Enter Amount (e.g. 1250, ₹1,250.00, Rs. 500): ")
            try:
                parsed_amt = parse_amount(amt_raw)
                break
            except ValueError as err:
                print(f"Error: {err}. Please enter a valid positive amount.")

        desc = prompt_input("Enter Description: ")

        auto_cat = auto_categorize(desc)
        print(f"Auto-detected category: '{auto_cat}'")
        cat_choice = prompt_input(
            f"Press Enter to keep '{auto_cat}', or type category name: ",
            allow_empty=True,
        )

        final_cat = auto_cat
        if cat_choice:
            matched_cat = next(
                (c for c in CATEGORIES if c.lower() == cat_choice.lower()), None
            )
            if matched_cat:
                final_cat = matched_cat
            else:
                print(f"Unrecognized category '{cat_choice}'. Defaulting to '{auto_cat}'.")

        inferred_type = "Income" if final_cat == "Income" else "Expense"
        type_input = prompt_input(
            f"Transaction Type [Press Enter for '{inferred_type}']: ",
            default=inferred_type,
        )
        final_type = (
            "Income" if type_input.strip().lower() == "income" else "Expense"
        )

        mode = prompt_input(
            "Enter Payment Mode (Cash, UPI, Card, NetBanking): ",
            validator=validate_payment_mode,
            error_msg="Invalid payment mode. Allowed: Cash, UPI, Card, NetBanking.",
        )

        try:
            record = build_record(
                date=date_str,
                amount=parsed_amt,
                description=desc,
                payment_mode=mode,
                category=final_cat,
                type_=final_type,
            )
            saved = add_transaction(self.data_path, record)
            print(f"\n[Success] Transaction #{saved['id']} added successfully:")
            print(
                f"  ID: {saved['id']} | Date: {saved['date']} | Amount: {format_inr(saved['amount'])} | "
                f"Category: {saved['category']} | Mode: {saved['payment_mode']} | Desc: {saved['description']}"
            )
        except Exception as err:
            print(f"\n[Error] Failed to add transaction: {err}")

    def action_view(self) -> None:
        """View transactions with pagination (20 per page) sorted by date."""
        print("\n--- View Transactions ---")
        records = load_transactions(self.data_path)
        if not records:
            print(f"No transactions recorded yet in '{self.data_path.name}'.")
            return

        sorted_records = sort_records_by_date(records)
        page_size = 20
        total_records = len(sorted_records)
        total_pages = (total_records + page_size - 1) // page_size
        current_page = 0

        while True:
            start_idx = current_page * page_size
            end_idx = min(start_idx + page_size, total_records)
            page_slice = sorted_records[start_idx:end_idx]

            print(f"\nShowing page {current_page + 1} of {total_pages} (Transactions {start_idx + 1}-{end_idx} of {total_records}):")
            render_table(page_slice)

            if total_pages <= 1:
                break

            prompt_nav = "Enter 'n' for next page, 'p' for previous, or 'q' to return to menu: "
            choice = input(prompt_nav).strip().lower()
            if choice == "n":
                if current_page < total_pages - 1:
                    current_page += 1
                else:
                    print("You are already on the last page.")
            elif choice == "p":
                if current_page > 0:
                    current_page -= 1
                else:
                    print("You are already on the first page.")
            elif choice == "q" or not choice:
                break
            else:
                print("Invalid option. Enter 'n', 'p', or 'q'.")

    def action_edit(self) -> None:
        """Edit an existing transaction."""
        print("\n--- Edit Transaction ---")
        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available to edit.")
            return

        id_str = prompt_input("Enter Transaction ID to edit: ")
        try:
            target_id = int(id_str)
        except ValueError:
            print("Invalid ID format. Must be an integer.")
            return

        record = find_by_id(records, target_id)
        if not record:
            print(f"Transaction with ID #{target_id} not found.")
            return

        print("\nCurrent transaction values (Press Enter to keep current value):")
        print(f"  Current Date:         {record['date']}")
        print(f"  Current Amount:       {format_inr(record['amount'])}")
        print(f"  Current Description:  {record['description']}")
        print(f"  Current Category:     {record['category']}")
        print(f"  Current Payment Mode: {record['payment_mode']}")
        print(f"  Current Type:         {record['type']}")
        print("-" * 50)

        changes: Dict[str, Any] = {}

        new_date = prompt_input(f"New Date [current: {record['date']}]: ", allow_empty=True)
        if new_date:
            if validate_date(new_date):
                changes["date"] = new_date
            else:
                print("Invalid date format. Retaining existing date.")

        new_amt = prompt_input(f"New Amount [current: {record['amount']}]: ", allow_empty=True)
        if new_amt:
            try:
                parsed_amt = parse_amount(new_amt)
                changes["amount"] = parsed_amt
            except ValueError as err:
                print(f"Invalid amount ({err}). Retaining existing amount.")

        new_desc = prompt_input(f"New Description [current: {record['description']}]: ", allow_empty=True)
        if new_desc:
            changes["description"] = new_desc

        new_cat = prompt_input(f"New Category [current: {record['category']}]: ", allow_empty=True)
        if new_cat:
            matched_cat = next((c for c in CATEGORIES if c.lower() == new_cat.lower()), None)
            if matched_cat:
                changes["category"] = matched_cat
            else:
                print(f"Invalid category '{new_cat}'. Retaining existing category.")

        new_mode = prompt_input(f"New Payment Mode [current: {record['payment_mode']}]: ", allow_empty=True)
        if new_mode:
            if validate_payment_mode(new_mode):
                changes["payment_mode"] = new_mode
            else:
                print("Invalid payment mode. Retaining existing mode.")

        new_type = prompt_input(f"New Type [current: {record['type']}]: ", allow_empty=True)
        if new_type:
            cand = new_type.strip().capitalize()
            if cand in ("Income", "Expense"):
                changes["type"] = cand
            else:
                print("Invalid type (must be Income or Expense). Retaining existing type.")

        if not changes:
            print("No fields modified.")
            return

        try:
            updated = edit_transaction(self.data_path, target_id, **changes)
            print(f"\n[Success] Transaction #{updated['id']} updated successfully:")
            print(
                f"  ID: {updated['id']} | Date: {updated['date']} | Amount: {format_inr(updated['amount'])} | "
                f"Category: {updated['category']} | Mode: {updated['payment_mode']} | Desc: {updated['description']}"
            )
        except Exception as err:
            print(f"\n[Error] Failed to edit transaction: {err}")

    def action_delete(self) -> None:
        """Delete an existing transaction with confirmation."""
        print("\n--- Delete Transaction ---")
        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available to delete.")
            return

        id_str = prompt_input("Enter Transaction ID to delete: ")
        try:
            target_id = int(id_str)
        except ValueError:
            print("Invalid ID format. Must be an integer.")
            return

        record = find_by_id(records, target_id)
        if not record:
            print(f"Transaction with ID #{target_id} not found.")
            return

        print("\nRecord to delete:")
        print(
            f"  ID: {record['id']} | Date: {record['date']} | Type: {record['type']} | "
            f"Amount: {format_inr(record['amount'])} | Category: {record['category']} | "
            f"Mode: {record['payment_mode']} | Desc: {record['description']}"
        )

        confirm = prompt_input(
            f"Are you sure you want to delete transaction #{target_id}? (y/n): "
        ).lower()

        if confirm in ("y", "yes"):
            try:
                deleted = delete_transaction(self.data_path, target_id)
                print(f"[Success] Transaction #{deleted['id']} deleted successfully.")
            except Exception as err:
                print(f"[Error] Failed to delete transaction: {err}")
        else:
            print("Deletion cancelled.")

    def action_import(self) -> None:
        """Import transactions from external CSV."""
        print("\n--- Import Transactions from CSV ---")
        src_path_str = prompt_input("Enter path to source CSV file: ")
        src_path = Path(src_path_str)

        if not src_path.exists() or not src_path.is_file():
            print(f"[Error] File not found: '{src_path}'.")
            return

        try:
            summary = import_csv(src_path, self.data_path)
            print("\n[Import Summary]")
            print(f"  ✓ Successfully imported: {summary['imported']}")
            print(f"  - Duplicate records skipped: {summary['duplicates']}")
            print(f"  ✗ Rejected rows: {len(summary['rejected'])}")

            if summary["rejected"]:
                print("\nRejected Rows Details (up to first 5):")
                for row_no, reason in summary["rejected"][:5]:
                    print(f"    Line {row_no}: {reason}")
                if len(summary["rejected"]) > 5:
                    print(f"    ... and {len(summary['rejected']) - 5} more.")
        except Exception as err:
            print(f"[Error] Failed during import: {err}")

    def action_export(self) -> None:
        """Export transactions to CSV with optional filters."""
        print("\n--- Export Transactions to CSV ---")
        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available to export.")
            return

        dest_str = prompt_input("Enter destination CSV file path (e.g. data/export.csv): ")
        dest_path = Path(dest_str)

        month_str = prompt_input("Filter by month (1-12, or press Enter for all months): ", allow_empty=True)
        year_str = prompt_input("Filter by year (e.g. 2024, or press Enter for all years): ", allow_empty=True)

        month_val = int(month_str) if month_str.isdigit() else None
        year_val = int(year_str) if year_str.isdigit() else None

        try:
            count = export_csv(dest_path, records, month=month_val, year=year_val)
            print(f"[Success] Exported {count} transactions to '{dest_path}'.")
        except Exception as err:
            print(f"[Error] Export failed: {err}")

    def action_search(self) -> None:
        """Search transactions by keyword, category, or month/year."""
        print("\n--- Search Transactions ---")
        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available to search.")
            return

        print("1 Search by Keyword (in description)")
        print("2 Search by Category")
        print("3 Search by Month and Year")
        choice = prompt_input("Choose search mode (1-3): ")

        filtered: List[Dict[str, Any]] = []

        if choice == "1":
            kw = prompt_input("Enter search keyword: ").lower()
            filtered = [r for r in records if kw in r.get("description", "").lower()]
        elif choice == "2":
            print(f"Available categories: {', '.join(CATEGORIES)}")
            cat = prompt_input("Enter category name: ").lower()
            filtered = [r for r in records if r.get("category", "").lower() == cat]
        elif choice == "3":
            month_str = prompt_input("Enter month (1-12): ")
            year_str = prompt_input("Enter 4-digit year (e.g. 2024): ")
            if month_str.isdigit() and year_str.isdigit():
                m_target = int(month_str)
                y_target = int(year_str)
                for r in records:
                    d = str(r.get("date", ""))
                    if len(d) == 10 and d[2] == "-" and d[5] == "-":
                        try:
                            if int(d[3:5]) == m_target and int(d[6:10]) == y_target:
                                filtered.append(r)
                        except ValueError:
                            pass
            else:
                print("Invalid month or year entered.")
                return
        else:
            print("Invalid search mode.")
            return

        print(f"\nFound {len(filtered)} matching transaction(s):")
        render_table(sort_records_by_date(filtered))

    # --- Analytics & Reporting Actions (8-11) ---

    def action_monthly_report(self) -> None:
        """Menu 8: Generate comprehensive monthly financial report with trend analysis."""
        print("\n" + "=" * 88)
        print(f"{'MONTHLY FINANCIAL REPORT':^88}")
        print("=" * 88)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available to generate monthly report.")
            return

        df = load_df(records)
        summary = monthly_summary(df)
        if summary.empty:
            print("No summary data available.")
            return

        mom = month_over_month(df)
        slope, label = spending_trend(df)

        print(
            f"{'Month':<10} | {'Total Income':<15} | {'Total Expense':<15} | {'Net Cash Flow':<15} | {'Savings Rate':<12} | {'MoM Expense'}"
        )
        print("-" * 88)

        for month_period, row in summary.iterrows():
            inc_str = format_inr(row["income"])
            exp_str = format_inr(row["expense"])
            net_str = format_inr(row["net"])
            sr_str = f"{row['savings_rate']:.2f}%"

            mom_val = mom.get(month_period)
            if mom_val is not None and not pd.isna(mom_val):
                mom_str = f"{'+' if mom_val > 0 else ''}{mom_val:.2f}%"
            else:
                mom_str = "-"

            print(
                f"{str(month_period):<10} | "
                f"{inc_str:<15} | "
                f"{exp_str:<15} | "
                f"{net_str:<15} | "
                f"{sr_str:<12} | "
                f"{mom_str}"
            )

        print("-" * 88)
        print(f"Spending Trajectory: {label} (Trend slope: {format_inr(slope)}/month)")
        print("=" * 88)

    def action_category_report(self) -> None:
        """Menu 9: Generate category expenditure report with shares and optional month filter."""
        print("\n" + "=" * 76)
        print(f"{'CATEGORY EXPENDITURE REPORT':^76}")
        print("=" * 76)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available to generate category report.")
            return

        df = load_df(records)
        month_input = prompt_input(
            "Filter by month (YYYY-MM, e.g. 2024-05, or press Enter for all time): ",
            allow_empty=True,
        )

        month_val = month_input if month_input else None
        summary = category_summary(df, month=month_val)

        if summary.empty:
            scope = f"for month {month_val}" if month_val else "in the dataset"
            print(f"No expense transactions recorded {scope}.")
            return

        scope_str = f"Period: {month_val}" if month_val else "Period: All Time"
        print(f"\n{scope_str}")
        print("-" * 76)
        print(f"{'Category':<20} | {'Total Expense':<18} | {'% of Spend':<14} | {'Txn Count'}")
        print("-" * 76)

        for cat, row in summary.iterrows():
            print(
                f"{str(cat):<20} | "
                f"{format_inr(row['total']):<18} | "
                f"{row['share_pct']:>6.2f}%        | "
                f"{int(row['count']):>6}"
            )

        print("-" * 76)
        total_exp = summary["total"].sum()
        total_cnt = int(summary["count"].sum())
        print(
            f"{'Total':<20} | {format_inr(total_exp):<18} | {'100.00%':>6}        | {total_cnt:>6}"
        )
        print("=" * 76)

        # Additional insights if specific month selected
        if month_val:
            try:
                avg_burn = avg_daily_spend(df, month_val)
                print(f"Daily Average Burn Rate ({month_val}): {format_inr(avg_burn)} / day")
            except Exception:
                pass

            top_5 = top_expenses(df, n=5, month=month_val)
            if not top_5.empty:
                print(f"\nTop {len(top_5)} Expenses for {month_val}:")
                for _, r in top_5.iterrows():
                    d_str = r['date'].strftime('%d-%m-%Y') if hasattr(r['date'], 'strftime') else str(r['date'])
                    print(f"  • {d_str}: {format_inr(r['amount'])} ({r['category']}) - {r['description']}")

    def action_manage_budgets(self) -> None:
        """Menu 10: Set or view category budgets in data/budgets.json."""
        print("\n--- Manage Category Budgets ---")
        budgets = load_budgets(self.budget_path)

        print("1 View current budgets")
        print("2 Set/Update category budget")
        print("3 Clear a category budget")
        choice = prompt_input("Choose option (1-3): ")

        if choice == "1":
            if not budgets:
                print("No budgets currently configured.")
                return
            print("\n" + "=" * 45)
            print(f"{'MONTHLY BUDGET ALLOCATIONS':^45}")
            print("=" * 45)
            print(f"{'Category':<22} | {'Monthly Budget'}")
            print("-" * 45)
            total_b = 0.0
            for cat, amt in sorted(budgets.items()):
                print(f"{cat:<22} | {format_inr(amt)}")
                total_b += amt
            print("-" * 45)
            print(f"{'Total Budget':<22} | {format_inr(total_b)}")
            print("=" * 45)

        elif choice == "2":
            print(f"\nAvailable categories: {', '.join(CATEGORIES)}")
            cat_input = prompt_input("Enter category name: ")
            matched_cat = next((c for c in CATEGORIES if c.lower() == cat_input.lower()), None)
            if not matched_cat:
                print(f"[Error] Unknown category '{cat_input}'.")
                return

            amt_input = prompt_input(f"Enter monthly budget amount for '{matched_cat}' (e.g. 15000): ")
            try:
                val = parse_amount(amt_input)
            except ValueError as err:
                print(f"[Error] Invalid budget amount: {err}")
                return

            budgets[matched_cat] = val
            try:
                save_budgets(budgets, self.budget_path)
                print(f"[Success] Budget for '{matched_cat}' set to {format_inr(val)}.")
            except Exception as err:
                print(f"[Error] Failed to save budget: {err}")

        elif choice == "3":
            if not budgets:
                print("No budgets to clear.")
                return
            cat_input = prompt_input("Enter category name to remove: ")
            matched_cat = next((c for c in budgets.keys() if c.lower() == cat_input.lower()), None)
            if not matched_cat:
                print(f"No budget allocation found for '{cat_input}'.")
                return
            del budgets[matched_cat]
            save_budgets(budgets, self.budget_path)
            print(f"[Success] Removed budget for '{matched_cat}'.")

    def action_budget_vs_actual(self) -> None:
        """Menu 11: Budget vs Actual variance report with OK, Warning, Over status."""
        print("\n" + "=" * 94)
        print(f"{'BUDGET VS ACTUAL VARIANCE REPORT':^94}")
        print("=" * 94)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available. Please add or import data first.")
            return

        df = load_df(records)
        budgets = load_budgets(self.budget_path)

        # Default to the most recent month present in the transactions
        latest_month = str(df["month"].max()) if not df.empty else datetime.now().strftime("%Y-%m")

        month_str = prompt_input(
            f"Enter month to evaluate (YYYY-MM or MM-YYYY) [Press Enter for latest: {latest_month}]: ",
            allow_empty=True,
            default=latest_month,
        )

        try:
            target_period = parse_month(month_str, default=latest_month)
        except ValueError as err:
            print(f"[Error] {err}")
            return

        bva = budget_vs_actual(df, budgets, target_period)

        if bva.empty:
            print(f"No spending or budget data recorded for month {target_period}.")
            return

        print(f"\nEvaluation Month: {target_period}")
        print("-" * 94)
        print(
            f"{'Category':<18} | {'Budget':<15} | {'Actual Spend':<15} | {'Variance (Surplus)':<18} | {'% Used':<8} | {'Status'}"
        )
        print("-" * 94)

        for cat, row in bva.iterrows():
            b_val = row["budget"]
            a_val = row["actual"]
            v_val = row["variance"]
            pct = row["pct_used"]
            stat = row["status"]

            b_str = format_inr(b_val) if not pd.isna(b_val) else "No budget"
            a_str = format_inr(a_val)
            v_str = format_inr(v_val) if not pd.isna(v_val) else "N/A"
            pct_str = f"{round_half_up(pct, 1):.1f}%" if stat != "No budget" else "N/A"

            print(
                f"{str(cat):<18} | "
                f"{b_str:<15} | "
                f"{a_str:<15} | "
                f"{v_str:<18} | "
                f"{pct_str:>6}   | "
                f"{stat}"
            )

        print("-" * 94)
        avg_burn = avg_daily_spend(df, target_period)
        print(f"Average Daily Spending in {target_period}: {format_inr(avg_burn)} / day")
        print("=" * 94)

    def action_view_dashboard(self) -> None:
        """Menu 12: View interactive graphical financial dashboard."""
        print("\n" + "=" * 50)
        print("          VISUAL FINANCIAL DASHBOARD")
        print("=" * 50)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available. Please add or import data first.")
            return

        df = load_df(records)
        budgets = load_budgets(self.budget_path)

        latest_month = str(df["month"].max()) if not df.empty else datetime.now().strftime("%Y-%m")
        month_raw = prompt_input(
            f"Enter month to view (YYYY-MM or MM-YYYY) [Press Enter for latest: {latest_month}]: ",
            allow_empty=True,
            default=latest_month,
        )

        try:
            target_period = parse_month(month_raw, default=latest_month)
        except ValueError as err:
            print(f"[Error] {err}")
            return

        normalized_month = str(target_period)
        print(f"Opening visual dashboard for {normalized_month}...")
        method_used, saved_path = view_dashboard(df, budgets=budgets, month=target_period)
        if saved_path:
            print(f"[Success] Dashboard for {normalized_month} opened via {method_used} ({saved_path}).")
        else:
            print(f"[Success] Dashboard for {normalized_month} displayed via {method_used}.")

    def action_save_dashboard(self) -> None:
        """Menu 13: Export high-resolution financial dashboard as PNG."""
        print("\n" + "=" * 50)
        print("       EXPORT FINANCIAL DASHBOARD (PNG)")
        print("=" * 50)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available. Please add or import data first.")
            return

        df = load_df(records)
        budgets = load_budgets(self.budget_path)

        latest_month = str(df["month"].max()) if not df.empty else datetime.now().strftime("%Y-%m")
        month_raw = prompt_input(
            f"Enter month to export (YYYY-MM or MM-YYYY) [Press Enter for latest: {latest_month}]: ",
            allow_empty=True,
            default=latest_month,
        )

        try:
            target_period = parse_month(month_raw, default=latest_month)
        except ValueError as err:
            print(f"[Error] {err}")
            return

        normalized_month = str(target_period)
        out_path = save_dashboard(df, budgets=budgets, month=target_period)
        print(f"[Success] Dashboard for {normalized_month} saved successfully: {out_path}")

    def action_manage_goals(self) -> None:
        """Menu 14: View, add, or delete savings goals."""
        print("\n" + "=" * 50)
        print("                 SAVINGS GOALS")
        print("=" * 50)

        goals = list_goals(self.goals_path)
        records = load_transactions(self.data_path)
        df = load_df(records) if records else pd.DataFrame()

        if not goals:
            print("No savings goals configured yet.")
        else:
            print(f"\nActive Goals ({len(goals)}):")
            header = f"{'Goal':<18} {'Target':>14} {'Saved':>14} {'Remaining':>14} {'% Done':>8} {'Months':>7} {'Req/Mo':>14} {'Status':<10}"
            print("-" * len(header))
            print(header)
            print("-" * len(header))
            for g in goals:
                prog = goal_progress(df, g)
                name_str = g["name"][:16]
                tgt_str = format_inr(prog["target_amount"])
                saved_str = format_inr(prog["amount_saved"])
                rem_str = format_inr(prog["amount_remaining"])
                pct_str = f"{prog['percent_done']:.1f}%"
                m_left = str(prog["months_left"])
                req_str = format_inr(prog["required_monthly_saving"])
                st_str = prog["status"]
                print(f"{name_str:<18} {tgt_str:>14} {saved_str:>14} {rem_str:>14} {pct_str:>8} {m_left:>7} {req_str:>14} {st_str:<10}")
            print("-" * len(header))

        print("\nOptions:")
        print(" 1 Add Goal")
        print(" 2 Delete Goal")
        print(" 0 Back to Menu")
        sub_choice = prompt_input("Enter choice (0-2): ", allow_empty=True, default="0")

        if sub_choice == "1":
            g_name = prompt_input("Enter Goal Name (e.g. Emergency Fund, Laptop): ")
            while True:
                amt_raw = prompt_input("Enter Target Amount (e.g. 50000, ₹1,00,000): ")
                try:
                    amt = parse_amount(amt_raw)
                    if amt <= 0:
                        print("Target amount must be greater than zero.")
                        continue
                    break
                except ValueError as err:
                    print(f"Invalid amount: {err}")

            today_str = datetime.now().strftime("%d-%m-%Y")
            dl = prompt_input(
                "Enter Target Deadline (DD-MM-YYYY): ",
                validator=validate_date,
                error_msg="Invalid date format. Must be DD-MM-YYYY in future.",
            )
            try:
                added = add_goal(g_name, amt, dl, path=self.goals_path, created_at=today_str)
                print(f"[Success] Goal '{added['name']}' of {format_inr(added['target_amount'])} added successfully (Deadline: {added['deadline']}).")
            except Exception as err:
                print(f"[Error] Failed to add goal: {err}")

        elif sub_choice == "2":
            if not goals:
                print("No goals to delete.")
                return
            g_del = prompt_input("Enter exact name of Goal to delete: ")
            deleted = delete_goal(g_del, path=self.goals_path)
            if deleted:
                print(f"[Success] Goal '{g_del}' deleted successfully.")
            else:
                print(f"Goal '{g_del}' not found.")

    def action_health_score(self) -> None:
        """Menu 15: Calculate and display comprehensive Financial Health Score (0-100)."""
        print("\n" + "=" * 50)
        print("            FINANCIAL HEALTH SCORE")
        print("=" * 50)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available. Please add or import data first.")
            return

        df = load_df(records)
        budgets = load_budgets(self.budget_path)

        latest_month = str(df["month"].max()) if not df.empty else datetime.now().strftime("%Y-%m")
        month_raw = prompt_input(
            f"Enter month to evaluate (YYYY-MM or MM-YYYY) [Press Enter for latest: {latest_month}]: ",
            allow_empty=True,
            default=latest_month,
        )

        try:
            target_period = parse_month(month_raw, default=latest_month)
        except ValueError as err:
            print(f"[Error] {err}")
            return

        hs = health_score(df, budgets, month=target_period)
        score = hs.get("score")
        if score is None:
            print(f"Insufficient data for month {target_period} to calculate Health Score.")
            return

        band = hs.get("band", "N/A")
        bk = hs.get("breakdown", {})
        sr = bk.get("savings_rate", {})
        ba = bk.get("budget_adherence", {})
        st = bk.get("spending_trend", {})
        sc = bk.get("consistency", {})
        tips = hs.get("tips", [])

        print("\n" + "-" * 50)
        print(f"Overall Financial Health Score: {score:.1f} / 100 ({band})")
        print("-" * 50)
        print("Score Breakdown:")
        print(f"  • Savings Rate:         {sr.get('points', 0):>4.1f} / 40.0 pts  ({sr.get('value', 0):.1f}% savings rate)")
        print(f"  • Budget Adherence:     {ba.get('points', 0):>4.1f} / 30.0 pts  ({ba.get('on_track', 0)} of {ba.get('total', 0)} budgeted categories OK)")
        print(f"  • Spending Trajectory:  {st.get('points', 0):>4.1f} / 15.0 pts  ({st.get('trend', 'Stable')} trend)")
        print(f"  • Expense Consistency:  {sc.get('points', 0):>4.1f} / 15.0 pts  (CV: {sc.get('cv', 0):.2f})")
        print("-" * 50)
        print("Key Data-Driven Recommendations:")
        for idx, tip in enumerate(tips, start=1):
            print(f"  {idx}. {tip}")
        print("=" * 50)

    def action_generate_pdf_report(self) -> None:
        """Menu 16: Generate comprehensive 2-page PDF financial report."""
        print("\n" + "=" * 50)
        print("        GENERATE PDF FINANCIAL REPORT")
        print("=" * 50)

        records = load_transactions(self.data_path)
        if not records:
            print("No transactions available. Please add or import data first.")
            return

        df = load_df(records)
        budgets = load_budgets(self.budget_path)
        goals = list_goals(self.goals_path)

        latest_month = str(df["month"].max()) if not df.empty else datetime.now().strftime("%Y-%m")
        month_raw = prompt_input(
            f"Enter month to report (YYYY-MM or MM-YYYY) [Press Enter for latest: {latest_month}]: ",
            allow_empty=True,
            default=latest_month,
        )

        try:
            target_period = parse_month(month_raw, default=latest_month)
        except ValueError as err:
            print(f"[Error] {err}")
            return

        print(f"Generating 2-page PDF report for {target_period}...")
        try:
            pdf_path = build_pdf_report(
                df,
                budgets=budgets,
                goals=goals,
                month=target_period,
            )
            print(f"[Success] PDF Report generated successfully: {pdf_path}")
            if os.name == "nt" and hasattr(os, "startfile"):
                os.startfile(str(pdf_path))
                print("Report opened with system default PDF viewer.")
            else:
                webbrowser.open(pdf_path.as_uri())
                print("Report opened with default browser.")
        except Exception as err:
            print(f"[Error] Failed to generate PDF report: {err}")


# =============================================================================
# MAIN CLI LOOP
# =============================================================================

def run_menu(data_path: Optional[Union[str, Path]] = None) -> None:
    """Run the primary interactive CLI loop."""
    if data_path is None:
        data_file = DEFAULT_DATA_PATH
    else:
        p = Path(data_path)
        data_file = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()

    cli = FinanceCLI(data_file)

    while True:
        print("\n" + "=" * 50)
        print("     Smart Personal Finance Manager (Phase 5)")
        print("=" * 50)
        print(" 1 Add Transaction")
        print(" 2 View Transactions (Paginated, Sorted)")
        print(" 3 Edit Transaction")
        print(" 4 Delete Transaction")
        print(" 5 Import CSV")
        print(" 6 Export CSV")
        print(" 7 Search Transactions")
        print(" 8 Monthly Financial Report")
        print(" 9 Category Expenditure Report")
        print(" 10 Set / View Budgets")
        print(" 11 Budget vs Actual")
        print(" 12 View Dashboard")
        print(" 13 Save Dashboard PNG")
        print(" 14 Savings Goals")
        print(" 15 Financial Health Score")
        print(" 16 Generate PDF Report")
        print(" 0 Exit")
        print("=" * 50)

        try:
            choice = input("Enter choice (0-16): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! Have a great financial journey.")
            break

        try:
            if choice == "1":
                cli.action_add()
            elif choice == "2":
                cli.action_view()
            elif choice == "3":
                cli.action_edit()
            elif choice == "4":
                cli.action_delete()
            elif choice == "5":
                cli.action_import()
            elif choice == "6":
                cli.action_export()
            elif choice == "7":
                cli.action_search()
            elif choice == "8":
                cli.action_monthly_report()
            elif choice == "9":
                cli.action_category_report()
            elif choice == "10":
                cli.action_manage_budgets()
            elif choice == "11":
                cli.action_budget_vs_actual()
            elif choice == "12":
                cli.action_view_dashboard()
            elif choice == "13":
                cli.action_save_dashboard()
            elif choice == "14":
                cli.action_manage_goals()
            elif choice == "15":
                cli.action_health_score()
            elif choice == "16":
                cli.action_generate_pdf_report()
            elif choice == "0":
                print("\nGoodbye! Have a great financial journey.")
                break
            else:
                print("Invalid selection. Please choose an option from 0 to 16.")
        except StorageError as err:
            print(f"\n[Storage Error] {err}")
        except (KeyboardInterrupt, EOFError):
            pass


def main() -> None:
    """Entry point for command line execution."""
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    run_menu(data_path)


if __name__ == "__main__":
    main()
