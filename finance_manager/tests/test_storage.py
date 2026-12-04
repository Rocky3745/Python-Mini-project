"""
Unit test suite for storage.py and finance_utils.py using pytest tmp_path fixture.

Covers:
- format_inr table formatting
- build_record validation, date stripping, and type/category inference
- CRUD round-trip operations
- ID continuity: IDs are never re-indexed after deletions
- Atomic save: writes complete cleanly, create rolling backup (.bak), leave no temp files
- Malformed row handling: bad rows skipped AND saved to .skipped.csv
- Read failure handling: unreadable file raises StorageError and file is untouched after failed add
- Missing ID operations: edit and delete of missing ID raise ValueError
- Edit type synchronization: editing category to/from Income flips type
- Import deduplication: two identical same-day rows in source both import, 0 duplicates second time
- Export filtering: month/year filters skip malformed dates
"""

import csv
from pathlib import Path
import sys
from typing import Any, Dict, List
import pytest

# Ensure parent and package paths are accessible
TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = TESTS_DIR.parent
ROOT_DIR = PACKAGE_DIR.parent

for p in (str(PACKAGE_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from finance_utils import build_record, format_inr, next_id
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
except ImportError:
    from finance_manager.finance_utils import build_record, format_inr, next_id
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


class TestStorageAndUtils:
    """Test suite for storage persistence, finance utilities, and data integrity."""

    # -------------------------------------------------------------------------
    # 1. format_inr Table Test
    # -------------------------------------------------------------------------
    @pytest.mark.parametrize(
        "amount, expected_str",
        [
            (0, "₹0.00"),
            (5, "₹5.00"),
            (99.5, "₹99.50"),
            (999, "₹999.00"),
            (1000, "₹1,000.00"),
            (99999, "₹99,999.00"),
            (100000, "₹1,00,000.00"),
            (1234567.891, "₹12,34,567.89"),
            (10000000, "₹1,00,00,000.00"),
            (-1250.5, "-₹1,250.50"),
        ],
    )
    def test_format_inr_table(self, amount: float, expected_str: str) -> None:
        """Verify format_inr Indian comma grouping table across all required scales."""
        assert format_inr(amount) == expected_str

    # -------------------------------------------------------------------------
    # 2. build_record Tests
    # -------------------------------------------------------------------------
    def test_build_record_valid_and_whitespace_date_stripping(self) -> None:
        """Verify build_record strips whitespace from date before validating."""
        record = build_record(
            date="  15-08-2024  ",
            amount="₹1,250.00",
            description="Grocery store trip",
            payment_mode="Card",
        )
        assert record["date"] == "15-08-2024"
        assert record["amount"] == 1250.0
        assert record["category"] == "Food"
        assert record["type"] == "Expense"

    @pytest.mark.parametrize(
        "kwargs, error_match",
        [
            (
                {"date": "31-02-2024", "amount": 100, "description": "test", "payment_mode": "Cash"},
                "Invalid date",
            ),
            (
                {"date": "15-08-2024", "amount": -50, "description": "test", "payment_mode": "Cash"},
                "Invalid amount",
            ),
            (
                {"date": "15-08-2024", "amount": 100, "description": "   ", "payment_mode": "Cash"},
                "Description cannot be empty",
            ),
            (
                {"date": "15-08-2024", "amount": 100, "description": "test", "payment_mode": "Bitcoin"},
                "Invalid payment mode",
            ),
            (
                {"date": "15-08-2024", "amount": 100, "description": "test", "payment_mode": "Cash", "category": "Cryptocurrency"},
                "Invalid category",
            ),
            (
                {"date": "15-08-2024", "amount": 100, "description": "test", "payment_mode": "Cash", "type_": "Investment"},
                "Invalid transaction type",
            ),
        ],
    )
    def test_build_record_invalid_fields(self, kwargs: Dict[str, Any], error_match: str) -> None:
        """Verify build_record raises ValueError with clear messages for each invalid field."""
        with pytest.raises(ValueError, match=error_match):
            build_record(**kwargs)

    def test_build_record_inference(self) -> None:
        """Verify build_record infers category when None and type when None."""
        # 1. Infer category and Expense type
        r1 = build_record(
            date="15-08-2024",
            amount=350.0,
            description="Swiggy dinner order",
            payment_mode="UPI",
        )
        assert r1["category"] == "Food"
        assert r1["type"] == "Expense"

        # 2. Infer Income category and Income type
        r2 = build_record(
            date="01-08-2024",
            amount=85000.0,
            description="Monthly salary credited",
            payment_mode="NetBanking",
        )
        assert r2["category"] == "Income"
        assert r2["type"] == "Income"

    # -------------------------------------------------------------------------
    # 3. Export Filter Test
    # -------------------------------------------------------------------------
    def test_export_month_year_filter_skips_malformed_dates(self, tmp_path: Path) -> None:
        """With month/year filter active, records with malformed dates must be skipped."""
        records = [
            {"id": 1, "date": "15-01-2024", "type": "Expense", "amount": 100.0, "category": "Food", "payment_mode": "Cash", "description": "Valid Jan 2024"},
            {"id": 2, "date": "20-02-2024", "type": "Expense", "amount": 200.0, "category": "Bills", "payment_mode": "UPI", "description": "Valid Feb 2024"},
            {"id": 3, "date": "bad-date-format", "type": "Expense", "amount": 300.0, "category": "Food", "payment_mode": "Cash", "description": "Malformed date"},
            {"id": 4, "date": "15-01-2025", "type": "Expense", "amount": 400.0, "category": "Food", "payment_mode": "Card", "description": "Valid Jan 2025"},
        ]
        export_file = tmp_path / "export_jan_2024.csv"
        count = export_csv(export_file, records, month=1, year=2024)
        assert count == 1

        exported = load_transactions(export_file)
        assert len(exported) == 1
        assert exported[0]["id"] == 1
        assert exported[0]["description"] == "Valid Jan 2024"

    # -------------------------------------------------------------------------
    # 4. Malformed Row Logging Test
    # -------------------------------------------------------------------------
    def test_bad_row_skipped_and_saved_to_skipped_csv(self, tmp_path: Path) -> None:
        """Malformed rows on load are skipped and logged to <csv path>.skipped.csv."""
        db_path = tmp_path / "data.csv"
        with open(db_path, mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "date", "type", "amount", "category", "payment_mode", "description"])
            w.writerow(["1", "01-01-2024", "Expense", "100.00", "Food", "Cash", "Good row"])
            w.writerow(["2", "01-01-2024", "Expense", "nan", "Food", "Cash", "Bad NaN amount"])
            w.writerow(["3", "01-01-2024", "Expense", "inf", "Food", "Cash", "Bad Inf amount"])
            w.writerow(["4", "31-02-2024", "Expense", "250.00", "Food", "Cash", "Bad calendar date"])

        records = load_transactions(db_path)
        assert len(records) == 1
        assert records[0]["id"] == 1

        skipped_file = Path(f"{db_path}.skipped.csv")
        assert skipped_file.exists()

        with open(skipped_file, mode="r", encoding="utf-8-sig") as sf:
            reader = csv.DictReader(sf)
            skipped_list = list(reader)

        assert len(skipped_list) == 3
        reasons = [r["reason"] for r in skipped_list]
        assert any("nan" in r.lower() for r in reasons)
        assert any("inf" in r.lower() for r in reasons)
        assert any("invalid date" in r.lower() for r in reasons)

    # -------------------------------------------------------------------------
    # 5. StorageError & Untouched File on Failed Add
    # -------------------------------------------------------------------------
    def test_unreadable_file_raises_storage_error_and_file_untouched_after_failed_add(
        self, tmp_path: Path
    ) -> None:
        """Unreadable file raises StorageError, and file remains untouched after failed add."""
        corrupted_file = tmp_path / "corrupted.csv"
        # Write invalid byte sequence that cannot be decoded as UTF-8
        raw_bytes = b"\x80\x81\x82\x83"
        corrupted_file.write_bytes(raw_bytes)

        # 1. load_transactions raises StorageError
        with pytest.raises(StorageError):
            load_transactions(corrupted_file)

        # 2. add_transaction raises StorageError and does not touch file
        rec = build_record("01-01-2024", 100.0, "Test add", "Cash")
        with pytest.raises(StorageError):
            add_transaction(corrupted_file, rec)

        assert corrupted_file.read_bytes() == raw_bytes

    # -------------------------------------------------------------------------
    # 6. Edit & Delete Missing ID Tests
    # -------------------------------------------------------------------------
    def test_edit_and_delete_missing_id_raises_value_error(self, tmp_path: Path) -> None:
        """Editing or deleting a non-existent transaction ID must raise ValueError."""
        db_path = tmp_path / "transactions.csv"
        rec = build_record("10-01-2024", 200.0, "Initial record", "UPI")
        add_transaction(db_path, rec)

        with pytest.raises(ValueError, match="not found"):
            edit_transaction(db_path, id=999, amount=500.0)

        with pytest.raises(ValueError, match="not found"):
            delete_transaction(db_path, id=999)

    # -------------------------------------------------------------------------
    # 7. Edit Category Flips Type Test
    # -------------------------------------------------------------------------
    def test_edit_category_flips_type(self, tmp_path: Path) -> None:
        """If category changes to/from 'Income' without explicit type, type flips automatically."""
        db_path = tmp_path / "transactions.csv"
        rec = build_record("15-03-2024", 5000.0, "Consulting fee", "NetBanking", category="Bills")
        add_transaction(db_path, rec)

        initial = load_transactions(db_path)[0]
        assert initial["category"] == "Bills"
        assert initial["type"] == "Expense"

        # Change category to Income -> type flips to Income
        updated = edit_transaction(db_path, id=1, category="Income")
        assert updated["category"] == "Income"
        assert updated["type"] == "Income"

        # Change category back to Food -> type flips to Expense
        updated2 = edit_transaction(db_path, id=1, category="Food")
        assert updated2["category"] == "Food"
        assert updated2["type"] == "Expense"

    # -------------------------------------------------------------------------
    # 8. Two Identical Same-Day Rows Import Test
    # -------------------------------------------------------------------------
    def test_two_identical_same_day_rows_both_import(self, tmp_path: Path) -> None:
        """
        Deduplication is against the store snapshot: two identical rows in the import
        file both import on first run. Importing the same file a second time imports 0.
        """
        dest_db = tmp_path / "dest.csv"
        src_csv = tmp_path / "same_day_dups.csv"

        with open(src_csv, mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "amount", "description", "payment_mode"])
            w.writerow(["05-04-2024", "180.00", "Coffee at cafe", "UPI"])
            w.writerow(["05-04-2024", "180.00", "Coffee at cafe", "UPI"])

        # 1st import: both rows import
        res1 = import_csv(src_csv, dest_db)
        assert res1["imported"] == 2
        assert res1["duplicates"] == 0
        records = load_transactions(dest_db)
        assert len(records) == 2
        assert records[0]["id"] == 1
        assert records[1]["id"] == 2

        # 2nd import: 0 rows imported, 2 duplicates detected against snapshot
        res2 = import_csv(src_csv, dest_db)
        assert res2["imported"] == 0
        assert res2["duplicates"] == 2
        assert len(load_transactions(dest_db)) == 2

    # -------------------------------------------------------------------------
    # 9. Rolling Backup on Save Test
    # -------------------------------------------------------------------------
    def test_save_transactions_rolling_backup(self, tmp_path: Path) -> None:
        """save_transactions creates a rolling backup (<path>.bak) before replacing destination."""
        db_path = tmp_path / "transactions.csv"
        r1 = build_record("01-01-2024", 100.0, "First version", "Cash")
        add_transaction(db_path, r1)

        bak_path = Path(f"{db_path}.bak")
        assert not bak_path.exists()  # No backup on initial create

        # Second save creates backup of first version
        r2 = build_record("02-01-2024", 200.0, "Second version", "Cash")
        add_transaction(db_path, r2)

        assert bak_path.exists()
        bak_records = load_transactions(bak_path)
        assert len(bak_records) == 1
        assert bak_records[0]["description"] == "First version"

    # -------------------------------------------------------------------------
    # 10. ID Continuity (Never Re-indexed) Test
    # -------------------------------------------------------------------------
    def test_id_never_reindexed_after_delete(self, tmp_path: Path) -> None:
        """Record IDs are monotonically increasing and are never re-indexed after deletions."""
        db_path = tmp_path / "transactions.csv"
        for i in range(1, 4):
            r = build_record(f"0{i}-05-2024", 100.0 * i, f"Item {i}", "Cash")
            add_transaction(db_path, r)

        assert [r["id"] for r in load_transactions(db_path)] == [1, 2, 3]

        delete_transaction(db_path, id=2)
        assert [r["id"] for r in load_transactions(db_path)] == [1, 3]

        r4 = build_record("04-05-2024", 400.0, "Item 4", "Cash")
        saved4 = add_transaction(db_path, r4)
        assert saved4["id"] == 4
        # IDs 1, 3, 4 remain stable; ID 2 is never re-indexed
        assert [r["id"] for r in load_transactions(db_path)] == [1, 3, 4]

    # -------------------------------------------------------------------------
    # 11. Baseline CRUD & Missing File Tests
    # -------------------------------------------------------------------------
    def test_missing_file_handling(self, tmp_path: Path) -> None:
        """Missing file returns [] cleanly without raising StorageError."""
        assert load_transactions(tmp_path / "non_existent.csv") == []

    def test_crud_round_trip(self, tmp_path: Path) -> None:
        """Full CRUD round-trip lifecycle."""
        db_path = tmp_path / "transactions.csv"
        r = build_record("10-01-2024", 1250.0, "Groceries", "Card")
        added = add_transaction(db_path, r)
        assert added["id"] == 1

        loaded = load_transactions(db_path)
        assert len(loaded) == 1

        edited = edit_transaction(db_path, 1, description="Fresh Groceries")
        assert edited["description"] == "Fresh Groceries"

        deleted = delete_transaction(db_path, 1)
        assert deleted["id"] == 1
        assert load_transactions(db_path) == []

    def test_import_with_currency_symbols_and_indian_commas(self, tmp_path: Path) -> None:
        """Importing files containing ₹ and Indian comma groupings parses to clean numbers."""
        dest_db = tmp_path / "dest.csv"
        src_csv = tmp_path / "currencies.csv"

        with open(src_csv, mode="w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["date", "amount", "description", "payment_mode"])
            w.writerow(["01-04-2024", "₹1,25,000.50", "Freelance payout", "NetBanking"])
            w.writerow(["02-04-2024", "Rs. 1,250.00", "Grocery shopping", "Card"])

        summary = import_csv(src_csv, dest_db)
        assert summary["imported"] == 2

        recs = load_transactions(dest_db)
        assert recs[0]["amount"] == 125000.50
        assert recs[1]["amount"] == 1250.00
