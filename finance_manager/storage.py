"""
Data storage and persistence layer for Smart Personal Finance Manager.

This module provides persistent storage operations using Python's standard `csv`
module (no pandas dependency). Features include:
- Atomic file writing (write to temp file in same folder, then os.replace)
- Rolling backup (<path>.bak) created before file replacement
- UTF-8 with BOM (utf-8-sig) encoding for seamless Excel compatibility
- Full CRUD operations: load, save, add, edit, and delete transactions
- Malformed row tracking: skipped rows logged to <csv path>.skipped.csv
- Error isolation: raises StorageError on read failures (never silently returns [])
- CSV bulk import with deduplication against store snapshot and error reporting
- CSV filtered export by month and year (skipping malformed dates when filtered)
"""

import csv
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any, Dict, List, Optional, Set, Tuple, Union

BASE_DIR = Path(__file__).resolve().parent

try:
    from finance_utils import (
        CATEGORIES,
        build_record,
        find_by_id,
        next_id,
    )
    from validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )
except ImportError:
    from finance_manager.finance_utils import (
        CATEGORIES,
        build_record,
        find_by_id,
        next_id,
    )
    from finance_manager.validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )


class StorageError(Exception):
    """Raised when an I/O, decoding, or filesystem error occurs during storage operations."""
    pass


# Field names expected in transactions CSV files
FIELDS: List[str] = [
    "id",
    "date",
    "type",
    "amount",
    "category",
    "payment_mode",
    "description",
]

_PAYMENT_MODE_STANDARDIZATION: Dict[str, str] = {
    "cash": "Cash",
    "upi": "UPI",
    "card": "Card",
    "netbanking": "NetBanking",
}


def load_transactions(path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Load transaction records from persistent CSV storage.

    Returns an empty list if the file is missing. Any other read failure
    (e.g. PermissionError, UnicodeDecodeError, OSError) raises StorageError.
    Malformed rows are skipped and appended to <csv path>.skipped.csv,
    with a single summary line printed to stderr.

    Args:
        path: Path to the CSV storage file.

    Returns:
        List of valid transaction records.

    Raises:
        StorageError: If reading the file fails due to permission, decoding, or I/O error.
    """
    p = Path(path)
    filepath = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()
    if not filepath.exists():
        return []

    records: List[Dict[str, Any]] = []
    skipped_rows: List[Tuple[Dict[str, str], str]] = []
    fieldnames: List[str] = []

    try:
        with open(filepath, mode="r", encoding="utf-8-sig", newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            if not reader.fieldnames:
                return []
            fieldnames = list(reader.fieldnames)

            for row_num, row in enumerate(reader, start=2):  # line 1 is header
                try:
                    # 1. Check required columns exist
                    if not all(
                        k in row
                        for k in (
                            "id",
                            "date",
                            "type",
                            "amount",
                            "category",
                            "payment_mode",
                            "description",
                        )
                    ):
                        skipped_rows.append((dict(row), "Missing required columns"))
                        continue

                    # 2. Parse ID
                    try:
                        rec_id = int(row["id"].strip())
                    except (ValueError, TypeError):
                        skipped_rows.append((dict(row), f"Invalid ID '{row.get('id')}'"))
                        continue

                    # 3. Validate Date
                    date_val = row["date"].strip()
                    if not validate_date(date_val):
                        skipped_rows.append((dict(row), f"Invalid date '{date_val}'"))
                        continue

                    # 4. Validate Amount & check finite
                    amount_raw = row["amount"].strip()
                    try:
                        amount_val = float(amount_raw)
                    except (ValueError, TypeError):
                        skipped_rows.append((dict(row), f"Non-numeric amount '{amount_raw}'"))
                        continue

                    if not math.isfinite(amount_val) or amount_val <= 0.0:
                        skipped_rows.append((dict(row), f"Non-finite or non-positive amount '{amount_raw}'"))
                        continue

                    # 5. Validate Type
                    type_val = row["type"].strip().capitalize()
                    if type_val not in ("Income", "Expense"):
                        skipped_rows.append((dict(row), f"Invalid type '{type_val}'"))
                        continue

                    # 6. Validate Payment Mode
                    mode_val = row["payment_mode"].strip()
                    if not validate_payment_mode(mode_val):
                        skipped_rows.append((dict(row), f"Invalid payment mode '{mode_val}'"))
                        continue
                    clean_mode = _PAYMENT_MODE_STANDARDIZATION.get(
                        mode_val.lower(), mode_val
                    )

                    category_val = row["category"].strip() or "Uncategorized"
                    description_val = row["description"].strip()

                    records.append(
                        {
                            "id": rec_id,
                            "date": date_val,
                            "type": type_val,
                            "amount": round(amount_val, 2),
                            "category": category_val,
                            "payment_mode": clean_mode,
                            "description": description_val,
                        }
                    )
                except Exception as row_err:
                    skipped_rows.append((dict(row), f"Row parse error: {row_err}"))
                    continue

    except FileNotFoundError:
        return []
    except Exception as err:
        raise StorageError(f"Failed to read transactions from '{filepath}': {err}") from err

    # Log skipped malformed rows if any occurred
    if skipped_rows:
        skipped_path = Path(f"{filepath}.skipped.csv")
        try:
            write_header = not skipped_path.exists() or skipped_path.stat().st_size == 0
            cols = (fieldnames if fieldnames else list(FIELDS)) + ["reason"]
            with open(skipped_path, mode="a", encoding="utf-8-sig", newline="") as sf:
                writer = csv.writer(sf)
                if write_header:
                    writer.writerow(cols)
                for raw_dict, reason in skipped_rows:
                    row_data = [raw_dict.get(c, "") for c in (fieldnames if fieldnames else FIELDS)] + [reason]
                    writer.writerow(row_data)
        except Exception as log_err:
            print(f"[Warning] Failed to write skipped rows to '{skipped_path}': {log_err}", file=sys.stderr)

        print(
            f"[Warning] Skipped {len(skipped_rows)} malformed row(s) (logged to '{skipped_path.name}').",
            file=sys.stderr,
        )

    return records


def save_transactions(path: Union[str, Path], records: List[Dict[str, Any]]) -> None:
    """
    Save transaction records to persistent storage using an ATOMIC write.

    Before replacing the destination, creates a rolling backup (<path>.bak)
    if the destination file already exists. Leaves no temporary files behind.

    Args:
        path: Destination CSV file path.
        records: List of transaction records to persist.
    """
    p = Path(path)
    dest_path = p.resolve() if p.is_absolute() else (BASE_DIR / p).resolve()
    parent_dir = dest_path.parent
    parent_dir.mkdir(parents=True, exist_ok=True)

    temp_path: Optional[Path] = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=parent_dir,
            delete=False,
            encoding="utf-8-sig",
            newline="",
        ) as temp_file:
            temp_path = Path(temp_file.name)
            writer = csv.DictWriter(temp_file, fieldnames=FIELDS)
            writer.writeheader()

            for rec in records:
                amt = float(rec.get("amount", 0.0))
                amt_str = f"{amt:.2f}".rstrip("0").rstrip(".") if amt == int(amt) else f"{amt:.2f}"
                writer.writerow(
                    {
                        "id": int(rec["id"]),
                        "date": str(rec["date"]).strip(),
                        "type": str(rec["type"]).strip(),
                        "amount": amt_str,
                        "category": str(rec["category"]).strip(),
                        "payment_mode": str(rec["payment_mode"]).strip(),
                        "description": str(rec["description"]).strip(),
                    }
                )

            temp_file.flush()
            os.fsync(temp_file.fileno())

        # Rolling backup if destination exists
        if dest_path.exists():
            bak_path = Path(f"{dest_path}.bak")
            shutil.copy2(dest_path, bak_path)

        # Atomic replacement
        os.replace(temp_path, dest_path)
        temp_path = None

    finally:
        # Clean up temp file if replacement did not complete
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def add_transaction(path: Union[str, Path], record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Add a new transaction to persistent storage and return the added record.

    If record['id'] is missing or 0, auto-assigns next_id(existing_records).

    Args:
        path: Path to the CSV storage file.
        record: Transaction dictionary.

    Returns:
        The newly added transaction record with assigned ID.
    """
    records = load_transactions(path)
    new_record = dict(record)

    if not new_record.get("id"):
        new_record["id"] = next_id(records)
    else:
        new_record["id"] = int(new_record["id"])

    new_record["amount"] = round(float(new_record["amount"]), 2)
    records.append(new_record)
    save_transactions(path, records)
    return new_record


def edit_transaction(
    path: Union[str, Path], id: int, **changes: Any
) -> Dict[str, Any]:
    """
    Edit an existing transaction in persistent storage.

    Re-validates only the fields that were changed. If category changes to or from
    "Income" and no explicit type was passed, automatically updates type to
    Income or Expense accordingly.

    Record IDs are monotonically increasing and are never re-indexed.

    Args:
        path: Path to the CSV storage file.
        id: Integer ID of the transaction to edit.
        **changes: Keyword arguments representing field updates.

    Returns:
        The updated transaction record.

    Raises:
        ValueError: If record is not found or updated field fails validation.
    """
    records = load_transactions(path)
    target = find_by_id(records, id)

    if not target:
        raise ValueError(f"Transaction with ID {id} not found.")

    old_cat = target["category"]

    # Re-validate changed fields
    if "date" in changes:
        new_date = str(changes["date"]).strip()
        if not validate_date(new_date):
            raise ValueError(
                f"Invalid date: '{new_date}'. Must be DD-MM-YYYY between 1900-2100."
            )
        target["date"] = new_date

    if "amount" in changes:
        new_amt_str = str(changes["amount"]).strip()
        parsed_amt = parse_amount(new_amt_str)
        target["amount"] = round(parsed_amt, 2)

    if "description" in changes:
        new_desc = str(changes["description"]).strip()
        if not new_desc:
            raise ValueError("Description cannot be empty.")
        target["description"] = new_desc

    if "payment_mode" in changes:
        new_mode = str(changes["payment_mode"]).strip()
        if not validate_payment_mode(new_mode):
            raise ValueError(
                f"Invalid payment mode: '{new_mode}'. Allowed: Cash, UPI, Card, NetBanking."
            )
        target["payment_mode"] = _PAYMENT_MODE_STANDARDIZATION.get(
            new_mode.lower(), new_mode
        )

    if "category" in changes:
        new_cat = str(changes["category"]).strip()
        matched_cat = next((c for c in CATEGORIES if c.lower() == new_cat.lower()), None)
        if not matched_cat:
            raise ValueError(
                f"Invalid category: '{new_cat}'. Allowed: {', '.join(CATEGORIES)}."
            )
        target["category"] = matched_cat

        # If category changes to or from "Income" and no explicit type was passed, adjust type
        if "type" not in changes and "type_" not in changes:
            if matched_cat == "Income" and old_cat != "Income":
                target["type"] = "Income"
            elif old_cat == "Income" and matched_cat != "Income":
                target["type"] = "Expense"

    if "type" in changes or "type_" in changes:
        cand_type = str(changes.get("type", changes.get("type_"))).strip().capitalize()
        if cand_type not in ("Income", "Expense"):
            raise ValueError(
                f"Invalid transaction type: '{cand_type}'. Must be 'Income' or 'Expense'."
            )
        target["type"] = cand_type

    save_transactions(path, records)
    return target


def delete_transaction(path: Union[str, Path], id: int) -> Dict[str, Any]:
    """
    Delete a transaction from persistent storage by ID.

    Record IDs are monotonically increasing and are never re-indexed after deletions.

    Args:
        path: Path to the CSV storage file.
        id: Integer ID of the transaction to delete.

    Returns:
        The deleted transaction record.

    Raises:
        ValueError: If transaction with given ID does not exist.
    """
    records = load_transactions(path)
    target = find_by_id(records, id)

    if not target:
        raise ValueError(f"Transaction with ID {id} not found.")

    records = [r for r in records if r["id"] != int(id)]
    save_transactions(path, records)
    return target


def import_csv(
    src_path: Union[str, Path], dest_path: Union[str, Path]
) -> Dict[str, Any]:
    """
    Import transactions from an external CSV file into persistent storage.

    Deduplicates ONLY against the store snapshot taken before the import,
    not within the same file (same-day identical rows in the import file both import).
    Importing the same file a second time imports 0 records.

    Features:
    - Accepts files with or without an 'id' column.
    - Accepts currency formatting (₹, commas, 'Rs.') in amounts.
    - Re-assigns fresh sequential IDs starting from max ID + 1.
    - Auto-categorizes if the category field is empty or missing.
    - Infers type if missing.

    Args:
        src_path: Source CSV file path to import.
        dest_path: Target persistent storage CSV path.

    Returns:
        Summary dictionary:
        {
            "imported": int,
            "duplicates": int,
            "rejected": List[Tuple[int, str]]
        }
    """
    source = Path(src_path)
    if not source.exists():
        raise FileNotFoundError(f"Source import file '{source}' does not exist.")

    # Snapshot of existing store taken strictly before import
    existing_records = load_transactions(dest_path)
    current_next_id = next_id(existing_records)

    store_snapshot_fingerprints: Set[Tuple[str, float, str, str]] = {
        (
            r["date"].strip(),
            round(float(r["amount"]), 2),
            r["description"].strip().lower(),
            r["payment_mode"].strip().lower(),
        )
        for r in existing_records
    }

    imported_count = 0
    duplicate_count = 0
    rejected: List[Tuple[int, str]] = []
    new_records: List[Dict[str, Any]] = []

    with open(source, mode="r", encoding="utf-8-sig", newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        if not reader.fieldnames:
            return {"imported": 0, "duplicates": 0, "rejected": [(1, "Empty CSV file")]}

        headers = {col.strip().lower(): col for col in reader.fieldnames if col}

        for row_no, row in enumerate(reader, start=2):
            try:
                def get_val(name: str) -> str:
                    actual_col = headers.get(name.lower())
                    return row[actual_col].strip() if actual_col and row.get(actual_col) else ""

                date_val = get_val("date")
                amount_val = get_val("amount")
                desc_val = get_val("description")
                mode_val = get_val("payment_mode") or get_val("mode") or get_val("payment")
                cat_val = get_val("category") or None
                type_val = get_val("type") or None

                if not date_val:
                    rejected.append((row_no, "Missing date"))
                    continue
                if not amount_val:
                    rejected.append((row_no, "Missing amount"))
                    continue
                if not desc_val:
                    rejected.append((row_no, "Missing description"))
                    continue
                if not mode_val:
                    rejected.append((row_no, "Missing payment mode"))
                    continue

                record = build_record(
                    date=date_val,
                    amount=amount_val,
                    description=desc_val,
                    payment_mode=mode_val,
                    category=cat_val,
                    type_=type_val,
                )

                fingerprint = (
                    record["date"],
                    round(record["amount"], 2),
                    record["description"].lower(),
                    record["payment_mode"].lower(),
                )

                # Deduplicate ONLY against store snapshot taken before import
                if fingerprint in store_snapshot_fingerprints:
                    duplicate_count += 1
                    continue

                # Assign fresh unique ID
                record["id"] = current_next_id
                current_next_id += 1

                new_records.append(record)
                imported_count += 1

            except ValueError as err:
                rejected.append((row_no, str(err)))
            except Exception as err:
                rejected.append((row_no, f"Unexpected error: {err}"))

    if new_records:
        all_records = existing_records + new_records
        save_transactions(dest_path, all_records)

    return {
        "imported": imported_count,
        "duplicates": duplicate_count,
        "rejected": rejected,
    }


def export_csv(
    dest_path: Union[str, Path],
    records: List[Dict[str, Any]],
    month: Optional[Union[int, str]] = None,
    year: Optional[Union[int, str]] = None,
) -> int:
    """
    Export transaction records to a CSV file, optionally filtered by month and/or year.

    When a month/year filter is active, any records with malformed dates are skipped.

    Args:
        dest_path: Destination CSV file path.
        records: List of records to export.
        month: Optional integer (1-12) or string ("01"-"12") filter.
        year: Optional 4-digit integer or string filter (e.g. 2024).

    Returns:
        The total count of exported records.
    """
    filtered: List[Dict[str, Any]] = []

    target_month = int(month) if month is not None and str(month).strip() else None
    target_year = int(year) if year is not None and str(year).strip() else None
    has_filter = (target_month is not None) or (target_year is not None)

    for r in records:
        date_str = str(r.get("date", "")).strip()

        if has_filter:
            # Skip malformed dates when a filter is applied
            if len(date_str) != 10 or date_str[2] != "-" or date_str[5] != "-":
                continue
            try:
                rec_month = int(date_str[3:5])
                rec_year = int(date_str[6:10])
            except ValueError:
                continue

            if target_month is not None and rec_month != target_month:
                continue
            if target_year is not None and rec_year != target_year:
                continue

        filtered.append(r)

    save_transactions(dest_path, filtered)
    return len(filtered)
