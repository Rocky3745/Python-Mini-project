"""
Financial utilities and calculation helpers for Smart Personal Finance Manager.

This module provides helper utilities for:
- Auto-incrementing record identifiers (next_id)
- Indian Rupee currency formatting with standard Indian numbering grouping (format_inr)
- Transaction record construction and validation (build_record)
- Record lookup by identifier (find_by_id)
- Standard category definitions (CATEGORIES)
"""

from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CUSTOM_KEYWORDS_PATH = (BASE_DIR / "data" / "custom_keywords.json").resolve()

try:
    from validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )
except ImportError:
    from finance_manager.validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
    )

# =============================================================================
# CONSTANTS
# =============================================================================

CATEGORIES: List[str] = [
    "Income",
    "Food",
    "Transport",
    "Shopping",
    "Bills",
    "Entertainment",
    "Health",
    "Education",
    "Uncategorized",
]

_PAYMENT_MODE_MAP: Dict[str, str] = {
    "cash": "Cash",
    "upi": "UPI",
    "card": "Card",
    "netbanking": "NetBanking",
}


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def next_id(records: List[Dict[str, Any]]) -> int:
    """
    Calculate the next available integer record ID (max ID + 1, or 1 if empty).

    Record IDs are monotonically increasing and are never re-indexed after deletions.

    Args:
        records: List of transaction dictionaries containing an 'id' integer key.

    Returns:
        The next unique integer identifier.
    """
    if not records:
        return 1
    max_id = max((int(r["id"]) for r in records if "id" in r and r["id"] is not None), default=0)
    return max_id + 1


def format_inr(x: Union[float, int]) -> str:
    """
    Format a numeric amount as an Indian Rupee currency string with Indian numbering grouping.

    Examples:
        >>> format_inr(0)
        '₹0.00'
        >>> format_inr(5)
        '₹5.00'
        >>> format_inr(99.5)
        '₹99.50'
        >>> format_inr(999)
        '₹999.00'
        >>> format_inr(1000)
        '₹1,000.00'
        >>> format_inr(99999)
        '₹99,999.00'
        >>> format_inr(100000)
        '₹1,00,000.00'
        >>> format_inr(1234567.891)
        '₹12,34,567.89'
        >>> format_inr(10000000)
        '₹1,00,00,000.00'
        >>> format_inr(-1250.5)
        '-₹1,250.50'

    Args:
        x: Numeric amount (float or int).

    Returns:
        Currency string formatted with Indian comma grouping.
    """
    val = float(x)
    is_negative = val < 0.0
    abs_val = abs(val)

    # Format to two fixed decimal places
    int_str, dec_str = f"{abs_val:.2f}".split(".")

    if len(int_str) <= 3:
        formatted_int = int_str
    else:
        last3 = int_str[-3:]
        prefix = int_str[:-3]
        groups: List[str] = []
        while prefix:
            groups.append(prefix[-2:])
            prefix = prefix[:-2]
        groups.reverse()
        formatted_int = ",".join(groups) + "," + last3

    result = f"₹{formatted_int}.{dec_str}"
    return f"-{result}" if is_negative else result


def build_record(
    date: str,
    amount: Union[float, int, str],
    description: str,
    payment_mode: str,
    category: Optional[str] = None,
    type_: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Construct and thoroughly validate a transaction record dictionary.

    Validates all attributes using `validators.py`. Strips the date string
    before validating. If category is None or empty, infers category using
    `auto_categorize`. If type_ is None, infers "Income" when category is "Income",
    else "Expense".

    Args:
        date: Transaction date in DD-MM-YYYY format (1900-2100).
        amount: Amount string or numeric value.
        description: Textual description of the transaction.
        payment_mode: Payment method (Cash, UPI, Card, NetBanking).
        category: Optional category name. If omitted, auto-categorized.
        type_: Optional transaction type ("Income" or "Expense"). If omitted, inferred.

    Returns:
        Validated transaction record dictionary:
        {
            "id": 0,
            "date": "DD-MM-YYYY",
            "type": "Income"|"Expense",
            "amount": float,
            "category": str,
            "payment_mode": str,
            "description": str
        }

    Raises:
        ValueError: If any field fails validation with a descriptive message.
    """
    # 1. Validate Date (strip before validating)
    if not isinstance(date, str):
        raise ValueError("Date must be a string.")
    clean_date = date.strip()
    if not validate_date(clean_date):
        raise ValueError(
            f"Invalid date: '{date}'. Must be a valid calendar date in DD-MM-YYYY format (1900-2100)."
        )

    # 2. Validate and Parse Amount
    amount_str = str(amount) if not isinstance(amount, str) else amount
    try:
        parsed_amount = parse_amount(amount_str)
    except ValueError as err:
        raise ValueError(f"Invalid amount '{amount}': {err}") from err

    # 3. Validate Description
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Description cannot be empty.")
    clean_description = description.strip()

    # 4. Validate Payment Mode
    if not isinstance(payment_mode, str) or not validate_payment_mode(payment_mode.strip()):
        raise ValueError(
            f"Invalid payment mode: '{payment_mode}'. Allowed modes: Cash, UPI, Card, NetBanking."
        )
    clean_mode = _PAYMENT_MODE_MAP.get(payment_mode.strip().lower(), payment_mode.strip())

    # 5. Validate or Infer Category
    if category is None or not str(category).strip():
        clean_category = categorize_transaction(clean_description)
    else:
        req_category = str(category).strip()
        matched_cat = next((c for c in CATEGORIES if c.lower() == req_category.lower()), None)
        if not matched_cat:
            raise ValueError(
                f"Invalid category: '{category}'. Allowed categories: {', '.join(CATEGORIES)}."
            )
        clean_category = matched_cat

    # 6. Validate or Infer Transaction Type
    if type_ is None or not str(type_).strip():
        clean_type = "Income" if clean_category == "Income" else "Expense"
    else:
        candidate_type = str(type_).strip().capitalize()
        if candidate_type not in ("Income", "Expense"):
            raise ValueError(
                f"Invalid transaction type: '{type_}'. Allowed types: 'Income' or 'Expense'."
            )
        clean_type = candidate_type

    return {
        "id": 0,
        "date": clean_date,
        "type": clean_type,
        "amount": parsed_amount,
        "category": clean_category,
        "payment_mode": clean_mode,
        "description": clean_description,
    }


def find_by_id(records: List[Dict[str, Any]], id: int) -> Optional[Dict[str, Any]]:
    """
    Search for a transaction record by its integer ID.

    Args:
        records: List of transaction records.
        id: Integer ID to find.

    Returns:
        The matching transaction dictionary, or None if not found.
    """
    target_id = int(id)
    for record in records:
        if record.get("id") == target_id:
            return record
    return None


def round_half_up(val: Union[float, int], decimals: int = 1) -> float:
    """
    Round a number using standard arithmetic rounding (half rounds up).

    Examples:
        >>> round_half_up(56.25, 1)
        56.3
        >>> round_half_up(56.24, 1)
        56.2
        >>> round_half_up(56.26, 1)
        56.3

    Args:
        val: Numeric value to round.
        decimals: Number of decimal places (default 1).

    Returns:
        Rounded float value.
    """
    f_val = float(val)
    if math.isnan(f_val) or math.isinf(f_val):
        return f_val
    d = Decimal(str(val))
    target = Decimal("10") ** -decimals
    return float(d.quantize(target, rounding=ROUND_HALF_UP))


def sort_records_by_date(records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sort transactions chronologically by parsed datetime object, then by integer ID.

    Guarantees:
    - Dates are parsed as datetime (DD-MM-YYYY) and sorted chronologically, never as strings.
    - If two records share the same date, ties are broken deterministically by integer id.
    - Records with unparseable dates are placed at the end.
    """
    def key_fn(r: Dict[str, Any]) -> Tuple[datetime, int]:
        d_str = str(r.get("date", "")).strip()
        try:
            dt = datetime.strptime(d_str, "%d-%m-%Y")
        except Exception:
            dt = datetime.max
        try:
            rec_id = int(r.get("id", 0))
        except (ValueError, TypeError):
            rec_id = 0
        return (dt, rec_id)

    return sorted(records, key=key_fn)


def load_custom_keywords(path: Optional[Union[str, Path]] = None) -> Dict[str, str]:
    """
    Load learned custom keyword mappings from JSON storage.

    Returns an empty dict if the file does not exist or is unparseable.
    """
    target_path = Path(path).resolve() if path else DEFAULT_CUSTOM_KEYWORDS_PATH
    if not target_path.exists() or not target_path.is_file():
        return {}
    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {str(k).strip().lower(): str(v).strip() for k, v in data.items()}
    except Exception:
        return {}


def save_custom_keywords(
    keywords: Dict[str, str], path: Optional[Union[str, Path]] = None
) -> None:
    """
    Persist learned custom keyword mappings to JSON storage atomically.
    """
    target_path = Path(path).resolve() if path else DEFAULT_CUSTOM_KEYWORDS_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target_path.parent,
            delete=False,
            encoding="utf-8",
        ) as tf:
            temp_path = Path(tf.name)
            json.dump(keywords, tf, indent=2)
            tf.flush()
            os.fsync(tf.fileno())
        os.replace(temp_path, target_path)
        temp_path = None
    finally:
        if temp_path and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def categorize_transaction(
    description: str, custom_keywords: Optional[Dict[str, str]] = None
) -> str:
    """
    Categorize a transaction description, prioritizing learned custom keywords before defaults.

    Args:
        description: Textual description of transaction.
        custom_keywords: Optional dictionary mapping keyword -> category.
            If None, loaded from DEFAULT_CUSTOM_KEYWORDS_PATH.

    Returns:
        Matched category string, or "Uncategorized".
    """
    if not description or not str(description).strip():
        return "Uncategorized"

    ck = custom_keywords if custom_keywords is not None else load_custom_keywords()
    desc_str = str(description).strip()

    # Check custom keywords first using regex word boundaries case-insensitively
    for kw, cat in ck.items():
        clean_kw = kw.strip()
        if not clean_kw:
            continue
        pattern = rf"\b{re.escape(clean_kw)}(?:s|es)?\b"
        if re.search(pattern, desc_str, re.IGNORECASE):
            matched_cat = next((c for c in CATEGORIES if c.lower() == cat.lower()), cat)
            return matched_cat

    # Fall back to standard auto_categorize
    return auto_categorize(desc_str)


