"""
Input validation module for Smart Personal Finance Manager.

This module provides data validation and parsing functions built using Python's
built-in `re` and `datetime` standard library modules.

Functions:
    - validate_date(s: str) -> bool: Validates DD-MM-YYYY dates and real calendar days (1900-2100).
    - parse_amount(s: str) -> float: Parses currency strings into positive floats (max 2 decimals).
    - auto_categorize(description: str) -> str: Categorizes transaction descriptions using a two-tier keyword engine with plural support.
    - validate_payment_mode(s: str) -> bool: Validates payment methods (Cash, UPI, Card, NetBanking).
"""

from datetime import datetime
import re
from typing import Dict, List, Pattern


# =============================================================================
# MODULE-LEVEL CONSTANTS AND REGEX PATTERNS
# =============================================================================

# -----------------------------------------------------------------------------
# Regex Pattern: DATE_REGEX
# Pattern: r"^(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-(19[0-9]{2}|20[0-9]{2}|2100)$"
#
# Plain English Explanation:
# ^                         : Asserts the start of the string.
# (0[1-9]|[12][0-9]|3[01])  : Matches a 2-digit day between '01' and '31'.
#                             - '0[1-9]' covers days 01 through 09.
#                             - '[12][0-9]' covers days 10 through 29.
#                             - '3[01]' covers days 30 and 31.
# -                         : Matches the literal hyphen separator between day and month.
# (0[1-9]|1[0-2])           : Matches a 2-digit month between '01' and '12'.
#                             - '0[1-9]' covers months 01 through 09.
#                             - '1[0-2]' covers months 10 through 12.
# -                         : Matches the literal hyphen separator between month and year.
# (19[0-9]{2}|20[0-9]{2}|2100): Matches a 4-digit year constrained between 1900 and 2100.
#                             - '19[0-9]{2}' covers years 1900 to 1999.
#                             - '20[0-9]{2}' covers years 2000 to 2099.
#                             - '2100' covers the exact upper boundary year 2100.
# $                         : Asserts the end of the string.
#
# Note: Used with .fullmatch() to strictly disallow trailing characters (e.g. '\n').
# -----------------------------------------------------------------------------
DATE_REGEX: Pattern[str] = re.compile(
    r"^(0[1-9]|[12][0-9]|3[01])-(0[1-9]|1[0-2])-(19[0-9]{2}|20[0-9]{2}|2100)$"
)


# -----------------------------------------------------------------------------
# Regex Pattern: CURRENCY_PREFIX_REGEX
# Pattern: r"^\s*(₹|rs\.|rs\b|inr\b)\s*"
#
# Plain English Explanation:
# ^                         : Asserts the start of the string.
# \s*                       : Matches zero or more optional leading whitespace characters.
# (₹|rs\.|rs\b|inr\b)       : Captures supported Indian currency identifiers:
#                             - '₹' matches the Indian Rupee unicode currency symbol.
#                             - 'rs\.' matches 'Rs.' with a trailing period.
#                             - 'rs\b' matches 'Rs' as a standalone word (boundary avoids
#                               falsely matching words like 'restaurant').
#                             - 'inr\b' matches 'INR' as a standalone word boundary.
# \s*                       : Matches zero or more optional whitespace characters between
#                             the currency symbol and numeric value.
# Flags (re.IGNORECASE)     : Matches case-insensitively (e.g. 'rs', 'RS.', 'inr').
# -----------------------------------------------------------------------------
CURRENCY_PREFIX_REGEX: Pattern[str] = re.compile(
    r"^\s*(₹|rs\.|rs\b|inr\b)\s*",
    re.IGNORECASE,
)


# -----------------------------------------------------------------------------
# Regex Pattern: VALID_NUMERIC_AMOUNT_REGEX
# Pattern: r"^(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d{1,2})?$"
# Flags: re.ASCII
#
# Plain English Explanation:
# ^                                : Asserts the start of the string.
# (?:                              : Non-capturing group defining valid integer grouping formats:
#     \d+                          : 1) Plain unformatted digits without commas (e.g., '1250', '99').
#     |                            : OR
#     \d{1,3}(?:,\d{3})+           : 2) Western comma grouping: 1 to 3 leading digits followed
#                                     by one or more repetitions of a comma and exactly 3 digits
#                                     (e.g., '1,250', '123,456', '1,250,000').
#     |                            : OR
#     \d{1,2}(?:,\d{2})+,\d{3}     : 3) Indian comma grouping: 1 to 2 leading digits followed
#                                     by one or more repetitions of a comma and 2 digits,
#                                     concluded by a comma and exactly 3 digits
#                                     (e.g., '1,25,000', '12,34,567').
# )
# (?:\.\d{1,2})?                   : Optional decimal part matching a literal period '.' followed
#                                    by exactly 1 or 2 decimal digits. Rejects empty decimals
#                                    (e.g. '1250.') and more than 2 decimal digits (e.g. '1250.555').
# $                                : Asserts the end of the string.
# Flags (re.ASCII)                 : Enforces strictly ASCII digits (0-9) and rejects Unicode digits.
#                                    Because no whitespace characters are included in the pattern,
#                                    internal spaces (e.g. '1 250') are strictly rejected.
# -----------------------------------------------------------------------------
VALID_NUMERIC_AMOUNT_REGEX: Pattern[str] = re.compile(
    r"^(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d{1,2})?$",
    re.ASCII,
)


# -----------------------------------------------------------------------------
# TWO-TIER CATEGORIZATION KEYWORDS AND CONSTANTS
# -----------------------------------------------------------------------------

# Priority order for evaluating Tier 1 strong category matches
STRONG_CATEGORY_ORDER: List[str] = [
    "Income",
    "Food",
    "Transport",
    "Shopping",
    "Bills",
    "Entertainment",
    "Health",
    "Education",
]

# Tier 1 (Strong Keywords): Specific brands, services, and high-confidence domain terms.
STRONG_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Income": ["salary", "freelance", "stipend"],
    "Food": ["swiggy", "zomato", "restaurant", "cafe", "grocery", "dominos"],
    "Transport": ["uber", "ola", "metro", "petrol", "fuel", "bus", "train"],
    "Shopping": ["amazon", "flipkart", "myntra", "mall"],
    "Bills": ["electricity", "wifi", "rent", "water bill"],
    "Entertainment": ["netflix", "spotify", "movie", "bookmyshow"],
    "Health": ["pharmacy", "doctor", "hospital", "gym"],
    "Education": ["udemy", "tuition"],
}

# Tier 2 (Weak Generic Keywords): Ambiguous or generic terms evaluated ONLY if no strong keyword matched.
# recharge (Bills), fees (Education), book (Education), course (Education), refund (Income).
WEAK_CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Bills": ["recharge"],
    "Education": ["fees", "book", "course"],
    "Income": ["refund"],
}

# Combined dictionary preserving backwards-compatibility and easy extensibility
CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    category: STRONG_CATEGORY_KEYWORDS.get(category, [])
    + WEAK_CATEGORY_KEYWORDS.get(category, [])
    for category in STRONG_CATEGORY_ORDER
}


# -----------------------------------------------------------------------------
# Helper: _compile_plural_pattern
# Regex Pattern: r"\b(?:kw1|kw2|...)(?:s|es)?\b"
#
# Plain English Explanation:
# \b                               : Word boundary at the beginning of the keyword.
# (?:kw1|kw2|...)                  : Non-capturing alternation matching any of the category keywords.
# (?:s|es)?                        : Optional plural suffix matching either 's' or 'es'
#                                    (e.g., 'restaurant' -> 'restaurants', 'bus' -> 'buses', 'book' -> 'books').
# \b                               : Word boundary at the end of the word.
# Flags (re.IGNORECASE)            : Case-insensitive search across transaction descriptions.
# -----------------------------------------------------------------------------
def _compile_plural_pattern(keywords: List[str]) -> Pattern[str]:
    """
    Compile a regex pattern for keywords supporting optional plural suffixes ('s' or 'es').

    Pattern: r"\\b(?:kw1|kw2)(?:s|es)?\\b"
    """
    escaped_kws = "|".join(re.escape(kw) for kw in keywords)
    return re.compile(rf"\b(?:{escaped_kws})(?:s|es)?\b", re.IGNORECASE)


STRONG_CATEGORY_PATTERNS: Dict[str, Pattern[str]] = {
    category: _compile_plural_pattern(keywords)
    for category, keywords in STRONG_CATEGORY_KEYWORDS.items()
}

WEAK_CATEGORY_PATTERNS: Dict[str, Pattern[str]] = {
    category: _compile_plural_pattern(keywords)
    for category, keywords in WEAK_CATEGORY_KEYWORDS.items()
}


# -----------------------------------------------------------------------------
# Regex Pattern: PAYMENT_MODE_REGEX
# Pattern: r"^(Cash|UPI|Card|NetBanking)$"
#
# Plain English Explanation:
# ^                         : Asserts the start of the string.
# (Cash|UPI|Card|NetBanking): Matches exactly one of the four allowed payment modes:
#                             'Cash', 'UPI', 'Card', or 'NetBanking'.
# $                         : Asserts the end of the string.
# Flags (re.IGNORECASE)     : Evaluates the payment mode case-insensitively (e.g. 'upi',
#                             'CASH', 'card', 'NetBanking').
#
# Note: Used with .fullmatch() to strictly disallow trailing newlines (e.g. 'Cash\n').
# -----------------------------------------------------------------------------
PAYMENT_MODE_REGEX: Pattern[str] = re.compile(
    r"^(Cash|UPI|Card|NetBanking)$",
    re.IGNORECASE,
)


# =============================================================================
# VALIDATOR FUNCTIONS
# =============================================================================

def validate_date(s: str) -> bool:
    """
    Validate that an input string is a valid calendar date in DD-MM-YYYY format
    within the year range 1900-2100.

    Performs a strict regular expression fullmatch check first, followed by
    a real calendar verification (handling leap years and month day counts).
    Trailing newlines (e.g. '15-08-2024\\n') are strictly rejected.

    Args:
        s: Date string to validate.

    Returns:
        True if valid real calendar date in DD-MM-YYYY format, False otherwise.

    Examples:
        >>> validate_date("29-02-2024")
        True
        >>> validate_date("29-02-2023")
        False
        >>> validate_date("31-02-2025")
        False
    """
    if not isinstance(s, str):
        return False

    # Step 1: Strict Regex fullmatch check ensuring whole-string DD-MM-YYYY format and 1900-2100 year bounds
    if not DATE_REGEX.fullmatch(s):
        return False

    # Step 2: Calendar date verification (verifies real dates, leap years, days per month)
    try:
        datetime.strptime(s, "%d-%m-%Y")
        return True
    except ValueError:
        return False


def parse_amount(s: str) -> float:
    """
    Parse a currency amount string into a strictly positive float.

    Accepts formats including:
        - "₹1,250.00", "1250", "1,250", "Rs. 1250.5", "₹ 99", "₹1,25,000.50"

    Validates numeric formatting, comma grouping (Western and Indian), and decimal limits.
    Rejects internal spaces ("1 250"), invalid comma grouping ("1,2,5", "1,2500"),
    more than 2 decimals, letters, zero, and negative values.

    Args:
        s: Currency amount string to parse.

    Returns:
        Cleaned positive float value.

    Raises:
        ValueError: If input is empty, non-string, negative, zero, contains invalid
                    letters, symbols, internal spaces, invalid commas, or >2 decimals.

    Examples:
        >>> parse_amount("₹1,250.00")
        1250.0
        >>> parse_amount("₹1,25,000.50")
        125000.5
        >>> parse_amount("Rs. 1250.5")
        1250.5
    """
    if not isinstance(s, str):
        raise ValueError("Amount must be a string.")

    cleaned: str = s.strip()
    if not cleaned:
        raise ValueError("Amount cannot be empty.")

    # Rejection of explicit negative numbers
    if "-" in cleaned:
        raise ValueError("Amount cannot be negative.")

    # Step 1: Strip optional allowed currency prefix (₹, Rs., Rs, INR)
    prefix_match = CURRENCY_PREFIX_REGEX.match(cleaned)
    if prefix_match:
        numeric_part = cleaned[prefix_match.end():]
    else:
        numeric_part = cleaned

    if not numeric_part:
        raise ValueError("Amount must contain numeric digits after currency symbol.")

    # Explicit check for excessive decimals to provide descriptive error message
    if "." in numeric_part:
        parts = numeric_part.split(".")
        if len(parts) == 2 and len(parts[1]) > 2:
            raise ValueError(f"Amount cannot have more than 2 decimal places: '{s}'.")

    # Step 2: Validate the numeric part with ONE fullmatch regex (plain digits, Western, or Indian grouping)
    # Using re.ASCII to reject non-ASCII digits and reject internal spaces
    if not VALID_NUMERIC_AMOUNT_REGEX.fullmatch(numeric_part):
        raise ValueError(f"Invalid amount format, comma grouping, or characters: '{s}'.")

    # Step 3: Strip grouping commas to obtain normalized numeric string
    normalized_num_str = numeric_part.replace(",", "")

    try:
        amount_val = float(normalized_num_str)
    except ValueError as err:
        raise ValueError(f"Unable to parse amount from '{s}': {err}") from err

    # Step 4: Validate strictly positive value (reject zero and negative numbers)
    if amount_val <= 0.0:
        raise ValueError("Amount must be strictly greater than zero.")

    return amount_val


def auto_categorize(description: str) -> str:
    """
    Automatically categorize a transaction description using a two-tier keyword engine with plural support.

    Evaluates Tier 1 (strong keywords) in the priority order:
        Income -> Food -> Transport -> Shopping -> Bills -> Entertainment -> Health -> Education

    Evaluates Tier 2 (weak generic keywords) only if no strong keyword matched:
        - Bills: recharge
        - Education: fees, book, course
        - Income: refund

    Keywords support optional plural suffixes ('s' or 'es') via `\\b(?:kw1|kw2)(?:s|es)?\\b`.

    Args:
        description: Transaction description text.

    Returns:
        Matched category name, or "Uncategorized" if no keywords match.

    Examples:
        >>> auto_categorize("Dinner at Zomato with team")
        'Food'
        >>> auto_categorize("Uber ride to railway station")
        'Transport'
        >>> auto_categorize("Bought shoes on Amazon")
        'Shopping'
        >>> auto_categorize("Miscellaneous expense")
        'Uncategorized'
    """
    if not isinstance(description, str) or not description.strip():
        return "Uncategorized"

    # Tier 1: Strong keywords checked in prioritized category order
    for category in STRONG_CATEGORY_ORDER:
        pattern = STRONG_CATEGORY_PATTERNS.get(category)
        if pattern and pattern.search(description):
            return category

    # Tier 2: Weak generic keywords checked only if no strong keyword matched
    for category, pattern in WEAK_CATEGORY_PATTERNS.items():
        if pattern.search(description):
            return category

    return "Uncategorized"


def validate_payment_mode(s: str) -> bool:
    """
    Validate that the payment mode matches one of the accepted methods:
    Cash, UPI, Card, NetBanking (case-insensitive).

    Uses fullmatch to ensure trailing newlines (e.g. 'Cash\\n') are rejected.

    Args:
        s: Payment mode string to validate.

    Returns:
        True if valid payment mode, False otherwise.

    Examples:
        >>> validate_payment_mode("UPI")
        True
        >>> validate_payment_mode("cash")
        True
        >>> validate_payment_mode("NetBanking")
        True
        >>> validate_payment_mode("Cryptocurrency")
        False
    """
    if not isinstance(s, str):
        return False

    return bool(PAYMENT_MODE_REGEX.fullmatch(s))
