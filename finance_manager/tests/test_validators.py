"""
Comprehensive unit test suite for finance_manager.validators.

Tests input validation functions with extensive test cases covering:
- DD-MM-YYYY format and calendar date validation (leap years, month bounds, 1900-2100, fullmatch newline rejection)
- Currency amount parsing (₹, Rs., INR, Western & Indian comma grouping, ASCII enforcement, internal space rejection)
- Two-tier category classification with regex word boundaries, plural suffixes ('s' or 'es'), and priority resolution
- Whitelisted payment mode validation with case-insensitivity and fullmatch newline rejection
"""

import sys
from pathlib import Path
import pytest

# Ensure parent directory is in sys.path so validators can be imported cleanly
TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = TESTS_DIR.parent
PARENT_DIR = PACKAGE_DIR.parent

for p in (str(PACKAGE_DIR), str(PARENT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
        CATEGORY_KEYWORDS,
        STRONG_CATEGORY_ORDER,
        STRONG_CATEGORY_KEYWORDS,
        WEAK_CATEGORY_KEYWORDS,
    )
except ImportError:
    from finance_manager.validators import (
        auto_categorize,
        parse_amount,
        validate_date,
        validate_payment_mode,
        CATEGORY_KEYWORDS,
        STRONG_CATEGORY_ORDER,
        STRONG_CATEGORY_KEYWORDS,
        WEAK_CATEGORY_KEYWORDS,
    )


# =============================================================================
# 1. DATE VALIDATOR TESTS (validate_date)
# =============================================================================

class TestValidateDate:
    """Test suite for validate_date function."""

    @pytest.mark.parametrize(
        "date_str",
        [
            "15-08-2024",  # Standard valid date
            "01-01-1900",  # Lower year boundary (1900)
            "31-12-2100",  # Upper year boundary (2100)
            "30-04-2024",  # Valid 30-day month end (April)
            "31-01-2025",  # Valid 31-day month end (January)
            "31-07-2024",  # Valid 31-day month end (July)
            "31-08-2024",  # Valid 31-day month end (August)
            "31-12-2024",  # Valid 31-day month end (December)
        ],
    )
    def test_valid_dates(self, date_str: str) -> None:
        """Verify that standard valid dates return True."""
        assert validate_date(date_str) is True

    def test_leap_year_february_valid(self) -> None:
        """Edge Case: 29-02-2024 in leap year must be valid."""
        assert validate_date("29-02-2024") is True

    def test_century_leap_year_valid(self) -> None:
        """Edge Case: Year 2000 is a century leap year (divisible by 400)."""
        assert validate_date("29-02-2000") is True

    def test_non_leap_year_february_invalid(self) -> None:
        """Edge Case: 29-02-2023 in non-leap year must be rejected."""
        assert validate_date("29-02-2023") is False

    def test_century_non_leap_year_invalid(self) -> None:
        """Edge Case: Year 1900 is NOT a leap year in the Gregorian calendar."""
        assert validate_date("29-02-1900") is False

    def test_february_31st_invalid(self) -> None:
        """Edge Case: 31-02-2025 does not exist and must be rejected."""
        assert validate_date("31-02-2025") is False

    def test_april_31st_invalid(self) -> None:
        """Edge Case: April has 30 days, so 31-04-2024 must be rejected."""
        assert validate_date("31-04-2024") is False

    def test_day_zero_invalid(self) -> None:
        """Edge Case: 00-05-2024 has day '00' and must be rejected by regex."""
        assert validate_date("00-05-2024") is False

    def test_month_thirteen_invalid(self) -> None:
        """Edge Case: 15-13-2024 has month '13' and must be rejected by regex."""
        assert validate_date("15-13-2024") is False

    @pytest.mark.parametrize(
        "invalid_date",
        [
            "01-01-1899",  # Year below minimum boundary (1900)
            "01-01-2101",  # Year above maximum boundary (2100)
            "2024-05-01",  # Wrong format: YYYY-MM-DD
            "01/05/2024",  # Wrong delimiter: slash instead of hyphen
            "1-5-2024",    # Single digit day/month
            "31-May-2024", # Text month
            "",            # Empty string
            "   ",         # Whitespace string
            "not-a-date",  # Arbitrary string
            None,          # Non-string input
            12345678,      # Numeric input
        ],
    )
    def test_invalid_date_formats_and_boundaries(self, invalid_date: object) -> None:
        """Verify that out-of-range years and malformed formats return False."""
        assert validate_date(invalid_date) is False  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "newline_date",
        [
            "15-08-2024\n",
            "15-08-2024\r\n",
            "\n15-08-2024",
            "29-02-2024\n",
        ],
    )
    def test_trailing_newline_in_date_rejected(self, newline_date: str) -> None:
        """Issue 3: Trailing or leading newlines must be strictly rejected via fullmatch."""
        assert validate_date(newline_date) is False


# =============================================================================
# 2. AMOUNT PARSER TESTS (parse_amount)
# =============================================================================

class TestParseAmount:
    """Test suite for parse_amount function."""

    @pytest.mark.parametrize(
        "raw_input, expected",
        [
            ("₹1,250.00", 1250.0),       # Rupee symbol with Western commas and 2 decimals
            ("1250", 1250.0),            # Plain integer string
            ("1,250", 1250.0),           # Western grouping without decimals
            ("123,456", 123456.0),       # Western grouping 6-digit integer
            ("Rs. 1250.5", 1250.5),      # 'Rs.' prefix with single decimal
            ("Rs 1250.5", 1250.5),       # 'Rs' prefix without dot
            ("rs. 1250.5", 1250.5),      # Lowercase 'rs.' prefix
            ("₹ 99", 99.0),              # Rupee symbol with space
            ("INR 5000", 5000.0),        # 'INR' currency prefix
            ("inr 500.25", 500.25),      # Lowercase 'inr' prefix
            ("₹1,25,000.50", 125000.5),  # Indian grouping with 2 decimals
            ("1,25,000", 125000.0),      # Indian grouping integer
            ("12,34,567.89", 1234567.89),# Multi-lakh Indian grouping
            ("  ₹ 750.25  ", 750.25),    # Surrounding whitespace
            ("0.5", 0.5),                # Valid fractional amount
            ("0.05", 0.05),              # Two-decimal fractional amount
        ],
    )
    def test_valid_amount_parsing(self, raw_input: str, expected: float) -> None:
        """Verify that valid currency strings parse accurately to positive float."""
        assert parse_amount(raw_input) == pytest.approx(expected, 0.0001)

    @pytest.mark.parametrize(
        "invalid_grouping_or_space",
        [
            "1,2,5",        # Invalid single-digit groupings
            "1,2500",       # 4 digits after comma (not 3)
            "12,34,5678",   # 4 digits in final group (not 3)
            "1 250",        # Internal whitespace
            "₹ 1 250",      # Currency symbol with internal whitespace
            "1,,250",       # Consecutive commas
            ",1250",        # Leading comma
            "1250,",        # Trailing comma
            "1,25,00,",     # Trailing comma on Indian grouping
        ],
    )
    def test_invalid_grouping_and_internal_spaces_raise_value_error(
        self, invalid_grouping_or_space: str
    ) -> None:
        """Issue 1: Comma grouping failures and internal spaces must raise ValueError."""
        with pytest.raises(ValueError):
            parse_amount(invalid_grouping_or_space)

    @pytest.mark.parametrize(
        "negative_input",
        [
            "-100",
            "-1,250.00",
            "₹ -50",
            "-₹50",
            "Rs. -200",
        ],
    )
    def test_negative_amounts_raise_value_error(self, negative_input: str) -> None:
        """Edge Case: Negative amounts must raise ValueError."""
        with pytest.raises(ValueError, match="negative"):
            parse_amount(negative_input)

    @pytest.mark.parametrize(
        "zero_input",
        [
            "0",
            "0.0",
            "0.00",
            "₹0",
            "₹ 0.00",
            "Rs. 0",
        ],
    )
    def test_zero_amount_raises_value_error(self, zero_input: str) -> None:
        """Edge Case: Zero amounts must raise ValueError."""
        with pytest.raises(ValueError, match="strictly greater than zero"):
            parse_amount(zero_input)

    @pytest.mark.parametrize(
        "excess_decimals",
        [
            "1250.555",
            "100.999",
            "₹1,250.001",
            "0.001",
            "Rs. 50.1234",
        ],
    )
    def test_excessive_decimals_raise_value_error(self, excess_decimals: str) -> None:
        """Edge Case: More than 2 decimal places must raise ValueError."""
        with pytest.raises(ValueError, match="decimal places"):
            parse_amount(excess_decimals)

    @pytest.mark.parametrize(
        "garbage_input",
        [
            "abc",
            "₹ 12a3",
            "USD 50",
            "EUR 100",
            "one hundred",
            "₹ !@#$",
            "12.34.56",     # Multiple dots
            "1250.",        # Missing digits after dot
        ],
    )
    def test_garbage_and_invalid_formats_raise_value_error(self, garbage_input: str) -> None:
        """Edge Case: Letters, non-allowed currencies, and garbage input must raise ValueError."""
        with pytest.raises(ValueError):
            parse_amount(garbage_input)

    @pytest.mark.parametrize("empty_input", ["", "   ", "\t\n", None])
    def test_empty_input_raises_value_error(self, empty_input: object) -> None:
        """Edge Case: Empty or whitespace-only inputs must raise ValueError."""
        with pytest.raises(ValueError):
            parse_amount(empty_input)  # type: ignore[arg-type]


# =============================================================================
# 3. AUTO CATEGORIZE TESTS (auto_categorize)
# =============================================================================

class TestAutoCategorize:
    """Test suite for auto_categorize function."""

    @pytest.mark.parametrize(
        "description, expected_category",
        [
            # Food category
            ("Order from Swiggy dinner", "Food"),
            ("Zomato delivery pizza", "Food"),
            ("Dinner at fine dining restaurant", "Food"),
            ("Morning coffee at local cafe", "Food"),
            ("Monthly grocery shopping", "Food"),
            ("Dominos cheese burst pizza", "Food"),
            # Transport category
            ("Uber cab ride to airport", "Transport"),
            ("Ola auto fare", "Transport"),
            ("Metro smart card reload", "Transport"),
            ("Shell petrol pump refill", "Transport"),
            ("Diesel fuel purchase", "Transport"),
            ("City bus pass renewal", "Transport"),
            ("Train journey ticket reservation", "Transport"),
            # Shopping category
            ("Amazon order for electronics", "Shopping"),
            ("Flipkart festival sale shopping", "Shopping"),
            ("Myntra fashion clothing", "Shopping"),
            ("Weekend visit to shopping mall", "Shopping"),
            # Bills category
            ("Monthly electricity power bill", "Bills"),
            ("Fiber wifi internet broadband", "Bills"),
            ("House rent paid to landlord", "Bills"),
            ("Municipal water bill payment", "Bills"),
            # Entertainment category
            ("Netflix 4K UHD subscription", "Entertainment"),
            ("Spotify premium music family plan", "Entertainment"),
            ("Weekend movie at multiplex cinema", "Entertainment"),
            ("BookMyShow cinema tickets", "Entertainment"),
            # Health category
            ("Apollo pharmacy medicine purchase", "Health"),
            ("Consultation fees paid to doctor", "Health"),
            ("City general hospital inpatient bill", "Health"),
            ("Gold's gym annual membership", "Health"),
            # Education category
            ("Udemy online course certification", "Education"),
            ("University college tuition fees", "Education"),
            # Income category
            ("Monthly salary credited by company", "Income"),
            ("Freelance software development work", "Income"),
            ("Summer research stipend received", "Income"),
        ],
    )
    def test_standard_category_matches(self, description: str, expected_category: str) -> None:
        """Verify baseline categorization matches across all categories."""
        assert auto_categorize(description) == expected_category

    @pytest.mark.parametrize(
        "plural_desc, expected_category",
        [
            ("Visited three Restaurants on the weekend", "Food"),
            ("Bought 3 books for semester study", "Education"),
            ("Enrolled in multiple Online courses", "Education"),
            ("Watching Movies with family", "Entertainment"),
            ("City Buses for transport", "Transport"),
            ("Visited multiple Cafes today", "Food"),
        ],
    )
    def test_plurals_support(self, plural_desc: str, expected_category: str) -> None:
        """Issue 2a: Plural forms ending in 's' or 'es' must be recognized."""
        assert auto_categorize(plural_desc) == expected_category

    @pytest.mark.parametrize(
        "two_tier_desc, expected_category",
        [
            ("Metro card recharge", "Transport"),              # Strong Transport ('metro') beats weak Bills ('recharge')
            ("Mobile recharge", "Bills"),                      # Weak Bills ('recharge') when no strong keyword matches
            ("Consultation fees to doctor", "Health"),         # Strong Health ('doctor') beats weak Education ('fees')
            ("Exam fees", "Education"),                        # Weak Education ('fees') when no strong keyword matches
            ("Freelance payment for food app", "Income"),      # Strong Income ('freelance') checked first in strong order
        ],
    )
    def test_two_tier_priority_resolution(
        self, two_tier_desc: str, expected_category: str
    ) -> None:
        """Issue 2b: Two-tier priority resolution ensures strong keywords take precedence over weak generic ones."""
        assert auto_categorize(two_tier_desc) == expected_category

    def test_word_boundary_isolation_prevents_partial_matches(self) -> None:
        """
        Word boundary checks:
        'bookmark' must not trigger 'book' (Education).
        'mallard' must not trigger 'mall' (Shopping).
        """
        assert auto_categorize("Using bookmark in browser") == "Uncategorized"
        assert auto_categorize("Spotted a mallard duck in the pond") == "Uncategorized"

    @pytest.mark.parametrize(
        "unmatched_text, expected",
        [
            ("Miscellaneous personal expense", "Uncategorized"),
            ("Random uncategorized purchase", "Uncategorized"),
            ("", "Uncategorized"),
            ("   ", "Uncategorized"),
            ("12345 67890", "Uncategorized"),
        ],
    )
    def test_uncategorized_fallbacks(self, unmatched_text: str, expected: str) -> None:
        """Verify that unrecognized or empty descriptions return 'Uncategorized'."""
        assert auto_categorize(unmatched_text) == expected

    def test_category_constants_structure(self) -> None:
        """Issue 2c: Verify constants are well-defined, organized, and easily extensible."""
        assert len(STRONG_CATEGORY_ORDER) == 8
        assert "recharge" in WEAK_CATEGORY_KEYWORDS["Bills"]
        assert "fees" in WEAK_CATEGORY_KEYWORDS["Education"]
        assert "book" in WEAK_CATEGORY_KEYWORDS["Education"]
        assert "course" in WEAK_CATEGORY_KEYWORDS["Education"]
        assert "refund" in WEAK_CATEGORY_KEYWORDS["Income"]
        assert set(CATEGORY_KEYWORDS.keys()) == set(STRONG_CATEGORY_ORDER)


# =============================================================================
# 4. PAYMENT MODE VALIDATOR TESTS (validate_payment_mode)
# =============================================================================

class TestValidatePaymentMode:
    """Test suite for validate_payment_mode function."""

    @pytest.mark.parametrize(
        "valid_mode",
        [
            "Cash",
            "cash",
            "CASH",
            "UPI",
            "upi",
            "Upi",
            "Card",
            "card",
            "CARD",
            "NetBanking",
            "netbanking",
            "NETBANKING",
            "Netbanking",
        ],
    )
    def test_valid_payment_modes(self, valid_mode: str) -> None:
        """Verify accepted payment methods (case-insensitive)."""
        assert validate_payment_mode(valid_mode) is True

    @pytest.mark.parametrize(
        "newline_mode",
        [
            "Cash\n",
            "UPI\n",
            "Card\r\n",
            "NetBanking\n",
            "\nCash",
        ],
    )
    def test_trailing_newline_in_payment_mode_rejected(self, newline_mode: str) -> None:
        """Issue 3: Trailing newlines in payment modes must be strictly rejected via fullmatch."""
        assert validate_payment_mode(newline_mode) is False

    @pytest.mark.parametrize(
        "invalid_mode",
        [
            "Cryptocurrency",
            "Bitcoin",
            "PayPal",
            "Google Pay",
            "PhonePe",
            "Cheque",
            "Demand Draft",
            "",
            "   ",
            "123",
            None,
            100,
        ],
    )
    def test_invalid_payment_modes(self, invalid_mode: object) -> None:
        """Verify non-whitelisted payment modes return False."""
        assert validate_payment_mode(invalid_mode) is False  # type: ignore[arg-type]
