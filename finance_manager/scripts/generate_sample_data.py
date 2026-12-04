"""
Sample dataset generator for Smart Personal Finance Manager.

Generates 8 months (January 2024 - August 2024) of realistic personal finance
data (~200 transactions) using a fixed random seed.

Includes:
- Salary credited on the 1st of every month
- Rent payments between the 2nd and 5th
- Fixed recurring subscriptions (Netflix, Spotify)
- Regular everyday living expenses (Food, Transport, Groceries, Utilities)
- Occasional freelance income payouts
- Realistic shopping spikes (Amazon, Flipkart festival sales)
- Health and education expenses
"""

from pathlib import Path
import random
import sys
from typing import Any, Dict, List

# Ensure package root is in sys.path
SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = SCRIPT_DIR.parent
ROOT_DIR = PACKAGE_DIR.parent

for p in (str(PACKAGE_DIR), str(ROOT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from finance_utils import build_record
    from storage import save_transactions
except ImportError:
    from finance_manager.finance_utils import build_record
    from finance_manager.storage import save_transactions


def generate_sample_data(seed: int = 42) -> List[Dict[str, Any]]:
    """
    Generate ~200 realistic transactions spanning 8 months with deterministic values.

    Args:
        seed: Random seed for repeatability (default 42).

    Returns:
        List of validated transaction record dictionaries with sequential IDs.
    """
    random.seed(seed)
    records: List[Dict[str, Any]] = []

    # Months: Jan 2024 through Aug 2024 (2024 is a leap year)
    months = [
        (1, 31, "2024"),
        (2, 29, "2024"),  # Leap year
        (3, 31, "2024"),
        (4, 30, "2024"),
        (5, 31, "2024"),
        (6, 30, "2024"),
        (7, 31, "2024"),
        (8, 31, "2024"),
    ]

    food_options = [
        ("Zomato dinner order", [350.0, 480.0, 620.0, 850.0], "UPI"),
        ("Swiggy food delivery", [240.0, 390.0, 520.0, 710.0], "UPI"),
        ("Grocery shopping at supermarket", [1200.0, 1850.0, 2400.0, 3100.0], "Card"),
        ("Dominos pizza party with friends", [799.0, 1150.0, 1499.0], "Card"),
        ("Morning coffee and snacks at cafe", [180.0, 260.0, 340.0], "UPI"),
        ("Dinner at fine dining restaurant", [1600.0, 2200.0, 3400.0], "Card"),
    ]

    transport_options = [
        ("Uber cab ride to office", [220.0, 340.0, 450.0, 580.0], "UPI"),
        ("Ola auto fare commute", [90.0, 140.0, 180.0], "Cash"),
        ("Metro card recharge at station", [500.0, 1000.0], "UPI"),
        ("Petrol fill at shell station", [1500.0, 2000.0, 2500.0], "Card"),
        ("City bus pass monthly renewal", [650.0], "Cash"),
    ]

    utilities_options = [
        ("Electricity bill payment", [1800.0, 2250.0, 2700.0], "NetBanking"),
        ("Wifi broadband monthly recharge", [999.0, 1199.0], "NetBanking"),
        ("Mobile recharge prepaid plan", [299.0, 479.0, 719.0], "UPI"),
        ("Municipal water bill online", [420.0, 560.0], "NetBanking"),
    ]

    health_options = [
        ("Apollo pharmacy medicines", [320.0, 640.0, 1150.0], "UPI"),
        ("Consultation fees to doctor", [800.0, 1200.0], "UPI"),
        ("Gold gym monthly membership fees", [2500.0], "Card"),
    ]

    education_options = [
        ("Udemy programming course certification", [499.0, 649.0, 799.0], "Card"),
        ("Purchased reference books on Amazon", [650.0, 920.0, 1450.0], "UPI"),
    ]

    for month_num, max_days, year_str in months:
        m_str = f"{month_num:02d}"

        # 1. Monthly Salary on the 1st
        records.append(
            build_record(
                date=f"01-{m_str}-{year_str}",
                amount=85000.0,
                description="Monthly salary credited by Tech Corp",
                payment_mode="NetBanking",
                category="Income",
                type_="Income",
            )
        )

        # 2. Monthly House Rent between 2nd and 5th
        rent_day = random.randint(2, 5)
        records.append(
            build_record(
                date=f"{rent_day:02d}-{m_str}-{year_str}",
                amount=22000.0,
                description="House rent paid to landlord",
                payment_mode="NetBanking",
                category="Bills",
                type_="Expense",
            )
        )

        # 3. Fixed Subscriptions
        records.append(
            build_record(
                date=f"06-{m_str}-{year_str}",
                amount=649.0,
                description="Netflix 4K UHD subscription",
                payment_mode="Card",
                category="Entertainment",
                type_="Expense",
            )
        )
        records.append(
            build_record(
                date=f"12-{m_str}-{year_str}",
                amount=179.0,
                description="Spotify premium family music",
                payment_mode="Card",
                category="Entertainment",
                type_="Expense",
            )
        )

        # 4. Utilities (2-3 per month)
        for _ in range(random.randint(2, 3)):
            day = random.randint(7, 24)
            desc, amtrange, mode = random.choice(utilities_options)
            amt = random.choice(amtrange)
            records.append(
                build_record(
                    date=f"{day:02d}-{m_str}-{year_str}",
                    amount=amt,
                    description=desc,
                    payment_mode=mode,
                )
            )

        # 5. Food & Dining (10-12 per month)
        for _ in range(random.randint(10, 12)):
            day = random.randint(1, max_days)
            desc, amtrange, mode = random.choice(food_options)
            amt = random.choice(amtrange)
            records.append(
                build_record(
                    date=f"{day:02d}-{m_str}-{year_str}",
                    amount=amt,
                    description=desc,
                    payment_mode=mode,
                )
            )

        # 6. Transport & Commute (7-9 per month)
        for _ in range(random.randint(7, 9)):
            day = random.randint(1, max_days)
            desc, amtrange, mode = random.choice(transport_options)
            amt = random.choice(amtrange)
            records.append(
                build_record(
                    date=f"{day:02d}-{m_str}-{year_str}",
                    amount=amt,
                    description=desc,
                    payment_mode=mode,
                )
            )

        # 7. Health / Wellness (1-2 per month)
        if random.random() < 0.7:
            day = random.randint(3, max_days)
            desc, amtrange, mode = random.choice(health_options)
            amt = random.choice(amtrange)
            records.append(
                build_record(
                    date=f"{day:02d}-{m_str}-{year_str}",
                    amount=amt,
                    description=desc,
                    payment_mode=mode,
                )
            )

        # 8. Education / Learning (occasional)
        if random.random() < 0.5:
            day = random.randint(4, max_days)
            desc, amtrange, mode = random.choice(education_options)
            amt = random.choice(amtrange)
            records.append(
                build_record(
                    date=f"{day:02d}-{m_str}-{year_str}",
                    amount=amt,
                    description=desc,
                    payment_mode=mode,
                )
            )

    # 9. Freelance Income (3 across the 8 months)
    freelance_events = [
        ("18-02-2024", 28000.0, "Freelance mobile app UI development", "NetBanking"),
        ("14-05-2024", 35000.0, "Freelance API integration and backend consulting", "NetBanking"),
        ("22-07-2024", 24500.0, "Freelance Python data processing project", "UPI"),
    ]
    for d, a, desc, m in freelance_events:
        records.append(
            build_record(
                date=d,
                amount=a,
                description=desc,
                payment_mode=m,
                category="Income",
                type_="Income",
            )
        )

    # 10. Big Shopping Spikes (Amazon / Flipkart / Mall sales)
    shopping_spikes = [
        ("15-01-2024", 18500.0, "Amazon Republic Day sale electronics", "Card"),
        ("28-03-2024", 12400.0, "Flipkart spring festival shopping spree", "Card"),
        ("08-06-2024", 15800.0, "Shopping mall clothes and home decor", "Card"),
        ("14-08-2024", 24999.0, "Amazon Great Freedom festival smartphone", "Card"),
    ]
    for d, a, desc, m in shopping_spikes:
        records.append(
            build_record(
                date=d,
                amount=a,
                description=desc,
                payment_mode=m,
                category="Shopping",
                type_="Expense",
            )
        )

    # Sort deterministically by date (converting DD-MM-YYYY to sortable key)
    def parse_sort_key(r: Dict[str, Any]) -> str:
        d = r["date"]
        return f"{d[6:10]}-{d[3:5]}-{d[0:2]}"

    records.sort(key=parse_sort_key)

    # Assign sequential IDs (1 .. N)
    for idx, rec in enumerate(records, start=1):
        rec["id"] = idx

    return records


def main() -> None:
    """Generate sample dataset and write to data/sample_transactions.csv."""
    data_dir = PACKAGE_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    out_file = data_dir / "sample_transactions.csv"

    records = generate_sample_data(seed=42)
    save_transactions(out_file, records)
    print(f"Generated {len(records)} transactions in '{out_file}'.")


if __name__ == "__main__":
    main()
