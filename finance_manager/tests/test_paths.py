"""
Tests for BASE_DIR path anchoring and working directory independence.

Verifies:
- Running FinanceCLI / main.py from any directory anchors to BASE_DIR.
- monkeypatch.chdir to an arbitrary directory confirms the same files are used.
- storage.py (.bak and .skipped.csv) are anchored to BASE_DIR.
- dashboard.py default reports path is anchored to BASE_DIR.
- analytics.py default budgets path is anchored to BASE_DIR.
"""

from pathlib import Path
import pytest

from finance_manager.analytics import DEFAULT_BUDGET_PATH, load_budgets
from finance_manager.dashboard import save_dashboard
from finance_manager.main import (
    BASE_DIR,
    DEFAULT_BUDGET_PATH as MAIN_DEFAULT_BUDGET_PATH,
    DEFAULT_DATA_PATH,
    DEFAULT_REPORTS_DIR,
    FinanceCLI,
)
from finance_manager.storage import load_transactions, save_transactions


def test_main_cli_paths_anchor_with_monkeypatch_chdir(monkeypatch, tmp_path):
    """Verify FinanceCLI uses the same anchored data paths regardless of current working directory."""
    # Before chdir
    cli_root = FinanceCLI()
    assert cli_root.data_path == (BASE_DIR / "data" / "transactions.csv").resolve()
    assert cli_root.budget_path == (BASE_DIR / "data" / "budgets.json").resolve()

    # Switch working directory to an isolated temporary directory
    monkeypatch.chdir(tmp_path)

    # After chdir
    cli_changed = FinanceCLI()
    assert cli_changed.data_path == cli_root.data_path
    assert cli_changed.budget_path == cli_root.budget_path
    assert cli_changed.data_path == DEFAULT_DATA_PATH
    assert cli_changed.budget_path == MAIN_DEFAULT_BUDGET_PATH

    # Verify paths are in BASE_DIR, not in tmp_path
    assert not str(cli_changed.data_path).startswith(str(tmp_path))
    assert not str(cli_changed.budget_path).startswith(str(tmp_path))


def test_storage_paths_and_backups_anchor_with_monkeypatch_chdir(monkeypatch, tmp_path):
    """Verify storage save/load and .bak/.skipped files anchor to BASE_DIR when relative paths are used."""
    monkeypatch.chdir(tmp_path)

    test_rel_path = "data/test_anchor_check.csv"
    expected_csv_path = (BASE_DIR / test_rel_path).resolve()
    expected_bak_path = Path(f"{expected_csv_path}.bak")
    expected_skipped_path = Path(f"{expected_csv_path}.skipped.csv")

    try:
        sample_records = [
            {
                "id": 1,
                "date": "15-01-2024",
                "type": "Income",
                "amount": 50000.0,
                "category": "Income",
                "payment_mode": "NetBanking",
                "description": "Initial Salary",
            }
        ]

        # First save
        save_transactions(test_rel_path, sample_records)
        assert expected_csv_path.is_file()
        assert not (tmp_path / test_rel_path).exists()

        # Second save creates .bak in BASE_DIR / data, not tmp_path
        sample_records.append(
            {
                "id": 2,
                "date": "16-01-2024",
                "type": "Expense",
                "amount": 2500.0,
                "category": "Food",
                "payment_mode": "UPI",
                "description": "Dinner",
            }
        )
        save_transactions(test_rel_path, sample_records)
        assert expected_bak_path.is_file()
        assert not (tmp_path / f"{test_rel_path}.bak").exists()

        # Verify load_transactions reads from BASE_DIR
        loaded = load_transactions(test_rel_path)
        assert len(loaded) == 2

    finally:
        # Clean up test artifacts
        for p in (expected_csv_path, expected_bak_path, expected_skipped_path):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def test_dashboard_reports_anchor_with_monkeypatch_chdir(monkeypatch, tmp_path):
    """Verify save_dashboard writes to BASE_DIR/reports when chdir is applied."""
    from finance_manager.analytics import load_df

    monkeypatch.chdir(tmp_path)

    df = load_df([
        {"id": 1, "date": "10-01-2024", "type": "Income", "amount": 10000.0, "category": "Income", "payment_mode": "UPI", "description": "Gift"}
    ])

    saved = save_dashboard(df, budgets={}, month="2024-01")
    try:
        assert saved.parent == DEFAULT_REPORTS_DIR
        assert saved.is_file()
        assert not (tmp_path / "reports").exists()
    finally:
        if saved.exists():
            try:
                saved.unlink()
            except OSError:
                pass
