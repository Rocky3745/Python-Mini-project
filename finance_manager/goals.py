"""
Savings goals and progress tracking module for Smart Personal Finance Manager.

Manages persistent financial targets in data/goals.json and computes
progress metrics, required monthly savings, and status using NumPy.
"""

from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

try:
    from analytics import monthly_summary
    from finance_utils import format_inr
    from validators import validate_date
except ImportError:
    from finance_manager.analytics import monthly_summary
    from finance_manager.finance_utils import format_inr
    from finance_manager.validators import validate_date

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_GOALS_PATH = (BASE_DIR / "data" / "goals.json").resolve()


def list_goals(path: Optional[Union[str, Path]] = None) -> List[Dict[str, Any]]:
    """
    Load all savings goals from persistent JSON storage.

    Returns an empty list if the storage file is missing.
    """
    target_path = Path(path).resolve() if path else DEFAULT_GOALS_PATH
    if not target_path.exists() or not target_path.is_file():
        return []

    try:
        with open(target_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            return []
    except Exception:
        return []


def add_goal(
    name: str,
    target_amount: Union[float, int],
    deadline: str,
    path: Optional[Union[str, Path]] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Add or update a savings goal with positive target amount and a future deadline.

    Args:
        name: Unique descriptive name for the goal.
        target_amount: Target monetary amount (> 0).
        deadline: Target completion date in DD-MM-YYYY format.
        path: Path to goals.json storage file.
        created_at: Creation date in DD-MM-YYYY format. Defaults to today.

    Returns:
        The validated goal dictionary.

    Raises:
        ValueError: If amount is non-positive or deadline is invalid/non-future.
    """
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("Goal name cannot be empty.")

    try:
        amt = float(target_amount)
    except (ValueError, TypeError) as err:
        raise ValueError(f"Target amount must be numeric: {err}") from err

    if not math.isfinite(amt) or amt <= 0.0:
        raise ValueError(f"Target amount must be a positive number, got {amt}.")

    clean_deadline = str(deadline).strip()
    if not validate_date(clean_deadline):
        raise ValueError(
            f"Invalid deadline date '{deadline}'. Must be DD-MM-YYYY (1900-2100)."
        )

    try:
        dt_deadline = datetime.strptime(clean_deadline, "%d-%m-%Y")
    except Exception as err:
        raise ValueError(f"Failed to parse deadline '{deadline}': {err}") from err

    if created_at is None or not str(created_at).strip():
        clean_created = datetime.now().strftime("%d-%m-%Y")
    else:
        clean_created = str(created_at).strip()
        if not validate_date(clean_created):
            raise ValueError(f"Invalid created_at date '{created_at}'. Must be DD-MM-YYYY.")

    dt_created = datetime.strptime(clean_created, "%d-%m-%Y")

    if dt_deadline <= dt_created:
        raise ValueError(
            f"Deadline '{clean_deadline}' must be in the future relative to creation date '{clean_created}'."
        )

    target_path = Path(path).resolve() if path else DEFAULT_GOALS_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)

    goals = list_goals(target_path)
    new_goal = {
        "name": clean_name,
        "target_amount": round(amt, 2),
        "deadline": clean_deadline,
        "created_at": clean_created,
    }

    # Replace existing goal with same name or append
    updated = False
    for idx, g in enumerate(goals):
        if str(g.get("name", "")).strip().lower() == clean_name.lower():
            goals[idx] = new_goal
            updated = True
            break
    if not updated:
        goals.append(new_goal)

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target_path.parent,
            delete=False,
            encoding="utf-8",
        ) as tf:
            temp_path = Path(tf.name)
            json.dump(goals, tf, indent=2)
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

    return new_goal


def delete_goal(name: str, path: Optional[Union[str, Path]] = None) -> bool:
    """
    Delete a savings goal by name.

    Returns True if found and deleted, False otherwise.
    """
    target_path = Path(path).resolve() if path else DEFAULT_GOALS_PATH
    goals = list_goals(target_path)
    target_name = str(name).strip().lower()

    filtered = [g for g in goals if str(g.get("name", "")).strip().lower() != target_name]
    if len(filtered) == len(goals):
        return False

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            dir=target_path.parent,
            delete=False,
            encoding="utf-8",
        ) as tf:
            temp_path = Path(tf.name)
            json.dump(filtered, tf, indent=2)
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

    return True


def goal_progress(
    df: pd.DataFrame,
    goal: Dict[str, Any],
    current_date: Optional[Union[str, datetime]] = None,
) -> Dict[str, Any]:
    """
    Calculate progress toward a savings goal using cumulative net savings and 3-month run-rate.

    Args:
        df: Processed transaction DataFrame (from load_df).
        goal: Goal dictionary with name, target_amount, deadline, created_at.
        current_date: Optional reference date. Defaults to today or latest date in df.

    Returns:
        Dictionary containing:
        - name: str
        - target_amount: float
        - amount_saved: float (cumulative net savings since creation date)
        - amount_remaining: float
        - percent_done: float (0.0 - 100.0)
        - months_left: int
        - required_monthly_saving: float
        - avg_3_month_net: float
        - status: 'On track' if 3-month average net savings >= required monthly saving, else 'Behind'
    """
    target = float(goal["target_amount"])
    dt_deadline = datetime.strptime(str(goal["deadline"]).strip(), "%d-%m-%Y")
    created_str = str(goal.get("created_at", "01-01-2000")).strip()
    dt_created = datetime.strptime(created_str, "%d-%m-%Y")

    if current_date is None:
        if df is not None and not df.empty and "date" in df.columns:
            dt_current = pd.to_datetime(df["date"]).max().to_pydatetime()
        else:
            dt_current = datetime.now()
    elif isinstance(current_date, str):
        dt_current = datetime.strptime(current_date.strip(), "%d-%m-%Y")
    elif isinstance(current_date, datetime):
        dt_current = current_date
    else:
        dt_current = datetime.now()

    # Calculate cumulative net savings since goal creation date up to current date
    if df is not None and not df.empty and "date" in df.columns and "signed" in df.columns:
        df_dates = pd.to_datetime(df["date"])
        mask = (df_dates >= dt_created) & (df_dates <= dt_current)
        signed_series = df.loc[mask, "signed"].to_numpy(dtype=float)
        net_savings = float(np.sum(signed_series)) if len(signed_series) > 0 else 0.0
    else:
        net_savings = 0.0

    amount_saved = float(np.maximum(0.0, net_savings))
    amount_remaining = float(np.maximum(0.0, target - amount_saved))
    percent_done = float(np.clip((amount_saved / target) * 100.0, 0.0, 100.0)) if target > 0 else 0.0

    # Calculate months left until deadline
    months_left = max(1, (dt_deadline.year - dt_current.year) * 12 + (dt_deadline.month - dt_current.month))

    required_monthly_saving = float(amount_remaining / months_left) if amount_remaining > 0 else 0.0

    # 3-month rolling average net savings up to current date
    if df is not None and not df.empty and "date" in df.columns:
        df_up_to = df[pd.to_datetime(df["date"]) <= dt_current]
        ms = monthly_summary(df_up_to) if not df_up_to.empty else pd.DataFrame()
        if not ms.empty:
            net_vals = ms["net"].tail(3).to_numpy(dtype=float)
            avg_3_month_net = float(np.mean(net_vals)) if len(net_vals) > 0 else 0.0
        else:
            avg_3_month_net = 0.0
    else:
        avg_3_month_net = 0.0

    if amount_remaining <= 0.0:
        status = "On track"
    elif avg_3_month_net >= required_monthly_saving:
        status = "On track"
    else:
        status = "Behind"

    return {
        "name": goal["name"],
        "target_amount": target,
        "deadline": goal["deadline"],
        "created_at": created_str,
        "amount_saved": round(amount_saved, 2),
        "amount_remaining": round(amount_remaining, 2),
        "percent_done": round(percent_done, 1),
        "months_left": months_left,
        "required_monthly_saving": round(required_monthly_saving, 2),
        "avg_3_month_net": round(avg_3_month_net, 2),
        "status": status,
    }
