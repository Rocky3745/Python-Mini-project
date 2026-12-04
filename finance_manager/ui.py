"""
UI proxy for finance_manager. Re-exports all symbols from root ui.py.
"""
from pathlib import Path
import sys
import importlib.util

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

for p in (str(ROOT_DIR), str(BASE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

root_ui_path = ROOT_DIR / "ui.py"
if root_ui_path.exists():
    spec = importlib.util.spec_from_file_location("root_ui_module", str(root_ui_path))
    if spec and spec.loader:
        root_ui = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(root_ui)
        for attr in dir(root_ui):
            if not attr.startswith("__"):
                globals()[attr] = getattr(root_ui, attr)
