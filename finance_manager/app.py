"""
Streamlit runner proxy for finance_manager.
Re-exports all symbols and executes main() from the root app.py.
"""
from pathlib import Path
import sys
import importlib.util

BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parent

for p in (str(ROOT_DIR), str(BASE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

root_app_path = ROOT_DIR / "app.py"
if root_app_path.exists():
    spec = importlib.util.spec_from_file_location("root_app_module", str(root_app_path))
    if spec and spec.loader:
        root_app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(root_app)
        for attr in dir(root_app):
            if not attr.startswith("__"):
                globals()[attr] = getattr(root_app, attr)

if __name__ == "__main__":
    if "main" in globals():
        globals()["main"]()
