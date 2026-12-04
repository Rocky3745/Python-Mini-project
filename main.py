"""Runner for Smart Personal Finance Manager CLI."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "finance_manager"))
sys.path.insert(0, str(ROOT))

from finance_manager.main import main

if __name__ == "__main__":
    main()
