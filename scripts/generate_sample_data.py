"""Runner script to generate sample transactions."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "finance_manager"))
sys.path.insert(0, str(ROOT))

from finance_manager.scripts.generate_sample_data import main

if __name__ == "__main__":
    main()
