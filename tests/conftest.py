"""
Pytest configuration for personal finance manager test suite.

Ensures Matplotlib uses the headless 'Agg' backend in all test executions
before matplotlib is imported.
"""

import os

os.environ["MPLBACKEND"] = "Agg"
