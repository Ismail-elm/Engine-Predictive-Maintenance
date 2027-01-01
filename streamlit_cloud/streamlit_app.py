"""Runs dashboard/app.py on Streamlit Cloud, without an API server.

This folder exists for its requirements.txt, which is lighter than the one of the project.
"""
import os
import runpy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
os.environ["RUN_WITHOUT_API"] = "1"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))  # to find api/api.py
runpy.run_path(str(PROJECT_ROOT / "dashboard" / "app.py"), run_name="__main__")
