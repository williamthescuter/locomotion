"""Compatibility launcher; the implementation lives with the DSRL modules."""
from pathlib import Path
import runpy
import sys

DSRL_DIR = Path(__file__).resolve().parent / "dsrl"
sys.path.insert(0, str(DSRL_DIR))
runpy.run_path(str(DSRL_DIR / "evaluate_dsrl_candidates.py"), run_name="__main__")
