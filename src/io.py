"""Guard the held-out fold-0 values at the shared file-reader boundary."""
import os
from pathlib import Path
import pandas as pd
from config import FOLD0

def checked(path):
    path = Path(path).resolve()
    if path.is_relative_to(FOLD0.resolve()):
        allowed = {"fig_si1.py", "fig_si3.py", "02_fold0_metrics.py",
                   "table_s1.py", "numbers_for_text.py", "07_si1_event_rows.py"}
        step = os.environ.get("PERSPECTIVE_STEP", "")
        assert step in allowed, f"fold-0 read denied for {step}: {path}"
    return path

def read_parquet(path, *args, **kwargs):
    return pd.read_parquet(checked(path), *args, **kwargs)

def read_csv(path, *args, **kwargs):
    return pd.read_csv(checked(path), *args, **kwargs)
