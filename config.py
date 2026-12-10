"""Input and output paths for analysis of supplied model outputs."""
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("PERSPECTIVE_DATA_ROOT", PACKAGE / "inputs")).expanduser().resolve()
OUTPUT = Path(os.environ.get("PERSPECTIVE_OUTPUT_DIR", PACKAGE / "outputs")).expanduser().resolve()
DATA = ROOT / "data" / "intermediate"
FOLD0 = ROOT / "data" / "fold0"
ASSETS = ROOT / "pipeline" / "04_figures"
FIGURES = OUTPUT / "figures"
TABLES = OUTPUT / "tables"
BUILD = OUTPUT / "audit"
