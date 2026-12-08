"""Folders used by the notebooks.

Move the data/ folder of the deposit here, or set CD_INDEX_DATA_DIR to wherever it is.
CD_INDEX_FIGURE_DIR sets where the figures are saved (default: figures/).
"""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("CD_INDEX_DATA_DIR", REPO_ROOT / "data"))

DATA_PATH = DATA_ROOT / "sciscinet"                  # main table, cohorts, pruning and S8 tables
SMALL_TEAM_DATA_PATH = DATA_ROOT / "external"        # Wu et al. (2019) data
SMALL_TEAM_PAPER_IDS_PATH = SMALL_TEAM_DATA_PATH
REMOTE_TEAM_DATA_PATH = DATA_ROOT / "external"       # Lin et al. (2023) data
NOBEL_METADATA_PATH = DATA_ROOT / "preprocessing"    # Li et al. (2019) Nobel records
SCISCINET_PAPERS_PATH = DATA_ROOT / "preprocessing"  # SciSciNet paper metadata
REGRESSION_DATA_PATH = REPO_ROOT / "regression_results"
OUTPUT_PATH = Path(os.environ.get("CD_INDEX_FIGURE_DIR", REPO_ROOT / "figures"))

try:
    from local_config import *  # noqa: F401,F403  private overrides, not part of the release
except ImportError:
    pass
