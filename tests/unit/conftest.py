"""Pytest configuration for unit tests."""

from __future__ import annotations

import os
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")

from attendance_app.ui import ensure_tcl_tk_env  # noqa: E402

ensure_tcl_tk_env()
