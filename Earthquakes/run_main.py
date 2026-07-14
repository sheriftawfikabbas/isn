#!/usr/bin/env python3
"""Launch main.py with conservative numeric-library thread settings."""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(key, "1")

sys.argv[0] = str(Path(__file__).with_name("main.py"))
runpy.run_path(sys.argv[0], run_name="__main__")
