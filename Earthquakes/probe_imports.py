#!/usr/bin/env python3
from __future__ import annotations

import os

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(key, "1")

print("start", flush=True)

import numpy  # noqa: E402

print(f"numpy {numpy.__version__}", flush=True)

import sklearn  # noqa: E402

print(f"sklearn {sklearn.__version__}", flush=True)

import torch  # noqa: E402

print(f"torch {torch.__version__}", flush=True)
