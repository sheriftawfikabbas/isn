#!/usr/bin/env python3
"""ECG paper entry point: thin wrapper around the canonical ``model/main.py``.

All training logic, models, datasets, ablation machinery and CLI flags live in
``../model/main.py`` (one source of truth shared with every ``<DATASET>/``
benchmark). This shim only:

  * inserts ``../model`` on ``sys.path`` so ``main.py`` and ``isn.py`` resolve
  * injects ECG-paper defaults if the caller didn't supply them
      - ``--rnn_max_len 256``         (paper uses adaptive-pool for GRU/LSTM)
      - ``--use_best_f1_threshold``   (paper picks per-task best-F1 threshold)
  * delegates to ``model.main.main()``

CWD-relative paths (e.g. ``--mitdb_dir ../data/mitdb/``) still resolve against
the directory ``main.py`` was invoked from, so existing job scripts work.
"""
from __future__ import annotations

import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

# Re-export everything from model/main.py so external scripts that ``import main``
# from ECG/ continue to see the same symbols.
from main import *  # noqa: F401,F403,E402
from main import main as _isn_main  # noqa: E402


# ECG-paper defaults injected only when the caller didn't already set them.
ECG_PAPER_DEFAULTS = [
    ("--rnn_max_len", "256"),               # value flag
    ("--use_best_f1_threshold", None),      # store_true flag (no value)
]


def _augment_argv() -> None:
    for flag, value in ECG_PAPER_DEFAULTS:
        if flag in sys.argv:
            continue
        sys.argv.append(flag)
        if value is not None:
            sys.argv.append(value)


def main() -> int:  # noqa: F811 — overrides the imported main
    _augment_argv()
    return _isn_main()


if __name__ == "__main__":
    raise SystemExit(main())
