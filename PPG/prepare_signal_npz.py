#!/usr/bin/env python3
"""
Prepare a generic windowed NPZ dataset for the PPG benchmark.

Input may be either:
  - PPG-DaLiA `.zip` or extracted `.pkl` files
  - CSV files with one row per sample and binary per-sample labels
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from signal_data import build_windows_from_csv, build_windows_from_ppg_dalia, save_windowed_npz  # noqa: E402


def _parse_csv_items(text: str):
    return [item.strip() for item in text.split(",") if item.strip()]


def _expand_inputs(items, suffixes):
    paths = []
    suffixes = tuple(s.lower() for s in suffixes)
    for item in items:
        p = Path(item)
        if p.is_dir():
            for suffix in suffixes:
                paths.extend(sorted(p.rglob(f"*{suffix}")))
        elif p.suffix.lower() in suffixes:
            paths.append(p)
    return paths


def main() -> int:
    p = argparse.ArgumentParser(description="Prepare PPG windows as NPZ.")
    p.add_argument("--input", nargs="+", required=True, help="PPG-DaLiA zip/pkl files/directories or CSV files/directories.")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--format", choices=["auto", "ppg_dalia", "csv"], default="auto")
    p.add_argument("--signal_cols", default="ppg", help="Comma-separated signal columns.")
    p.add_argument("--label_col", default="label", help="Per-sample binary label column. Use empty string for all-negative.")
    p.add_argument("--group_col", default="", help="Optional subject/device/session column.")
    p.add_argument("--hr_threshold", type=float, default=100.0, help="PPG-DaLiA positive label threshold in bpm.")
    p.add_argument("--window_size", type=int, default=512)
    p.add_argument("--stride_size", type=int, default=128)
    p.add_argument("--min_positive_fraction", type=float, default=0.25)
    p.add_argument("--fs", type=float, default=64.0)
    args = p.parse_args()

    fmt = str(args.format)
    if fmt == "auto":
        raw_paths = _expand_inputs(args.input, [".zip", ".pkl"])
        fmt = "ppg_dalia" if raw_paths else "csv"
    if fmt == "ppg_dalia":
        raw_paths = _expand_inputs(args.input, [".zip", ".pkl"])
        if not raw_paths:
            raise ValueError("No PPG-DaLiA .zip/.pkl files found. Check --input or use --format csv.")
        bundle = build_windows_from_ppg_dalia(
            input_paths=raw_paths,
            channels=_parse_csv_items(args.signal_cols),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            hr_threshold=float(args.hr_threshold),
            dataset_name="ppg",
            fs=float(args.fs),
        )
    else:
        csv_paths = _expand_inputs(args.input, [".csv"])
        if not csv_paths:
            raise ValueError("No CSV files found. Check --input or use --format ppg_dalia for PPG-DaLiA raw files.")
        bundle = build_windows_from_csv(
            csv_paths=csv_paths,
            signal_cols=_parse_csv_items(args.signal_cols),
            label_col=str(args.label_col),
            group_col=str(args.group_col),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            dataset_name="ppg",
            fs=float(args.fs),
        )
    out_path = Path(args.out_npz)
    save_windowed_npz(out_path, bundle)
    print(json.dumps({
        "out_npz": str(out_path),
        "shape": list(bundle.X.shape),
        "n_pos": int((bundle.y == 1).sum()),
        "n_neg": int((bundle.y == 0).sum()),
        "meta": bundle.meta,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
