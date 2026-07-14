#!/usr/bin/env python3
"""
Prepare a generic windowed NPZ dataset for the spacecraft/server telemetry benchmark.

Input may be either:
  - CSV files with one row per telemetry sample and binary labels
  - generic `.mat` files compatible with the shared CWRU-style helper
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from signal_data import (  # noqa: E402
    build_windows_from_csv,
    build_windows_from_cwru_mat,
    build_windows_from_nab,
    build_windows_from_nasa_smap_msl,
    save_windowed_npz,
)


def _parse_csv_items(text: str):
    return [item.strip() for item in text.split(",") if item.strip()]


def _expand_inputs(items, suffix: str):
    paths = []
    for item in items:
        p = Path(item)
        if p.is_dir():
            paths.extend(sorted(p.rglob(f"*.{suffix}")))
        else:
            paths.append(p)
    return paths


def main() -> int:
    p = argparse.ArgumentParser(description="Prepare spacecraft/server telemetry windows as NPZ.")
    p.add_argument("--input", nargs="+", required=True, help="CWRU .mat files/directories or CSV files/directories.")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--format", choices=["auto", "cwru_mat", "csv", "nasa_smap_msl", "nab"], default="auto")
    p.add_argument("--signal_cols", default="vibration", help="Comma-separated signal columns.")
    p.add_argument("--mat_channels", default="DE", help="Comma-separated CWRU .mat channels: DE,FE,BA.")
    p.add_argument("--label_col", default="label", help="Per-sample binary label column. Use empty string for all-negative.")
    p.add_argument("--group_col", default="", help="Optional subject/device/session column.")
    p.add_argument("--window_size", type=int, default=2048)
    p.add_argument("--stride_size", type=int, default=512)
    p.add_argument("--min_positive_fraction", type=float, default=0.25)
    p.add_argument("--fs", type=float, default=12000.0)
    p.add_argument("--split", choices=["train", "test"], default="test", help="NASA SMAP/MSL split to prepare.")
    p.add_argument("--nab_subset", default="realAWSCloudwatch", help="NAB data subfolder, or empty for all subfolders.")
    p.add_argument("--max_channels", type=int, default=0, help="Optional cap for NASA channels or NAB files; 0 means no cap.")
    args = p.parse_args()

    fmt = str(args.format)
    if fmt == "auto":
        if (Path(args.input[0]) / "nasa_smap_msl").exists() or (Path(args.input[0]) / "data" / "test").exists():
            fmt = "nasa_smap_msl"
        elif (Path(args.input[0]) / "nab").exists() or (Path(args.input[0]) / "labels" / "combined_windows.json").exists():
            fmt = "nab"
        else:
            fmt = ""
    if fmt == "":
        mat_paths = _expand_inputs(args.input, "mat")
        csv_paths = _expand_inputs(args.input, "csv")
        fmt = "cwru_mat" if mat_paths else "csv"
    if fmt == "cwru_mat":
        mat_paths = _expand_inputs(args.input, "mat")
        if not mat_paths:
            raise ValueError("No .mat files found. Check --input or use --format csv for CSV streams.")
        bundle = build_windows_from_cwru_mat(
            mat_paths=mat_paths,
            mat_channels=_parse_csv_items(args.mat_channels),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            dataset_name="spacecraft_telemetry",
            fs=float(args.fs),
        )
    elif fmt == "nasa_smap_msl":
        if len(args.input) != 1:
            raise ValueError("--format nasa_smap_msl expects one root directory.")
        bundle = build_windows_from_nasa_smap_msl(
            root_dir=Path(args.input[0]),
            split=str(args.split),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            max_channels=int(args.max_channels),
        )
    elif fmt == "nab":
        if len(args.input) != 1:
            raise ValueError("--format nab expects one root directory.")
        bundle = build_windows_from_nab(
            root_dir=Path(args.input[0]),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            subset=str(args.nab_subset),
            max_files=int(args.max_channels),
        )
    else:
        csv_paths = _expand_inputs(args.input, "csv")
        if not csv_paths:
            raise ValueError("No CSV files found. Check --input or use --format cwru_mat for CWRU .mat files.")
        bundle = build_windows_from_csv(
            csv_paths=csv_paths,
            signal_cols=_parse_csv_items(args.signal_cols),
            label_col=str(args.label_col),
            group_col=str(args.group_col),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            dataset_name="spacecraft_telemetry",
            fs=float(args.fs),
        )
    out_path = Path(args.out_npz)
    save_windowed_npz(out_path, bundle)
    labels, counts = np.unique(bundle.y, return_counts=True)
    print(json.dumps({
        "out_npz": str(out_path),
        "shape": list(bundle.X.shape),
        "class_counts": {str(int(k)): int(v) for k, v in zip(labels, counts)},
        "meta": bundle.meta,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
