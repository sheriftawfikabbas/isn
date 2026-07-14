#!/usr/bin/env python3
"""
Prepare a generic windowed NPZ dataset for the apnea benchmark.

Input may be either:
  - PhysioNet Apnea-ECG WFDB records
  - CSV files with one row per sample and binary per-sample labels
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from signal_data import build_windows_from_apnea_ecg, build_windows_from_csv, save_windowed_npz  # noqa: E402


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


def _record_bases_from_inputs(items):
    bases = []
    seen = set()
    for hea in _expand_inputs(items, [".hea"]):
        if not re.fullmatch(r"[abc]\d\d", hea.stem):
            continue
        base = hea.with_suffix("")
        key = str(base)
        if key not in seen:
            seen.add(key)
            bases.append(base)
    return bases


def main() -> int:
    p = argparse.ArgumentParser(description="Prepare apnea windows as NPZ.")
    p.add_argument("--input", nargs="+", required=True, help="Apnea-ECG record directories/files or CSV files/directories.")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--format", choices=["auto", "apnea_ecg", "csv"], default="auto")
    p.add_argument("--signal_cols", default="airflow", help="Comma-separated signal columns.")
    p.add_argument("--label_col", default="label", help="Per-sample binary label column. Use empty string for all-negative.")
    p.add_argument("--group_col", default="", help="Optional subject/device/session column.")
    p.add_argument("--window_size", type=int, default=3000)
    p.add_argument("--stride_size", type=int, default=500)
    p.add_argument("--min_positive_fraction", type=float, default=0.25)
    p.add_argument("--fs", type=float, default=100.0)
    args = p.parse_args()

    fmt = str(args.format)
    if fmt == "auto":
        record_bases = _record_bases_from_inputs(args.input)
        fmt = "apnea_ecg" if record_bases else "csv"
    if fmt == "apnea_ecg":
        record_bases = _record_bases_from_inputs(args.input)
        if not record_bases:
            raise ValueError("No Apnea-ECG .hea records found. Check --input or use --format csv.")
        bundle = build_windows_from_apnea_ecg(
            record_bases=record_bases,
            signal_cols=_parse_csv_items(args.signal_cols),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            dataset_name="apnea",
            fs=float(args.fs),
        )
    else:
        csv_paths = _expand_inputs(args.input, [".csv"])
        if not csv_paths:
            raise ValueError("No CSV files found. Check --input or use --format apnea_ecg for Apnea-ECG records.")
        bundle = build_windows_from_csv(
            csv_paths=csv_paths,
            signal_cols=_parse_csv_items(args.signal_cols),
            label_col=str(args.label_col),
            group_col=str(args.group_col),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            min_positive_fraction=float(args.min_positive_fraction),
            dataset_name="apnea",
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
