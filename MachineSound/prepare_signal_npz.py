#!/usr/bin/env python3
"""
Prepare a generic windowed NPZ dataset for the machine-sound benchmark.

Input may be either:
  - DCASE/MIMII-style WAV files named normal_*.wav and anomaly_*.wav
  - CSV files with one row per audio frame/window and binary labels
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

from signal_data import build_windows_from_csv, build_windows_from_cwru_mat, build_windows_from_dcase_wav, save_windowed_npz  # noqa: E402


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
    p = argparse.ArgumentParser(description="Prepare machine-sound windows/features as NPZ.")
    p.add_argument("--input", nargs="+", required=True, help="WAV, CWRU .mat, or CSV files/directories.")
    p.add_argument("--out_npz", required=True)
    p.add_argument("--format", choices=["auto", "dcase_wav", "cwru_mat", "csv"], default="auto")
    p.add_argument("--signal_cols", default="vibration", help="Comma-separated signal columns.")
    p.add_argument("--mat_channels", default="DE", help="Comma-separated CWRU .mat channels: DE,FE,BA.")
    p.add_argument("--label_col", default="label", help="Per-sample binary label column. Use empty string for all-negative.")
    p.add_argument("--group_col", default="", help="Optional subject/device/session column.")
    p.add_argument("--window_size", type=int, default=2048)
    p.add_argument("--stride_size", type=int, default=512)
    p.add_argument("--min_positive_fraction", type=float, default=0.25)
    p.add_argument("--audio_frame_size", type=int, default=1024)
    p.add_argument("--audio_hop_size", type=int, default=512)
    p.add_argument("--fs", type=float, default=12000.0)
    args = p.parse_args()

    fmt = str(args.format)
    if fmt == "auto":
        wav_paths = _expand_inputs(args.input, "wav")
        mat_paths = _expand_inputs(args.input, "mat")
        csv_paths = _expand_inputs(args.input, "csv")
        fmt = "dcase_wav" if wav_paths else ("cwru_mat" if mat_paths else "csv")
    if fmt == "dcase_wav":
        wav_paths = _expand_inputs(args.input, "wav")
        if not wav_paths:
            raise ValueError("No WAV files found. Check --input or use --format csv for precomputed features.")
        bundle = build_windows_from_dcase_wav(
            wav_paths=wav_paths,
            window_size=int(args.window_size),
            audio_frame_size=int(args.audio_frame_size),
            audio_hop_size=int(args.audio_hop_size),
            dataset_name="machine_sound",
        )
    if fmt == "cwru_mat":
        mat_paths = _expand_inputs(args.input, "mat")
        if not mat_paths:
            raise ValueError("No .mat files found. Check --input or use --format csv for CSV streams.")
        bundle = build_windows_from_cwru_mat(
            mat_paths=mat_paths,
            mat_channels=_parse_csv_items(args.mat_channels),
            window_size=int(args.window_size),
            stride_size=int(args.stride_size),
            dataset_name="machine_sound",
            fs=float(args.fs),
        )
    elif fmt == "csv":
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
            dataset_name="machine_sound",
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
