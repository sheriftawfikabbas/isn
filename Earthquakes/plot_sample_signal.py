#!/usr/bin/env python3
"""Plot sample UCR Earthquakes time-series signals."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = THIS_DIR.parent / "data" / "ucr_earthquakes" / "raw"
os.environ.setdefault("MPLCONFIGDIR", str(THIS_DIR / ".matplotlib_cache"))

import matplotlib.pyplot as plt  # noqa: E402


def load_ucr_txt(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    labels = arr[:, 0].astype(np.int64)
    signals = arr[:, 1:].astype(np.float32)
    return signals, labels


def normalize_signal(x: np.ndarray) -> np.ndarray:
    std = float(x.std())
    if std < 1e-8:
        return x - float(x.mean())
    return (x - float(x.mean())) / std


def select_signal(
    signals: np.ndarray,
    labels: np.ndarray,
    class_label: int | None,
    sample_index: int,
) -> Tuple[np.ndarray, int, int]:
    if class_label is None:
        if sample_index < 0 or sample_index >= len(signals):
            raise IndexError(f"sample_index={sample_index} outside [0, {len(signals) - 1}]")
        return signals[sample_index], int(labels[sample_index]), sample_index

    matches = np.flatnonzero(labels == int(class_label))
    if len(matches) == 0:
        raise ValueError(f"No samples found for class_label={class_label}")
    if sample_index < 0 or sample_index >= len(matches):
        raise IndexError(
            f"sample_index={sample_index} outside [0, {len(matches) - 1}] "
            f"for class_label={class_label}"
        )
    idx = int(matches[sample_index])
    return signals[idx], int(labels[idx]), idx


def main() -> int:
    p = argparse.ArgumentParser(description="Plot a sample Earthquakes signal.")
    p.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument(
        "--overlay_labels",
        action="store_true",
        help="Overlay one sample from label 0 and one sample from label 1.",
    )
    p.add_argument(
        "--class_label",
        type=int,
        default=None,
        help="Optional raw class label to filter by, usually 0 or 1.",
    )
    p.add_argument(
        "--sample_index",
        type=int,
        default=0,
        help="Index within the selected split, or within class_label if provided.",
    )
    p.add_argument("--zscore", action="store_true", help="Plot a per-window z-scored signal.")
    p.add_argument("--out", default="sample_signal.png")
    args = p.parse_args()

    split_name = "TRAIN" if args.split == "train" else "TEST"
    path = Path(args.data_dir) / f"Earthquakes_{split_name}.txt"
    signals, labels = load_ucr_txt(path)

    fig, ax = plt.subplots(figsize=(11, 4))
    if args.overlay_labels:
        colors = {0: "#1f77b4", 1: "#d62728"}
        plotted = []
        for class_label in (0, 1):
            signal, label, absolute_index = select_signal(
                signals,
                labels,
                class_label,
                int(args.sample_index),
            )
            y = normalize_signal(signal) if args.zscore else signal
            x = np.arange(len(y))
            ax.plot(
                x,
                y,
                color=colors[label],
                linewidth=1.3,
                alpha=0.85,
                label=f"label={label}, sample={absolute_index}",
            )
            plotted.append(str(absolute_index))
        ax.set_title(
            f"Earthquakes {args.split} overlay "
            f"(samples {', '.join(plotted)}, length={signals.shape[1]})"
        )
        ax.legend(frameon=False)
    else:
        signal, label, absolute_index = select_signal(
            signals,
            labels,
            args.class_label,
            int(args.sample_index),
        )
        y = normalize_signal(signal) if args.zscore else signal
        x = np.arange(len(y))
        ax.plot(x, y, color="#1f77b4", linewidth=1.4)
        ax.set_title(
            f"Earthquakes {args.split} sample {absolute_index} "
            f"(label={label}, length={len(signal)})"
        )
    ax.set_xlabel("Time step")
    ax.set_ylabel("Z-scored amplitude" if args.zscore else "Amplitude")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
