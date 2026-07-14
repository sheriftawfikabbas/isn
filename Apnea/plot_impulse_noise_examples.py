#!/usr/bin/env python3
"""Plot Apnea ECG samples with sparse impulse noise.

The impulse-noise levels are read from an existing impulse-noise run by default,
so the plots match the sweep recorded in impulse_noise_plan.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Iterable

os.environ.setdefault("MPLCONFIGDIR", "/tmp")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from signal_data import apply_window_zscore, load_windowed_npz  # noqa: E402

try:
    import wfdb  # noqa: E402
except Exception:
    wfdb = None


DEFAULT_RUN_ROOT = THIS_DIR / "output" / "impulse_noise_20260602_141156"
DEFAULT_DATASET = THIS_DIR.parent / "data" / "apnea" / "processed" / "apnea_windows.npz"
DEFAULT_RECORD = THIS_DIR.parent / "data" / "apnea" / "raw" / "a01"
CLEAN_COLOR = "0.25"
NOISY_TRACE_COLOR = "#d55e00"
IMPULSE_POINT_COLOR = "#cc79a7"
ANNOTATION_COLOR = "#009e73"


def format_label(label: int) -> str:
    return "with arrythmia" if int(label) == 1 else "without arrythmia"


def format_title_status(label: int, annotation_regions: list[tuple[int, int]]) -> str:
    label_text = format_label(label)
    if int(label) == 1 and annotation_regions:
        return f"window label: {label_text}; annotated event shown"
    if int(label) == 1:
        return f"window label: {label_text}; annotation not found"
    if annotation_regions:
        return f"window label: {label_text}; annotated event below threshold"
    return f"window label: {label_text}; no annotated event in window"


def add_annotation_spans(ax, regions: list[tuple[int, int]], fs: float, start: int = 0, end: int | None = None) -> None:
    shown = False
    end = end if end is not None else max((stop for _, stop in regions), default=0)
    for region_start, region_end in regions:
        span_start = max(region_start, start)
        span_end = min(region_end, end)
        if span_end <= span_start:
            continue
        ax.axvspan(
            span_start / fs,
            span_end / fs,
            color=ANNOTATION_COLOR,
            alpha=0.16,
            linewidth=0,
            label="annotated arrythmia" if not shown else None,
        )
        shown = True


def add_annotation_note(ax, regions: list[tuple[int, int]], fs: float, start: int = 0, end: int | None = None) -> None:
    end = end if end is not None else max((stop for _, stop in regions), default=0)
    visible_regions: list[tuple[int, int]] = []
    for region_start, region_end in regions:
        span_start = max(region_start, start)
        span_end = min(region_end, end)
        if span_end > span_start:
            visible_regions.append((span_start, span_end))

    if not visible_regions:
        ax.text(
            0.012,
            0.92,
            "No annotated arrythmia in this window",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            color="0.25",
            bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.85, "pad": 2.5},
        )
        return

    for idx, (span_start, span_end) in enumerate(visible_regions):
        mid = (span_start + span_end) / 2.0 / fs
        text = f"Annotated arrythmia\n{span_start / fs:.1f}-{span_end / fs:.1f}s"
        ax.text(
            mid,
            0.94,
            text,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=8,
            color=ANNOTATION_COLOR,
            bbox={"facecolor": "white", "edgecolor": ANNOTATION_COLOR, "alpha": 0.9, "pad": 2.5},
            zorder=4 + idx,
        )


def parse_probabilities(text: str) -> list[float]:
    return [float(item.strip()) for item in text.split(",") if item.strip()]


def load_plan(run_root: Path) -> tuple[list[float], float]:
    plan_path = run_root / "impulse_noise_plan.json"
    if not plan_path.exists():
        return [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.01], 5.0
    plan = json.loads(plan_path.read_text())
    probabilities = [float(row["impulse_probability"]) for row in plan]
    amplitudes = {float(row.get("impulse_amplitude", 5.0)) for row in plan}
    if len(amplitudes) != 1:
        raise ValueError(f"Expected one impulse amplitude in {plan_path}, got {sorted(amplitudes)}")
    return probabilities, amplitudes.pop()


def select_sample(y: np.ndarray, sample_index: int | None, label: int | None) -> int:
    if sample_index is not None:
        if sample_index < 0 or sample_index >= len(y):
            raise IndexError(f"--sample-index {sample_index} outside [0, {len(y) - 1}]")
        return int(sample_index)
    if label is not None:
        matches = np.flatnonzero(y == int(label))
        if len(matches) == 0:
            raise ValueError(f"No samples found with label {label}")
        return int(matches[0])
    return 0


def probability_tag(probability: float) -> str:
    return f"{probability:.4f}".replace(".", "p")


def add_impulse_noise(X: np.ndarray, probability: float, amplitude: float, seed: int) -> np.ndarray:
    """Match main.py's sparse bipolar impulse-noise injection."""
    if not 0.0 <= probability <= 1.0:
        raise ValueError("--impulse_noise_probability must be in [0, 1].")
    if amplitude < 0.0:
        raise ValueError("--impulse_noise_amplitude must be non-negative.")
    if probability == 0.0 or amplitude == 0.0:
        return X.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    out = X.astype(np.float32, copy=True)
    flat = out.reshape(-1)
    chunk_size = 1_000_000
    for start in range(0, len(flat), chunk_size):
        chunk = flat[start:start + chunk_size]
        mask = rng.random(len(chunk)) < float(probability)
        count = int(mask.sum())
        if count:
            signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=count)
            chunk[mask] += signs * float(amplitude)
    return out


def make_noisy_samples(
    clean: np.ndarray,
    probabilities: Iterable[float],
    amplitude: float,
    seed: int,
) -> dict[float, np.ndarray]:
    sample_batch = clean[None, :, None].astype(np.float32, copy=False)
    return {
        p: add_impulse_noise(sample_batch, probability=p, amplitude=amplitude, seed=seed)[0, :, 0]
        for p in probabilities
    }


def zscore_1d(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return ((arr - arr.mean()) / (arr.std() + 1e-6)).astype(np.float32)


def load_raw_record_sample(record_base: Path, start_sample: int, n_samples: int, channel: int) -> tuple[np.ndarray, float, int, int]:
    if wfdb is None:
        raise ImportError("wfdb is required for --record-base. Use --dataset-npz instead.")
    rec = wfdb.rdrecord(str(record_base), sampfrom=start_sample, sampto=start_sample + n_samples)
    signal = np.asarray(rec.p_signal, dtype=np.float32)
    if signal.ndim == 1:
        signal = signal[:, None]
    if channel < 0 or channel >= signal.shape[1]:
        raise IndexError(f"--channel {channel} outside [0, {signal.shape[1] - 1}]")
    return signal[:, channel], float(rec.fs), -1, start_sample


def load_apnea_annotation_regions(record_base: Path, window_start: int, n_samples: int, fs: float) -> list[tuple[int, int]]:
    if wfdb is None:
        return []
    ann_path = record_base.with_suffix(".apn")
    if not ann_path.exists():
        return []
    ann = wfdb.rdann(str(record_base), "apn")
    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = list(ann.symbol)
    regions: list[tuple[int, int]] = []
    window_end = int(window_start + n_samples)
    for i, start in enumerate(samples):
        if str(symbols[i]).upper() != "A":
            continue
        stop = int(samples[i + 1]) if i + 1 < len(samples) else int(start + round(60.0 * fs))
        overlap_start = max(int(start), int(window_start))
        overlap_end = min(stop, window_end)
        if overlap_end > overlap_start:
            regions.append((overlap_start - int(window_start), overlap_end - int(window_start)))
    return regions


def load_npz_window_sample(
    dataset_npz: Path,
    sample_index: int | None,
    label: int | None,
    channel: int,
    window_zscore: bool,
) -> tuple[np.ndarray, float, int, int, Path | None, int]:
    bundle = load_windowed_npz(dataset_npz)
    X = bundle.X.astype(np.float32, copy=False)
    y = bundle.y.astype(np.int64, copy=False)
    if window_zscore:
        X = apply_window_zscore(X)
    if channel < 0 or channel >= X.shape[2]:
        raise IndexError(f"--channel {channel} outside [0, {X.shape[2] - 1}]")
    sample_index = select_sample(y, sample_index, label)
    fs = float(bundle.meta.get("fs", 100.0))
    record_base = None
    window_start = 0
    if bundle.groups is not None:
        groups = np.asarray(bundle.groups).astype(str)
        group = str(groups[sample_index])
        window_start = int(np.count_nonzero(groups[:sample_index] == group) * int(bundle.meta.get("stride_size", 0)))
        record_base = THIS_DIR.parent / "data" / "apnea" / "raw" / group
    return X[sample_index, :, channel].astype(np.float32, copy=False), fs, int(y[sample_index]), sample_index, record_base, window_start


def plot_full(
    time_s: np.ndarray,
    clean: np.ndarray,
    noisy_by_probability: dict[float, np.ndarray],
    out_path: Path,
    sample_index: int,
    label: int,
    amplitude: float,
    annotation_regions: list[tuple[int, int]],
    fs: float,
) -> None:
    probabilities = list(noisy_by_probability)
    fig, axes = plt.subplots(
        len(probabilities),
        1,
        figsize=(11, max(2.2, 1.75 * len(probabilities))),
        sharex=True,
        constrained_layout=True,
    )
    if len(probabilities) == 1:
        axes = [axes]

    for ax, probability in zip(axes, probabilities):
        noisy = noisy_by_probability[probability]
        changed_points = np.flatnonzero(np.abs(noisy - clean) > 1e-6)
        changed = int(len(changed_points))
        add_annotation_spans(ax, annotation_regions, fs)
        ax.plot(time_s, clean, color=CLEAN_COLOR, linewidth=0.8, label="clean")
        if probability > 0.0:
            ax.plot(time_s, noisy, color=NOISY_TRACE_COLOR, linewidth=0.65, alpha=0.65, label="noisy trace")
        if len(changed_points):
            ax.scatter(
                time_s[changed_points],
                noisy[changed_points],
                color=IMPULSE_POINT_COLOR,
                s=14,
                zorder=3,
                label="impulse points",
            )
        add_annotation_note(ax, annotation_regions, fs, start=0, end=len(clean))
        ax.set_ylabel(f"p={probability:.4f}\n{changed} pts", rotation=0, ha="right", va="center")
        ax.grid(True, alpha=0.18, linewidth=0.6)
        ax.margins(x=0)

    axes[0].legend(loc="lower right", frameon=False)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(
        f"Impulse-noise ECG sample {sample_index} ({format_title_status(label, annotation_regions)}, amplitude={amplitude:g})",
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_zoom(
    time_s: np.ndarray,
    clean: np.ndarray,
    noisy_by_probability: dict[float, np.ndarray],
    out_path: Path,
    sample_index: int,
    label: int,
    fs: float,
    window_s: float,
    annotation_regions: list[tuple[int, int]],
) -> None:
    if annotation_regions:
        region_start, region_end = annotation_regions[len(annotation_regions) // 2]
        center = int(round((region_start + region_end) / 2.0))
    else:
        nonzero = [p for p in noisy_by_probability if p > 0.0]
        if not nonzero:
            return
        strongest = max(nonzero)
        delta = noisy_by_probability[strongest] - clean
        changed = np.flatnonzero(np.abs(delta) > 1e-6)
        if len(changed) == 0:
            center = len(clean) // 2
        else:
            center = int(changed[len(changed) // 2])
    half = max(1, int(round(window_s * fs / 2.0)))
    start = max(0, center - half)
    end = min(len(clean), center + half)

    probabilities = list(noisy_by_probability)
    fig, axes = plt.subplots(
        len(probabilities),
        1,
        figsize=(11, max(2.2, 1.75 * len(probabilities))),
        sharex=True,
        constrained_layout=True,
    )
    if len(probabilities) == 1:
        axes = [axes]

    for ax, probability in zip(axes, probabilities):
        noisy = noisy_by_probability[probability]
        local_changed = np.flatnonzero(np.abs(noisy[start:end] - clean[start:end]) > 1e-6) + start
        add_annotation_spans(ax, annotation_regions, fs, start=start, end=end)
        ax.plot(time_s[start:end], clean[start:end], color=CLEAN_COLOR, linewidth=1.0, label="clean")
        if probability > 0.0:
            ax.plot(time_s[start:end], noisy[start:end], color=NOISY_TRACE_COLOR, linewidth=0.9, label="noisy trace")
        if len(local_changed):
            ax.scatter(
                time_s[local_changed],
                noisy[local_changed],
                color=IMPULSE_POINT_COLOR,
                s=16,
                zorder=3,
                label="impulse points",
            )
        add_annotation_note(ax, annotation_regions, fs, start=start, end=end)
        ax.set_ylabel(f"p={probability:.4f}", rotation=0, ha="right", va="center")
        ax.grid(True, alpha=0.18, linewidth=0.6)
        ax.margins(x=0)

    axes[0].legend(loc="lower right", frameon=False)
    axes[-1].set_xlabel("time (s)")
    fig.suptitle(
        f"Zoomed impulse-noise view, sample {sample_index} ({format_title_status(label, annotation_regions)})",
        fontsize=12,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Apnea ECG impulse-noise examples.")
    parser.add_argument("--dataset-npz", type=Path, default=None,
                        help=f"Optional windowed NPZ. If omitted, read --record-base. Default NPZ: {DEFAULT_DATASET}")
    parser.add_argument("--record-base", type=Path, default=DEFAULT_RECORD,
                        help="WFDB record base path used when --dataset-npz is omitted.")
    parser.add_argument("--start-sample", type=int, default=0)
    parser.add_argument("--n-samples", type=int, default=3000)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--probabilities", default=None, help="Comma-separated probabilities; overrides run plan.")
    parser.add_argument("--amplitude", type=float, default=None, help="Overrides amplitude from run plan.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-index", type=int, default=None)
    parser.add_argument("--label", type=int, default=1, help="Used only when --sample-index is omitted.")
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--no-window-zscore", action="store_true")
    parser.add_argument("--zoom-seconds", type=float, default=4.0)
    args = parser.parse_args()

    probabilities, plan_amplitude = load_plan(args.run_root)
    if args.probabilities:
        probabilities = parse_probabilities(args.probabilities)
    amplitude = plan_amplitude if args.amplitude is None else float(args.amplitude)
    out_dir = args.out_dir or (args.run_root / "plots")

    if args.dataset_npz is None:
        clean, fs, label, sample_index = load_raw_record_sample(
            args.record_base,
            start_sample=args.start_sample,
            n_samples=args.n_samples,
            channel=args.channel,
        )
        if not args.no_window_zscore:
            clean = zscore_1d(clean)
        sample_index = args.start_sample
        annotation_regions = load_apnea_annotation_regions(args.record_base, args.start_sample, len(clean), fs)
    else:
        clean, fs, label, sample_index, record_base, window_start = load_npz_window_sample(
            args.dataset_npz,
            sample_index=args.sample_index,
            label=args.label,
            channel=args.channel,
            window_zscore=not args.no_window_zscore,
        )
        annotation_regions = (
            load_apnea_annotation_regions(record_base, window_start, len(clean), fs)
            if record_base is not None
            else []
        )
    time_s = np.arange(clean.shape[0], dtype=np.float32) / fs
    noisy = make_noisy_samples(clean, probabilities, amplitude=amplitude, seed=args.seed)

    tag = f"sample_{sample_index}_seed_{args.seed}"
    full_path = out_dir / f"impulse_noise_full_{tag}.png"
    zoom_path = out_dir / f"impulse_noise_zoom_{tag}.png"
    plot_full(time_s, clean, noisy, full_path, sample_index, label, amplitude, annotation_regions, fs)
    plot_zoom(time_s, clean, noisy, zoom_path, sample_index, label, fs, args.zoom_seconds, annotation_regions)

    print(f"Wrote {full_path}")
    print(f"Wrote {zoom_path}")
    if annotation_regions:
        print("Annotated arrythmia regions:")
        for start, end in annotation_regions:
            print(f"  {start / fs:.2f}s to {end / fs:.2f}s")
    else:
        print("Annotated arrythmia regions: none in this window")
    print("Counts by probability:")
    for probability, noisy_sample in noisy.items():
        changed = int(np.count_nonzero(np.abs(noisy_sample - clean) > 1e-6))
        print(f"  p={probability:.4f} ({probability_tag(probability)}): {changed} changed points")


if __name__ == "__main__":
    main()
