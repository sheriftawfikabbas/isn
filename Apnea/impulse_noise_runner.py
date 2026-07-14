#!/usr/bin/env python3
"""
Impulse-noise sensitivity runner for ISN Apnea.

Sweeps sparse bipolar impulse-noise probabilities across all models on the Apnea benchmark
(30-second ECG windows, subject-grouped 5-fold CV).

Usage:
  python impulse_noise_runner.py [--dry-run] [--python python3] [--output-dir output]
                                 [--models isn,cnn,lstm,gru,transformer]
                                 [--repeats 3] [--impulse-amplitude 5.0]
"""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Experimental design
# ---------------------------------------------------------------------------

# Fixed ISN hyperparameters — match ablation_runner.py so results are
# directly comparable to Groups A/B/J.
BASE_FLAGS = [
    "--tasks", "apnea",
    "--epochs", "5",
    "--patience", "10",
    "--balance_train",
    "--subject_split",
    "--kfold_splits", "5",
    "--isn_tokenizer_kind", "multiscale",
    "--isn_tokenizer_kernels", "31,101,301",
    "--isn_tokenizer_stride", "8",
    "--isn_max_tokens", "256",
    "--kpr_K", "3",
    "--syn_microsteps", "6",
    "--bind_microsteps", "4",
]

# Fraction of z-score-normalised training-signal points shifted by +/- amplitude.
# These levels cover one impulse per 2000 points through one per 100 points.
IMPULSE_PROBABILITIES = [0.0, 0.0005, 0.0010, 0.0025, 0.0050, 0.0100]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def collect_from_summary(path: Path) -> dict:
    """Return flat dict from results_summary.json.

    Keys: {task}_{model}_{metric}_mean / _std
    """
    if path is None or not path.exists():
        return {}
    data = json.loads(path.read_text())
    flat = {}
    for task, model_dict in data.items():
        if not isinstance(model_dict, dict):
            continue
        for model, metrics in model_dict.items():
            if not isinstance(metrics, dict):
                continue
            for metric, stats in metrics.items():
                if isinstance(stats, dict) and "mean" in stats:
                    flat[f"{task}_{model}_{metric}_mean"] = stats["mean"]
                    flat[f"{task}_{model}_{metric}_std"]  = stats["std"]
    return flat


def _mean(vals):
    finite = [v for v in vals if math.isfinite(v)]
    return sum(finite) / len(finite) if finite else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ISN Apnea impulse-noise sensitivity runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter (default: current env)")
    parser.add_argument("--output-dir", default="output",
                        help="Root output directory (default: output/)")
    parser.add_argument("--models", default="isn,cnn,lstm,gru,transformer",
                        help="Models to run at each noise level")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Folds per condition (default: 3; max 5 = full CV)")
    parser.add_argument("--impulse-amplitude", type=float, default=5.0,
                        help="Absolute impulse magnitude after input normalisation (default: 5.0)")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root    = Path(args.output_dir) / f"impulse_noise_{timestamp}"
    summary_csv = run_root / "noise_results.csv"
    summary_md  = run_root / "noise_results.md"

    print(f"Run root   : {run_root}")
    print(f"Conditions : {len(IMPULSE_PROBABILITIES)}  (impulse probabilities)")
    print(f"Models     : {args.models}")
    print(f"Repeats    : {args.repeats}")
    print(f"Dry run    : {args.dry_run}")
    print()

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
        plan = [{"impulse_probability": probability, "impulse_amplitude": args.impulse_amplitude}
                for probability in IMPULSE_PROBABILITIES]
        (run_root / "impulse_noise_plan.json").write_text(json.dumps(plan, indent=2))

    results = []
    total   = len(IMPULSE_PROBABILITIES)

    for idx, probability in enumerate(IMPULSE_PROBABILITIES, 1):
        tag     = f"{probability:.4f}".replace(".", "p")
        out_dir = run_root / f"probability_{tag}"

        cmd = (
            [args.python, "main.py",
             "--dataset_npz", "../data/apnea/processed/apnea_windows.npz",
             "--out_dir", str(out_dir),
             "--repeats", str(args.repeats),
             "--models", args.models]
            + list(BASE_FLAGS)
            + ["--impulse_noise_probability", str(probability),
               "--impulse_noise_amplitude", str(args.impulse_amplitude)]
        )

        print(f"[{idx:02d}/{total}] impulse_probability={probability:.4f}  amplitude={args.impulse_amplitude:g}  models={args.models}")
        print("  " + " ".join(cmd))

        if args.dry_run:
            results.append({"impulse_probability": probability, "impulse_amplitude": args.impulse_amplitude, "status": "dry-run"})
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        t0   = time.time()
        proc = subprocess.run(cmd, cwd=Path(__file__).parent)
        elapsed = time.time() - t0

        status = "ok" if proc.returncode == 0 else f"err:{proc.returncode}"
        summary_path = next(out_dir.rglob("results_summary.json"), None)
        metrics = collect_from_summary(summary_path)

        row = {"impulse_probability": probability, "impulse_amplitude": args.impulse_amplitude,
               "status": status, "elapsed_s": f"{elapsed:.0f}"}
        row.update(metrics)
        results.append(row)
        print(f"  → {status}  ({elapsed:.0f}s)\n")

    if args.dry_run:
        return

    # ── Write CSV ────────────────────────────────────────────────────────────
    if results:
        all_keys = list(dict.fromkeys(k for r in results for k in r))
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for row in results:
                writer.writerow({k: row.get(k, "") for k in all_keys})
        print(f"\nCSV → {summary_csv}")

        # ── Focused markdown: ISN AUPRC + F1 vs baselines ────────────────────
        tasks     = ["apnea"]
        models    = [m.strip() for m in args.models.split(",") if m.strip()]
        baselines = [m for m in models if m != "isn"]

        def fmt(v):
            return f"{v:.4f}" if math.isfinite(v) else "-"

        hdr = ["impulse_probability", "impulse_amplitude", "status", "isn_auprc", "isn_f1"] + [f"{m}_auprc" for m in baselines]
        sep = [":---:" if i == 0 else "---:" for i in range(len(hdr))]
        lines = ["| " + " | ".join(hdr) + " |",
                 "| " + " | ".join(sep) + " |"]
        for row in results:
            isn_auprc = _mean([row.get(f"{t}_isn_auprc_mean", float("nan")) for t in tasks])
            isn_f1    = _mean([row.get(f"{t}_isn_f1_mean",    float("nan")) for t in tasks])
            baseline_cells = [
                fmt(_mean([row.get(f"{t}_{m}_auprc_mean", float("nan")) for t in tasks]))
                for m in baselines
            ]
            cells = [f"{row['impulse_probability']:.4f}", f"{row['impulse_amplitude']:g}",
                     row["status"], fmt(isn_auprc), fmt(isn_f1)] + baseline_cells
            lines.append("| " + " | ".join(cells) + " |")
        summary_md.write_text("\n".join(lines) + "\n")
        print(f"MD  → {summary_md}")

    print("\nDone.")


if __name__ == "__main__":
    main()
