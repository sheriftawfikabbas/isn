#!/usr/bin/env python3
"""
Noise sensitivity runner for ISN.

Sweeps Gaussian training-noise levels and compares all requested models.
ISN always runs with KPR enabled.

Usage:
  python noise_runner.py [--dry-run] [--python python3] [--output-dir output]
                         [--tasks nsr,af,vt,pvc] [--models svm,rf,cnn,lstm,gru,transformer,isn]
                         [--repeats 3]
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

# Fixed ISN hyperparameters — match the ablation-runner context so results
# are directly comparable to Groups A–J.
BASE_FLAGS = [
    "--tasks", "nsr,af,vt,pvc",
    "--epochs", "5",
    "--patience", "10",
    "--balance_train",
    "--isn_tokenizer_kind", "multiscale",
    "--isn_tokenizer_kernels", "7,15,31",
    "--isn_tokenizer_stride", "2",
    "--isn_max_tokens", "256",
    "--kpr_K", "3",
    "--syn_microsteps", "6",
    "--bind_microsteps", "4",
]

# Absolute noise std applied to z-score-normalised windows (signal std ≈ 1).
# 0.0 = clean baseline; 1.0 = noise amplitude = signal amplitude.
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00]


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
    parser = argparse.ArgumentParser(description="ISN noise sensitivity runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter (default: current env)")
    parser.add_argument("--output-dir", default="output",
                        help="Root output directory (default: output/)")
    parser.add_argument("--tasks", default="nsr,af,vt,pvc",
                        help="Task list passed to main.py")
    parser.add_argument("--models", default="svm,rf,cnn,lstm,gru,transformer,isn",
                        help="Models to run at each noise level (default: all models)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Seeds per condition (default: 3)")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root   = Path(args.output_dir) / f"noise_{timestamp}"
    summary_csv = run_root / "noise_results.csv"
    summary_md  = run_root / "noise_results.md"

    print(f"Run root   : {run_root}")
    print(f"Conditions : {len(NOISE_LEVELS)}  (noise levels)")
    print(f"Models     : {args.models}")
    print(f"Repeats    : {args.repeats}")
    print(f"Dry run    : {args.dry_run}")
    print()

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
        plan = [{"noise_std": std} for std in NOISE_LEVELS]
        (run_root / "noise_plan.json").write_text(json.dumps(plan, indent=2))

    base = list(BASE_FLAGS)
    base[base.index("--tasks") + 1] = args.tasks

    results = []
    total   = len(NOISE_LEVELS)

    for idx, std in enumerate(NOISE_LEVELS, 1):
        tag     = f"{std:.2f}".replace(".", "p")
        out_dir = run_root / f"noise_{tag}"

        cmd = (
            [args.python, "main.py",
             "--mitdb_dir", "../data/mitdb/",
             "--out_dir", str(out_dir),
             "--repeats", str(args.repeats),
             "--models", args.models]
            + base
            + ["--gaussian_noise_std", str(std)]
        )

        print(f"[{idx:02d}/{total}] noise={std:.2f}  models={args.models}")
        print("  " + " ".join(cmd))

        if args.dry_run:
            results.append({"noise_std": std, "status": "dry-run"})
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        t0   = time.time()
        proc = subprocess.run(cmd, cwd=Path(__file__).parent)
        elapsed = time.time() - t0

        status = "ok" if proc.returncode == 0 else f"err:{proc.returncode}"
        summary_path = next(out_dir.rglob("results_summary.json"), None)
        metrics = collect_from_summary(summary_path)

        row = {"noise_std": std, "status": status, "elapsed_s": f"{elapsed:.0f}"}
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

        # ── Focused markdown: ISN AUPRC + F1 vs all other models ─────────────
        tasks   = [t.strip() for t in args.tasks.split(",") if t.strip()]
        models  = [m.strip() for m in args.models.split(",") if m.strip()]
        baselines = [m for m in models if m != "isn"]

        def fmt(v):
            return f"{v:.4f}" if math.isfinite(v) else "-"

        hdr = ["noise_std", "status", "isn_auprc", "isn_f1"] + [f"{m}_auprc" for m in baselines]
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
            cells = [f"{row['noise_std']:.2f}", row["status"],
                     fmt(isn_auprc), fmt(isn_f1)] + baseline_cells
            lines.append("| " + " | ".join(cells) + " |")
        summary_md.write_text("\n".join(lines) + "\n")
        print(f"MD  → {summary_md}")

    print("\nDone.")


if __name__ == "__main__":
    main()
