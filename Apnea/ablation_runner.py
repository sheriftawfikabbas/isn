#!/usr/bin/env python3
"""
Ablation runner for ISN Apnea.

Mirrors model/ablation_runner.py but targets the Apnea benchmark:
  - Single task (apnea), subject-grouped 5-fold CV
  - Longer tokenizer kernels and stride suited to 30-second ECG windows
  - Groups A (OFAT component ablation) and J (KPR on/off) are the primary
    interest: do the same components matter as on MIT-BIH, and does KPR
    contribute more on this noisier/longer-context task?

Usage:
  python ablation_runner.py [--dry-run] [--groups A,J] [--repeats 3]
                            [--python python3]
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path

# ---------------------------------------------------------------------------
# Base flags shared by all Apnea ablation runs
# ---------------------------------------------------------------------------
BASE_FLAGS = [
    "--tasks", "apnea",
    "--models", "isn",
    "--epochs", "5",
    "--patience", "10",
    "--balance_train",
    "--subject_split",
    "--kfold_splits", "5",
    "--isn_tokenizer_kind", "multiscale",
    "--isn_tokenizer_kernels", "31,101,301",
    "--isn_tokenizer_stride", "8",
    "--isn_max_tokens", "256",
]

# ---------------------------------------------------------------------------
# Ablation groups
# ---------------------------------------------------------------------------
def build_ablation_configs():
    configs = []

    # ── A  Component ablation (OFAT) ───────────────────────────────────────
    components = [
        ("kpr_mixture",      "--no-isn_kpr_mixture"),
        ("residual_branch",  "--no-isn_residual_branch"),
        ("channel_attn",     "--no-isn_channel_attention"),
        ("temporal_readout", "--no-isn_temporal_readout"),
    ]
    for name, flag in components:
        configs.append(("A", f"A_no_{name}", [flag]))

    configs.append(("A", "A_no_all_components",
                    [f for _, f in components]))

    # ── B  KPR cascade depth ───────────────────────────────────────────────
    for k in [1, 2, 3, 4, 5]:
        configs.append(("B", f"B_kpr_K{k}", ["--kpr_K", str(k)]))

    # ── J  KPR disabled completely (single control config) ────────────────
    configs.append((
        "J",
        "J_no_kpr",
        [
            "--no-isn_kpr_enabled",
            "--ablation_grid", '{"isn_kpr_enabled":[false]}',
        ],
    ))

    return configs


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_summary(run_dir: Path):
    for p in run_dir.rglob("results_summary.json"):
        return p
    return None


def collect_metrics(summary_path: Path):
    if summary_path is None or not summary_path.exists():
        return {}
    data = json.loads(summary_path.read_text())
    flat = {}
    for task, metrics in data.items():
        if isinstance(metrics, dict):
            for metric, val in metrics.items():
                flat[f"{task}_{metric}"] = val
    return flat


def collect_test_predictions(run_root: Path, out_path: Path) -> int:
    """Merge repeat-level test prediction CSVs into one ablation-level CSV."""
    prediction_paths = sorted(
        p for p in run_root.rglob("test_predictions.csv")
        if p.resolve() != out_path.resolve()
    )
    rows_written = 0
    fieldnames = None
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        writer = None
        for path in prediction_paths:
            with open(path, "r", newline="", encoding="utf-8") as in_f:
                reader = csv.DictReader(in_f)
                if reader.fieldnames is None:
                    continue
                extra = ["ablation_config", "prediction_file"]
                if fieldnames is None:
                    fieldnames = extra + list(reader.fieldnames)
                    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
                    writer.writeheader()
                for row in reader:
                    merged = {
                        "ablation_config": path.parents[3].name if len(path.parents) > 3 else "",
                        "prediction_file": str(path),
                    }
                    merged.update(row)
                    writer.writerow({k: merged.get(k, "") for k in fieldnames})
                    rows_written += 1
    if fieldnames is None:
        out_path.write_text("", encoding="utf-8")
    return rows_written


def write_signal_plot_manifest(run_root: Path, out_path: Path) -> int:
    plot_paths = sorted(run_root.rglob("test_signal_plots/*.png"))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["plot_file", "repeat_dir", "ablation_config"])
        writer.writeheader()
        for path in plot_paths:
            writer.writerow({
                "plot_file": str(path),
                "repeat_dir": str(path.parent.parent),
                "ablation_config": path.parents[4].name if len(path.parents) > 4 else "",
            })
    return len(plot_paths)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="ISN Apnea ablation runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--groups", default="",
                        help="Comma-separated group IDs to run, e.g. A,J "
                             "(default: all)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Folds per config (default: 3; max 5 = full CV)")
    parser.add_argument("--tag", default="",
                        help="Optional tag appended to output directory name")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter to use (default: current env)")
    parser.add_argument("--output-dir", default="output",
                        help="Root output directory (default: output/)")
    args = parser.parse_args()

    allowed_groups = set(g.strip().upper() for g in args.groups.split(",") if g.strip())

    all_configs = build_ablation_configs()
    if allowed_groups:
        all_configs = [(g, n, f) for g, n, f in all_configs if g in allowed_groups]

    if not all_configs:
        print("No configs match the selected groups. Exiting.")
        sys.exit(0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag  = f"ablation_{timestamp}" + (f"_{args.tag}" if args.tag else "")
    run_root = Path(args.output_dir) / run_tag
    summary_csv = run_root / "ablation_results.csv"
    summary_md  = run_root / "ablation_results.md"

    print(f"Run tag      : {run_tag}")
    print(f"Configs      : {len(all_configs)}")
    print(f"Repeats/fold : {args.repeats}")
    print(f"Dry run      : {args.dry_run}")
    print()

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
        plan = [{"group": g, "name": n} for g, n, _ in all_configs]
        (run_root / "ablation_plan.json").write_text(json.dumps(plan, indent=2))

    results = []
    total = len(all_configs)

    for idx, (group, name, extra) in enumerate(all_configs, 1):
        flags = list(BASE_FLAGS) + extra

        # Deduplicate: later values win for single-value flags
        deduped = []
        i = 0
        while i < len(flags):
            token = flags[i]
            if token.startswith("--") and i + 1 < len(flags) and not flags[i + 1].startswith("--"):
                deduped.append(token)
                deduped.append(flags[i + 1])
                i += 2
            else:
                deduped.append(token)
                i += 1

        cfg_dir = run_root / name
        cmd = [
            args.python, "main.py",
            "--ablation",
            "--ablation_repeats", str(args.repeats),
            "--ablation_score_model", "isn",
            "--ablation_score_metric", "auprc",
            "--out_dir", str(cfg_dir),
            "--dataset_npz", "../data/apnea/processed/apnea_windows.npz",
            "--export_test_predictions",
            "--plot_test_signals",
        ] + deduped

        print(f"[{idx:02d}/{total}] {name}")
        print("  " + " ".join(cmd))

        if args.dry_run:
            results.append({"group": group, "name": name, "status": "dry-run"})
            continue

        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "overrides.json").write_text(json.dumps(extra))

        t0 = time.time()
        proc = subprocess.run(cmd, cwd=Path(__file__).parent)
        elapsed = time.time() - t0

        status = "ok" if proc.returncode == 0 else f"err:{proc.returncode}"
        summary_path = find_summary(cfg_dir)
        metrics = collect_metrics(summary_path)
        row = {"group": group, "name": name, "status": status,
               "elapsed_s": f"{elapsed:.0f}"}
        row.update(metrics)
        results.append(row)
        print(f"  → {status}  ({elapsed:.0f}s)\n")

    if args.dry_run:
        return

    # ── Write CSV ────────────────────────────────────────────────────────
    if results:
        all_keys = list(dict.fromkeys(k for r in results for k in r))
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
            writer.writeheader()
            for row in results:
                writer.writerow({k: row.get(k, "") for k in all_keys})
        print(f"\nCSV  → {summary_csv}")

        metric_cols = [k for k in all_keys
                       if k not in ("group", "name", "status", "elapsed_s")]
        header = ["group", "name", "status"] + metric_cols
        sep    = [":---:"] + ["---"] * (len(header) - 1)
        lines  = ["| " + " | ".join(header) + " |",
                  "| " + " | ".join(sep)    + " |"]
        for row in results:
            cells = [str(row.get(h, "")) for h in header]
            lines.append("| " + " | ".join(cells) + " |")
        summary_md.write_text("\n".join(lines) + "\n")
        print(f"MD   → {summary_md}")

    merged_predictions = run_root / "test_predictions.csv"
    n_prediction_rows = collect_test_predictions(run_root, merged_predictions)
    print(f"PRED → {merged_predictions}  ({n_prediction_rows} rows)")

    plot_manifest = run_root / "test_signal_plot_manifest.csv"
    n_plots = write_signal_plot_manifest(run_root, plot_manifest)
    print(f"PLOTS→ repeat-level test_signal_plots folders  ({n_plots} PNGs; manifest {plot_manifest})")

    print("\nDone.")


if __name__ == "__main__":
    main()
