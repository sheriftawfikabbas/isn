"""
Ablation runner for ISN.

Usage:
  python ablation_runner.py [--dry-run] [--groups A,B,C] [--repeats N]
                            [--tasks nsr,af,vt,pvc] [--tag mytag]
                            [--python python]
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path

# ---------------------------------------------------------------------------
# Base flags shared by all runs
# ---------------------------------------------------------------------------
BASE_FLAGS = [
    "--tasks", "nsr,af,vt,pvc",
    "--models", "isn",
    "--epochs", "5",
    "--patience", "10",
    "--balance_train",
    "--isn_tokenizer_kind", "multiscale",
    "--isn_tokenizer_kernels", "7,15,31",
    "--isn_tokenizer_stride", "2",
    "--isn_max_tokens", "256",
]

# Absolute Gaussian noise std applied to z-score-normalised windows.
NOISE_LEVELS = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00, 2.00]

# ---------------------------------------------------------------------------
# Ablation groups
# Each entry: (group_id, config_name, extra_flags_list)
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

    # All-off: every component disabled
    configs.append(("A", "A_no_all_components",
                    [f for _, f in components]))

    # ── B  KPR cascade depth ───────────────────────────────────────────────
    for k in [1, 2, 3, 4, 5]:
        configs.append(("B", f"B_kpr_K{k}", ["--kpr_K", str(k)]))

    # ── C  Receptor count ──────────────────────────────────────────────────
    for r in [4, 8, 16, 32]:
        configs.append(("C", f"C_syn_R{r}", ["--syn_R", str(r)]))

    # ── D  Lattice size ────────────────────────────────────────────────────
    for hw in [(4, 4), (8, 8), (12, 12), (16, 16)]:
        h, w = hw
        configs.append(("D", f"D_lattice_{h}x{w}",
                        ["--syn_H", str(h), "--syn_W", str(w)]))

    # ── E  Tokenizer kind & kernel sets ────────────────────────────────────
    tokenizer_variants = [
        ("conv",       "conv",       ""),
        ("cnn",        "cnn",        ""),
        ("ms_7_15_31", "multiscale", "7,15,31"),
        ("ms_7_31_101","multiscale", "7,31,101"),
        ("ms_5_11_51", "multiscale", "5,11,51"),
    ]
    for tag, kind, kernels in tokenizer_variants:
        flags = ["--isn_tokenizer_kind", kind,
                 "--isn_tokenizer_stride", "2"]
        if kernels:
            flags += ["--isn_tokenizer_kernels", kernels]
        # Override the base kernels flag for non-multiscale variants by
        # NOT inheriting it; we rebuild the token-related portion entirely.
        configs.append(("E", f"E_tok_{tag}", flags))

    # ── F  Max tokens ──────────────────────────────────────────────────────
    for mt in [64, 128, 256, 512]:
        configs.append(("F", f"F_max_tokens_{mt}",
                        ["--isn_max_tokens", str(mt)]))

    # ── G  Token dimension ─────────────────────────────────────────────────
    for td in [32, 64, 128]:
        configs.append(("G", f"G_token_dim_{td}",
                        ["--isn_token_dim", str(td)]))

    # ── H  Binding microsteps ──────────────────────────────────────────────
    for bm in [2, 4, 6, 8]:
        configs.append(("H", f"H_bind_micro_{bm}",
                        ["--bind_microsteps", str(bm)]))

    # ── I  Synapse microsteps ──────────────────────────────────────────────
    for sm in [2, 4, 6, 8]:
        configs.append(("I", f"I_syn_micro_{sm}",
                        ["--syn_microsteps", str(sm)]))

    # ── J  KPR disabled completely (single control config) ────────────────
    configs.append((
        "J",
        "J_no_kpr",
        [
            "--no-isn_kpr_enabled",
            "--ablation_grid", '{"isn_kpr_enabled":[false]}',
        ],
    ))

    return configs  # list of (group, name, extra_flags)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def merge_flags(base, extra, group):
    """Merge base flags with per-config extras.

    Group E overrides the tokenizer flags entirely; we strip the base
    tokenizer flags and replace them with the config's own values.
    """
    if group == "E":
        stripped = []
        skip_next = False
        tokenizer_keys = {
            "--isn_tokenizer_kind", "--isn_tokenizer_kernels",
            "--isn_tokenizer_stride", "--isn_max_tokens",
        }
        i = 0
        while i < len(base):
            flag = base[i]
            if flag in tokenizer_keys:
                i += 2  # skip flag + value
                continue
            stripped.append(flag)
            i += 1
        return stripped + extra
    return base + extra


def strip_flag_value(flags, keys):
    """Remove single-value flags and their values from a flat argv list."""
    out = []
    i = 0
    while i < len(flags):
        if flags[i] in keys:
            i += 2
            continue
        out.append(flags[i])
        i += 1
    return out


def strip_ablation_only_flags(flags):
    value_keys = {
        "--ablation_grid",
        "--ablation_grid_path",
        "--ablation_max_configs",
        "--ablation_tag",
        "--ablation_repeats",
        "--ablation_seed_list",
        "--ablation_score_model",
        "--ablation_score_metric",
        "--ablation_budget_delta",
        "--ablation_budget_min_repeats",
    }
    bool_keys = {"--ablation", "--ablation_budget"}
    out = []
    i = 0
    while i < len(flags):
        if flags[i] in value_keys:
            i += 2
            continue
        if flags[i] in bool_keys:
            i += 1
            continue
        out.append(flags[i])
        i += 1
    return out


def find_summary(run_dir: Path):
    """Return the first results_summary.json found under run_dir."""
    for p in run_dir.rglob("results_summary.json"):
        return p
    return None


def parse_noise_levels(text: str):
    if not text:
        return list(NOISE_LEVELS)
    levels = sorted({float(item) for item in text.split(",") if item.strip()})
    if not levels:
        raise ValueError("--noise-levels did not contain any numeric values")
    return levels


def condition_label(group: str, name: str) -> str:
    if group == "BASE":
        return "kpr"
    if name == "J_no_kpr":
        return "nokpr"
    return name


def collect_model_summary(summary_path: Path):
    """Return flat keys from direct-run results_summary.json.

    Keys: {task}_{model}_{metric}_mean / _std
    """
    if summary_path is None or not summary_path.exists():
        return {}
    data = json.loads(summary_path.read_text())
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
                    flat[f"{task}_{model}_{metric}_std"] = stats["std"]
    return flat


def mean_metric(row, tasks, model, metric):
    vals = [
        row.get(f"{task}_{model}_{metric}_mean", float("nan"))
        for task in tasks
    ]
    vals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
    return sum(vals) / len(vals) if vals else float("nan")


def fmt_float(value):
    return f"{value:.4f}" if math.isfinite(value) else "-"


def collect_metrics(summary_path: Path):
    """Return a flat dict of key metrics from results_summary.json."""
    if summary_path is None or not summary_path.exists():
        return {}
    data = json.loads(summary_path.read_text())
    # Structure: {task: {metric: value, ...}, ...}
    flat = {}
    for task, metrics in data.items():
        if isinstance(metrics, dict):
            for metric, val in metrics.items():
                flat[f"{task}_{metric}"] = val
    return flat


def run_noise_ablation(args, all_configs, base):
    levels = parse_noise_levels(args.noise_levels)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    models = [m.strip() for m in args.noise_models.split(",") if m.strip()]
    if "isn" not in models:
        models.append("isn")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = f"noise_{timestamp}" + (f"_{args.tag}" if args.tag else "")
    run_root = Path(args.output_dir) / run_tag
    summary_csv = run_root / "noise_results.csv"
    summary_md = run_root / "noise_results.md"

    # Match the older KPR/no-KPR output by always including the full ISN
    # condition as the reference row in noise mode.
    noise_configs = [("BASE", "full_isn", [])] + all_configs

    print(f"Run root   : {run_root}")
    print(f"Conditions : {len(levels) * len(noise_configs)}  ({len(levels)} noise levels x {len(noise_configs)} configs)")
    print(f"Models     : {','.join(models)}")
    print(f"Repeats    : {args.repeats}")
    print(f"Dry run    : {args.dry_run}")
    print()

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
        plan = [
            {
                "noise_std": std,
                "group": group,
                "name": name,
                "ablation": condition_label(group, name),
            }
            for std in levels
            for group, name, _ in noise_configs
        ]
        (run_root / "noise_plan.json").write_text(json.dumps(plan, indent=2))

    results = []
    total = len(levels) * len(noise_configs)
    idx = 0
    for std in levels:
        tag = f"{std:.2f}".replace(".", "p")
        for group, name, extra in noise_configs:
            idx += 1
            label = condition_label(group, name)
            flags = strip_ablation_only_flags(merge_flags(base, extra, group))
            out_dir = run_root / f"noise_{tag}_{label}"
            cmd = [
                args.python, "main.py",
                "--mitdb_dir", "../data/mitdb/",
                "--out_dir", str(out_dir),
                "--repeats", str(args.repeats),
                "--models", ",".join(models),
            ] + flags + ["--gaussian_noise_std", str(std)]

            print(f"[{idx:02d}/{total}] noise={std:.2f}  ablation={label}")
            print("  " + " ".join(cmd))

            if args.dry_run:
                results.append({
                    "noise_std": std,
                    "group": group,
                    "name": name,
                    "ablation": label,
                    "status": "dry-run",
                })
                continue

            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "overrides.json").write_text(json.dumps(extra))
            t0 = time.time()
            proc = subprocess.run(cmd, cwd=Path(__file__).parent)
            elapsed = time.time() - t0

            status = "ok" if proc.returncode == 0 else f"err:{proc.returncode}"
            summary_path = find_summary(out_dir)
            row = {
                "noise_std": std,
                "group": group,
                "name": name,
                "ablation": label,
                "status": status,
                "elapsed_s": f"{elapsed:.0f}",
            }
            row.update(collect_model_summary(summary_path))
            results.append(row)
            print(f"  -> {status}  ({elapsed:.0f}s)\n")

    if args.dry_run:
        return

    if not results:
        return

    all_keys = list(dict.fromkeys(k for r in results for k in r))
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k, "") for k in all_keys})
    print(f"\nCSV  -> {summary_csv}")

    baselines = [m for m in models if m != "isn"]
    header = ["noise_std", "ablation", "status", "isn_auprc", "isn_f1"]
    header += [f"{m}_auprc" for m in baselines]
    header += ["auprc_gap", "f1_gap"]
    sep = [":---:" if i == 0 else "---:" for i in range(len(header))]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
    ]

    base_by_noise = {}
    for row in results:
        if row.get("ablation") == "kpr":
            base_by_noise[float(row["noise_std"])] = row

    for row in results:
        noise_std = float(row["noise_std"])
        isn_auprc = mean_metric(row, tasks, "isn", "auprc")
        isn_f1 = mean_metric(row, tasks, "isn", "f1")
        cells = [f"{noise_std:.2f}", row["ablation"], row["status"], fmt_float(isn_auprc), fmt_float(isn_f1)]
        cells.extend(fmt_float(mean_metric(row, tasks, model, "auprc")) for model in baselines)
        base_row = base_by_noise.get(noise_std)
        if base_row is not None and row.get("ablation") != "kpr":
            base_auprc = mean_metric(base_row, tasks, "isn", "auprc")
            base_f1 = mean_metric(base_row, tasks, "isn", "f1")
            cells.append(f"{isn_auprc - base_auprc:+.4f}" if math.isfinite(isn_auprc - base_auprc) else "-")
            cells.append(f"{isn_f1 - base_f1:+.4f}" if math.isfinite(isn_f1 - base_f1) else "-")
        else:
            cells.extend(["", ""])
        lines.append("| " + " | ".join(cells) + " |")
    summary_md.write_text("\n".join(lines) + "\n")
    print(f"MD   -> {summary_md}")
    print("\nDone.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="ISN ablation runner")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print commands without executing")
    parser.add_argument("--groups", default="",
                        help="Comma-separated group IDs to run, e.g. A,B,C "
                             "(default: all)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="Number of seeds per config (default: 3)")
    parser.add_argument("--tasks", default="nsr,af,vt,pvc",
                        help="Task list passed to main.py")
    parser.add_argument("--tag", default="",
                        help="Optional tag appended to output directory name")
    parser.add_argument("--python", default=sys.executable,
                        help="Python interpreter to use (default: current env)")
    parser.add_argument("--output-dir", default="output",
                        help="Root output directory (default: output/)")
    parser.add_argument("--noise", action="store_true",
                        help="Run selected ablation configs across Gaussian noise levels.")
    parser.add_argument("--noise-levels", default="",
                        help="Comma-separated noise std values for --noise "
                             f"(default: {','.join(str(x) for x in NOISE_LEVELS)})")
    parser.add_argument("--noise-models", default="svm,rf,cnn,lstm,gru,transformer,isn",
                        help="Models for --noise direct runs "
                             "(default: svm,rf,cnn,lstm,gru,transformer,isn)")
    args = parser.parse_args()

    allowed_groups = set(g.strip().upper() for g in args.groups.split(",") if g.strip())

    all_configs = build_ablation_configs()
    if allowed_groups:
        all_configs = [(g, n, f) for g, n, f in all_configs if g in allowed_groups]

    if not all_configs:
        print("No configs match the selected groups. Exiting.")
        sys.exit(0)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = f"ablation_{timestamp}" + (f"_{args.tag}" if args.tag else "")
    run_root = Path(args.output_dir) / run_tag
    summary_csv = run_root / "ablation_results.csv"
    summary_md  = run_root / "ablation_results.md"

    # Override tasks in BASE_FLAGS
    base = list(BASE_FLAGS)
    ti = base.index("--tasks")
    base[ti + 1] = args.tasks

    if args.noise:
        noise_base = strip_flag_value(base, {"--models"})
        run_noise_ablation(args, all_configs, noise_base)
        return

    print(f"Run tag      : {run_tag}")
    print(f"Configs      : {len(all_configs)}")
    print(f"Repeats/seed : {args.repeats}")
    print(f"Dry run      : {args.dry_run}")
    print()

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
        plan = [{"group": g, "name": n} for g, n, _ in all_configs]
        (run_root / "ablation_plan.json").write_text(json.dumps(plan, indent=2))

    results = []
    total = len(all_configs)

    for idx, (group, name, extra) in enumerate(all_configs, 1):
        flags = merge_flags(base, extra, group)

        # Deduplicate flags: later values win for single-value flags
        # (handles Group E overriding tokenizer flags)
        deduped = []
        seen_keys = {}
        i = 0
        while i < len(flags):
            token = flags[i]
            if token.startswith("--") and i + 1 < len(flags) and not flags[i + 1].startswith("--"):
                seen_keys[token] = i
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
            "--mitdb_dir", "../data/mitdb/"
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

        # ── Write Markdown table ─────────────────────────────────────────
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

    print("\nDone.")


if __name__ == "__main__":
    main()
