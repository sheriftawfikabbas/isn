#!/usr/bin/env python3
"""Generate simple KPR synthetic data and run KPR-on/off training/testing."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GENERATOR = REPO / "data-synthetic-kpr-simple" / "generate.py"
DEFAULT_MODELS = "cnn,gru,transformer,isn"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--out-dir", default="")
    p.add_argument("--models", default=DEFAULT_MODELS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kpr-K", type=int, default=3)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--noise-std", type=float, default=0.08)
    p.add_argument("--motif-count", type=int, default=10)
    p.add_argument("--motif-amp-min", type=float, default=0.20)
    p.add_argument("--motif-amp-max", type=float, default=0.30)
    p.add_argument("--smoke", action="store_true", help="Quick pipeline check: small data, 1 repeat, 2 epochs.")
    p.add_argument(
        "--strict-kpr-isolation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="For ISN, disable the residual branch and force pure KPR/direct occupancy in both conditions.",
    )
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def mean_metric(summary: dict, model: str, metric: str) -> float:
    stats = summary.get("af", {}).get(model, {}).get(metric)
    return float(stats.get("mean", float("nan"))) if isinstance(stats, dict) else float("nan")


def std_metric(summary: dict, model: str, metric: str) -> float:
    stats = summary.get("af", {}).get(model, {}).get(metric)
    return float(stats.get("std", float("nan"))) if isinstance(stats, dict) else float("nan")


def fmt(value: float) -> str:
    return f"{value:.4f}" if math.isfinite(value) else "-"


def run_cmd(cmd: list[str], cwd: Path, dry_run: bool, env: dict[str, str] | None = None) -> int:
    print("  " + " ".join(str(c) for c in cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=cwd, env=env).returncode


def collect_summary(condition_dir: Path) -> dict:
    summary_path = next(condition_dir.rglob("results_summary.json"), None)
    return json.loads(summary_path.read_text(encoding="utf-8")) if summary_path else {}


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.repeats, args.epochs = 1, 2
        args.n_train, args.n_val, args.n_test = 400, 120, 120
        args.models = "cnn,isn"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "_smoke" if args.smoke else ""
    run_root = Path(args.out_dir) if args.out_dir else HERE / "output" / f"synthetic_kpr_simple_no_kpr_{ts}{tag}"
    data_dir = run_root / "data"

    gen_cmd = [
        args.python, str(GENERATOR),
        "--out_dir", str(data_dir),
        "--seed", str(args.seed),
        "--n_train", str(args.n_train),
        "--n_val", str(args.n_val),
        "--n_test", str(args.n_test),
        "--noise_std", str(args.noise_std),
        "--motif_count", str(args.motif_count),
        "--motif_amp_min", str(args.motif_amp_min),
        "--motif_amp_max", str(args.motif_amp_max),
        "--model_path", str(HERE / "isn.py"),
    ]

    common_main = [
        args.python, "main.py",
        "--mitdb_dir", "",
        "--train_npz", str(data_dir / "train.npz"),
        "--val_npz", str(data_dir / "val.npz"),
        "--test_npz", str(data_dir / "test.npz"),
        "--tasks", "af",
        "--repeats", str(args.repeats),
        "--epochs", str(args.epochs),
        "--patience", str(args.patience),
        "--batch_size", str(args.batch_size),
        "--seed", str(args.seed),
        "--isn_tokenizer_kind", "multiscale",
        "--isn_tokenizer_kernels", "7,15,31",
        "--isn_tokenizer_stride", "2",
        "--isn_max_tokens", "256",
        "--kpr_K", str(args.kpr_K),
        "--syn_microsteps", "6",
        "--bind_microsteps", "4",
    ]

    isolation_flags = ["--no-isn_residual_branch", "--no-isn_kpr_mixture"] if args.strict_kpr_isolation else []
    conditions = [
        ("kpr_on", args.models, isolation_flags),
        ("no_kpr", "isn", isolation_flags + ["--no-isn_kpr_enabled"]),
    ]

    print(f"Run root : {run_root}")
    print(f"Generator: {GENERATOR}")
    print(f"Models   : {args.models}")
    print(f"Repeats  : {args.repeats}")
    print(f"Dry run  : {args.dry_run}\n")

    if not args.dry_run:
        run_root.mkdir(parents=True, exist_ok=True)
        (run_root / ".mplconfig").mkdir(parents=True, exist_ok=True)
        plan = {
            "generator": str(GENERATOR),
            "data_dir": str(data_dir),
            "task": "af",
            "label_mapping": "synthetic y=1 is evaluated as task AF because CLASS_TO_IDX['AF'] == 1",
            "models": [m.strip() for m in args.models.split(",") if m.strip()],
            "strict_kpr_isolation": bool(args.strict_kpr_isolation),
            "conditions": [{"name": name, "models": models, "flags": flags} for name, models, flags in conditions],
        }
        (run_root / "pipeline_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_root / ".mplconfig"))

    print("[1/3] Generate simple KPR synthetic data", flush=True)
    if run_cmd(gen_cmd, HERE, args.dry_run, env=env) != 0:
        return 1

    results = []
    all_models = [m.strip() for m in args.models.split(",") if m.strip()]
    for idx, (name, condition_models, flags) in enumerate(conditions, 2):
        out_dir = run_root / name
        cmd = common_main + ["--models", condition_models, "--out_dir", str(out_dir)] + flags
        print(f"[{idx}/3] Run {name}", flush=True)
        t0 = time.time()
        rc = run_cmd(cmd, HERE, args.dry_run, env=env)
        elapsed = time.time() - t0
        row = {"condition": name, "status": "ok" if rc == 0 else f"err:{rc}", "elapsed_s": f"{elapsed:.0f}"}
        if not args.dry_run:
            summary = collect_summary(out_dir)
            for model in all_models:
                row[f"{model}_auprc_mean"] = mean_metric(summary, model, "auprc")
                row[f"{model}_auprc_std"] = std_metric(summary, model, "auprc")
                row[f"{model}_f1_mean"] = mean_metric(summary, model, "f1")
                row[f"{model}_f1_std"] = std_metric(summary, model, "f1")
        results.append(row)
        if rc != 0:
            break

    if args.dry_run or not results:
        return 0

    csv_path = run_root / "synthetic_kpr_simple_no_kpr_results.csv"
    md_path = run_root / "synthetic_kpr_simple_no_kpr_results.md"
    keys = list(dict.fromkeys(k for row in results for k in row))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(results)

    header = ["condition", "status"] + [f"{model}_auprc" for model in all_models] + [f"{model}_f1" for model in all_models]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join([":---:"] + ["---:"] * (len(header) - 1)) + " |"]
    for row in results:
        cells = [row["condition"], row["status"]]
        cells.extend(fmt(float(row.get(f"{model}_auprc_mean", float("nan")))) for model in all_models)
        cells.extend(fmt(float(row.get(f"{model}_f1_mean", float("nan")))) for model in all_models)
        lines.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\nCSV -> {csv_path}")
    print(f"MD  -> {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
