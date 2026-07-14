#!/usr/bin/env python3
"""Full component ablation of ISN on the simple KPR synthetic world."""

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

VARIANTS = [
    ("full", []),
    ("no_kpr", ["--no-isn_kpr_enabled"]),
    ("no_mixture", ["--no-isn_kpr_mixture"]),
    ("no_temporal_readout", ["--no-isn_temporal_readout"]),
    ("no_residual_branch", ["--no-isn_residual_branch"]),
    ("no_support_all", ["--no-isn_kpr_mixture", "--no-isn_temporal_readout", "--no-isn_residual_branch"]),
    ("kpr_K1", ["--kpr_K", "1"]),
    ("kpr_K2", ["--kpr_K", "2"]),
    ("kpr_K4", ["--kpr_K", "4"]),
    ("kpr_K5", ["--kpr_K", "5"]),
]
METRICS = ["f1", "auroc", "auprc"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--out-dir", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--kpr-K", type=int, default=3)
    p.add_argument("--n-train", type=int, default=8000)
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--n-test", type=int, default=2000)
    p.add_argument("--noise-std", type=float, default=0.08)
    p.add_argument("--motif-count", type=int, default=10)
    p.add_argument("--motif-amp-min", type=float, default=0.20)
    p.add_argument("--motif-amp-max", type=float, default=0.30)
    p.add_argument("--smoke", action="store_true", help="Quick check: 1 seed, 2 epochs, small dataset.")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def stat(summary: dict, model: str, metric: str, key: str) -> float:
    s = summary.get("af", {}).get(model, {}).get(metric)
    return float(s.get(key, float("nan"))) if isinstance(s, dict) else float("nan")


def fmt(v: float) -> str:
    return f"{v:.4f}" if math.isfinite(v) else "-"


def run_cmd(cmd: list[str], env: dict, dry_run: bool) -> int:
    print("  " + " ".join(str(c) for c in cmd), flush=True)
    if dry_run:
        return 0
    return subprocess.run(cmd, cwd=HERE, env=env).returncode


def collect_summary(out_dir: Path) -> dict:
    path = next(out_dir.rglob("results_summary.json"), None)
    return json.loads(path.read_text(encoding="utf-8")) if path else {}


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.repeats, args.epochs = 1, 2
        args.n_train, args.n_val, args.n_test = 400, 120, 120

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "_smoke" if args.smoke else ""
    run_root = Path(args.out_dir) if args.out_dir else HERE / "output" / f"synthetic_kpr_simple_full_ablation_{ts}{tag}"
    data_dir = run_root / "data"

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_root / ".mplconfig"))
    if not args.dry_run:
        (run_root / ".mplconfig").mkdir(parents=True, exist_ok=True)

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
        "--models", "isn",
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

    print(f"Run root : {run_root}")
    print(f"Variants : {[v[0] for v in VARIANTS]}")
    print(f"Repeats  : {args.repeats} | epochs: {args.epochs} | dry-run: {args.dry_run}\n")

    print("[1] Generate simple KPR synthetic data", flush=True)
    if run_cmd(gen_cmd, env, args.dry_run) != 0:
        print("generation failed", file=sys.stderr)
        return 1

    rows = []
    for i, (name, flags) in enumerate(VARIANTS, start=1):
        out_dir = run_root / name
        cmd = common_main + ["--out_dir", str(out_dir)] + flags
        print(f"[{i+1}] Run variant: {name}", flush=True)
        t0 = time.time()
        rc = run_cmd(cmd, env, args.dry_run)
        elapsed = time.time() - t0
        row = {"variant": name, "status": "ok" if rc == 0 else f"err:{rc}", "elapsed_s": f"{elapsed:.0f}"}
        if not args.dry_run:
            summary = collect_summary(out_dir)
            for m in METRICS:
                row[f"{m}_mean"] = stat(summary, "isn", m, "mean")
                row[f"{m}_std"] = stat(summary, "isn", m, "std")
        rows.append(row)
        if rc != 0:
            print(f"variant {name} failed (rc={rc})", file=sys.stderr)
            break

    if args.dry_run or not rows:
        return 0

    csv_path = run_root / "synthetic_kpr_simple_full_ablation_results.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    md = ["| variant | F1 | AUROC | AUPRC |", "| :--- | ---: | ---: | ---: |"]
    for r in rows:
        cells = [r["variant"]]
        for m in METRICS:
            cells.append(f"{fmt(r.get(f'{m}_mean', float('nan')))} +/- {fmt(r.get(f'{m}_std', float('nan')))}")
        md.append("| " + " | ".join(cells) + " |")
    md_text = "\n".join(md) + "\n"
    (run_root / "synthetic_kpr_simple_full_ablation_results.md").write_text(md_text, encoding="utf-8")

    print("\n=== Simple KPR synthetic full ablation (ISN, mean +/- s.d.) ===")
    print(md_text)
    print(f"Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
