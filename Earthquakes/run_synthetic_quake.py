#!/usr/bin/env python3
"""
Train ISN ISN with and without KPR on the synthetic Earthquakes-analogue signal.

Signal: foreshock-cluster task — both classes have the same number of small
tremors, the same heavy-amplitude distractor spikes, the same mean / max / std,
and only the temporal arrangement differs. Positives have K tremors in an
accelerating cluster ending near the present; negatives have the same K tremors
at scattered positions (cluster broken).

This mirrors the predictive structure of the real UCR Earthquakes task: a
single tremor or summary statistic doesn't predict; the temporal pattern does.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GENERATOR = REPO / "data-synthetic-earthquake" / "generate.py"
MODEL_DIR = REPO / "model"

VARIANTS = [
    ("full",                 []),
    ("no_kpr",               ["--no-isn_kpr_enabled"]),
    ("kpr_K1",               ["--kpr_K", "1"]),
    ("kpr_K2",               ["--kpr_K", "2"]),
    ("kpr_K4",               ["--kpr_K", "4"]),
    ("kpr_K5",               ["--kpr_K", "5"]),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--out-dir", default="")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--pos-frac", type=float, default=0.5,
                   help="Positive class fraction in synthetic data (real UCR is ~0.18, but use 0.5 for clean ablation).")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--n-train", type=int, default=4000)
    p.add_argument("--n-val", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def collect_summary(out_dir: Path) -> dict:
    p = next(out_dir.rglob("results_summary.json"), None)
    return json.loads(p.read_text()) if p else {}


def stat(s: dict, key: str) -> tuple[float, float]:
    d = s.get("af", {}).get("isn", {}).get(key, {})
    if not isinstance(d, dict):
        return float("nan"), float("nan")
    return float(d.get("mean", float("nan"))), float(d.get("std", float("nan")))


def main() -> int:
    args = parse_args()
    if args.smoke:
        args.repeats, args.epochs = 1, 3
        args.n_train, args.n_val, args.n_test = 400, 120, 120

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "_smoke" if args.smoke else ""
    run_root = (
        Path(args.out_dir) if args.out_dir
        else HERE / "output" / f"synthetic_quake_{ts}{tag}"
    )
    data_dir = run_root / "data"

    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(run_root / ".mplconfig"))

    print(f"K={args.K}  T=512  channels=1")
    print(f"Run root: {run_root}\n")

    if not args.dry_run:
        (run_root / ".mplconfig").mkdir(parents=True, exist_ok=True)
        data_dir.mkdir(parents=True, exist_ok=True)
        gen_cmd = [
            args.python, str(GENERATOR),
            "--out_dir", str(data_dir),
            "--seed", str(args.seed),
            "--K", str(args.K),
            "--n_train", str(args.n_train),
            "--n_val",   str(args.n_val),
            "--n_test",  str(args.n_test),
            "--pos_frac", str(args.pos_frac),
        ]
        print("[gen] " + " ".join(str(c) for c in gen_cmd), flush=True)
        rc = subprocess.run(gen_cmd, env=env).returncode
        if rc != 0:
            print("generation failed", file=sys.stderr)
            return 1

    # We invoke model/main.py from its own directory so its relative imports work.
    common = [
        args.python, "main.py",
        "--mitdb_dir", "",
        "--train_npz", str(data_dir / "train.npz"),
        "--val_npz",   str(data_dir / "val.npz"),
        "--test_npz",  str(data_dir / "test.npz"),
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
        "--kpr_K", str(args.K),
        "--syn_microsteps", "6",
        "--bind_microsteps", "4",
        "--no-isn_residual_branch",  # close the residual leak
    ]

    rows = []
    for name, flags in VARIANTS:
        out_dir = run_root / name
        cmd = common + ["--out_dir", str(out_dir)] + flags
        print(f"[{name}]", flush=True)
        if args.dry_run:
            rows.append({"variant": name}); continue
        t0 = time.time()
        subprocess.run(cmd, cwd=V17, env=env)
        elapsed = time.time() - t0
        s = collect_summary(out_dir)
        auprc_m, auprc_s = stat(s, "auprc")
        auroc_m, auroc_s = stat(s, "auroc")
        f1_m,    f1_s    = stat(s, "f1")
        rows.append({"variant": name, "elapsed_s": f"{elapsed:.0f}",
                     "AUPRC": f"{auprc_m:.4f}±{auprc_s:.4f}",
                     "AUROC": f"{auroc_m:.4f}±{auroc_s:.4f}",
                     "F1":    f"{f1_m:.4f}±{f1_s:.4f}"})
        print(f"  → AUPRC {auprc_m:.4f}±{auprc_s:.4f}  AUROC {auroc_m:.4f}±{auroc_s:.4f}  F1 {f1_m:.4f}±{f1_s:.4f}  ({elapsed:.0f}s)")

    print("\n=== Synthetic Earthquakes — ISN depth sweep ===")
    print(f"{'variant':10s}  {'AUPRC':20s}  {'AUROC':20s}  {'F1':20s}")
    for r in rows:
        print(f"{r['variant']:10s}  {r.get('AUPRC','?'):20s}  {r.get('AUROC','?'):20s}  {r.get('F1','?'):20s}")
    run_root.mkdir(parents=True, exist_ok=True)
    (run_root / "results.json").write_text(json.dumps(rows, indent=2))

    md = ["| variant | AUPRC | AUROC | F1 |", "| :--- | ---: | ---: | ---: |"]
    for r in rows:
        md.append(f"| {r['variant']} | {r.get('AUPRC','?')} | {r.get('AUROC','?')} | {r.get('F1','?')} |")
    (run_root / "results.md").write_text("\n".join(md) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
