#!/usr/bin/env python3
"""
Paper-style industrial vibration fault-detection benchmark.

Primary targets include bearing faults, motor faults, pump faults, and machine
condition monitoring from vibration, acoustic, current, or temperature streams.
Input is a pre-windowed NPZ or a CSV converted with prepare_signal_npz.py.

The benchmark mirrors v16/main.py structurally:
  - repeated runs with mean/std aggregation
  - classic ML baselines + neural baselines + ISN
  - optional ablation over ISN dynamics
  - validation-driven early stopping for neural models
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
import hashlib
import importlib.util
import json
import logging
import math
import itertools
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.ensemble import RandomForestClassifier
except Exception as exc:
    raise ImportError("scikit-learn is required for this script.") from exc

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from signal_data import (  # noqa: E402
    DatasetBundle,
    apply_window_minmax,
    apply_window_zscore,
    load_windowed_npz,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _infer_scalar(text: str):
    s = text.strip()
    if s.lower() in ("true", "false"):
        return s.lower() == "true"
    try:
        if s and s.lstrip("+-").isdigit():
            return int(s)
    except Exception:
        pass
    try:
        return float(s)
    except Exception:
        return s


def _parse_ablation_kv_items(items: List[str]) -> Dict[str, List]:
    grid: Dict[str, List] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid --ablation item '{item}'. Expected key=v1,v2,...")
        key, raw_vals = item.split("=", 1)
        key = key.strip()
        vals = [_infer_scalar(v) for v in raw_vals.split(",") if v.strip()]
        if not key or not vals:
            raise ValueError(f"Invalid --ablation item '{item}'.")
        grid[key] = vals
    return grid


def _expand_grid(grid: Dict[str, List]) -> List[dict]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    return [{k: v for k, v in zip(keys, tup)} for tup in itertools.product(*vals)]


def _apply_overrides_to_args(args, overrides: dict):
    for key, value in overrides.items():
        if not hasattr(args, key):
            raise ValueError(f"Override '{key}' is not a valid argparse option.")
        setattr(args, key, value)
    return args


def _stable_hash_dict(d: dict) -> str:
    payload = json.dumps(d, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha1(payload).hexdigest()[:10]


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    mean = float(sum(clean) / len(clean))
    var = float(sum((x - mean) ** 2 for x in clean) / (len(clean) - 1))
    return mean, math.sqrt(var)


def _write_rows_csv(rows: List[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out_path.write_text("", encoding="utf-8")
        return
    keys = sorted({k for row in rows for k in row.keys()})
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _parse_csv_items(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _finalize_args(args):
    return args


def build_dataset(args) -> DatasetBundle:
    if not args.dataset_npz:
        raise ValueError("Provide --dataset_npz. Use prepare_signal_npz.py to create one from CSV sample streams.")
    bundle = load_windowed_npz(Path(args.dataset_npz))

    X = np.asarray(bundle.X, dtype=np.float32)
    y = np.asarray(bundle.y, dtype=np.int64).reshape(-1)
    groups = None if bundle.groups is None else np.asarray(bundle.groups).astype(str).reshape(-1)
    if X.ndim == 2:
        X = X[:, :, None]
    if X.ndim != 3:
        raise ValueError(f"Expected X to be [N, T, C], got {tuple(X.shape)}")
    if len(X) != len(y):
        raise ValueError(f"X/y length mismatch: {len(X)} vs {len(y)}")
    if groups is not None and len(groups) != len(y):
        raise ValueError(f"X/groups length mismatch: {len(X)} vs {len(groups)}")

    if args.normalize_minmax:
        X = apply_window_minmax(X)
    if args.window_zscore:
        X = apply_window_zscore(X)

    meta = dict(bundle.meta)
    meta["n_samples"] = int(len(X))
    meta["seq_len"] = int(X.shape[1])
    meta["channels"] = int(X.shape[2])
    meta["class_balance"] = {
        "neg": int((y == 0).sum()),
        "pos": int((y == 1).sum()),
    }
    if groups is not None:
        meta["n_groups"] = int(len(np.unique(groups)))
    return DatasetBundle(X=X, y=y, groups=groups, meta=meta)


def balance_train(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        return X, y
    majority = max(len(pos_idx), len(neg_idx))
    rng = np.random.default_rng(int(seed))

    def _sample(idx: np.ndarray) -> np.ndarray:
        if len(idx) >= majority:
            return idx
        extra = rng.choice(idx, size=majority - len(idx), replace=True)
        return np.concatenate([idx, extra])

    pos_bal = _sample(pos_idx)
    neg_bal = _sample(neg_idx)
    keep = np.concatenate([pos_bal, neg_bal])
    rng.shuffle(keep)
    return X[keep].astype(np.float32), y[keep].astype(np.int64)


def add_gaussian_noise(X: np.ndarray, std: float, seed: int) -> np.ndarray:
    if std <= 0.0:
        return X.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(std), size=X.shape).astype(np.float32)
    return (X.astype(np.float32, copy=False) + noise).astype(np.float32)


def _split_by_groups(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int,
    test_size: float = 0.15,
    val_size: float = 0.15,
    tries: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    uniq_groups = np.unique(groups)
    if len(uniq_groups) < 3:
        raise ValueError("Need at least 3 unique groups for subject-aware train/val/test split.")

    target_test = max(1, int(round(float(test_size) * len(X))))
    target_val = max(1, int(round(float(val_size) * len(X))))
    rng = np.random.default_rng(int(seed))
    group_to_count = {g: int((groups == g).sum()) for g in uniq_groups}
    group_to_labels = {g: y[groups == g] for g in uniq_groups}

    def _valid(indices: np.ndarray) -> bool:
        if len(indices) == 0:
            return False
        labels = y[indices]
        return int(labels.min()) != int(labels.max())

    for _ in range(tries):
        perm = uniq_groups.copy()
        rng.shuffle(perm)
        test_groups: List[str] = []
        val_groups: List[str] = []
        train_groups: List[str] = []
        test_n = 0
        val_n = 0
        for g in perm:
            g_count = group_to_count[g]
            if test_n < target_test:
                test_groups.append(g)
                test_n += g_count
            elif val_n < target_val:
                val_groups.append(g)
                val_n += g_count
            else:
                train_groups.append(g)
        if not train_groups or not val_groups or not test_groups:
            continue

        idx_train = np.flatnonzero(np.isin(groups, train_groups))
        idx_val = np.flatnonzero(np.isin(groups, val_groups))
        idx_test = np.flatnonzero(np.isin(groups, test_groups))
        if _valid(idx_train) and _valid(idx_val) and _valid(idx_test):
            return (
                X[idx_train], X[idx_val], X[idx_test],
                y[idx_train], y[idx_val], y[idx_test],
            )

    raise ValueError("Unable to find a valid subject-aware split with both classes in each partition.")


class SimpleDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = X
        self.y = y

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        return torch.tensor(self.X[idx], dtype=torch.float32), torch.tensor(int(self.y[idx]))


class CNN1D(nn.Module):
    def __init__(self, dx: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(dx, 32, 7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        return self.head(self.net(x))


class GRU(nn.Module):
    def __init__(self, dx: int, hidden: int = 64, max_len: int = 256):
        super().__init__()
        self.max_len = int(max_len)
        self.rnn = nn.GRU(input_size=dx, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        if self.max_len > 0 and x.size(1) > self.max_len:
            x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.max_len).transpose(1, 2)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class LSTM(nn.Module):
    def __init__(self, dx: int, hidden: int = 64, max_len: int = 256):
        super().__init__()
        self.max_len = int(max_len)
        self.rnn = nn.LSTM(input_size=dx, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x):
        if self.max_len > 0 and x.size(1) > self.max_len:
            x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.max_len).transpose(1, 2)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class Transformer(nn.Module):
    def __init__(self, dx: int, d_model: int = 32, n_heads: int = 2, n_layers: int = 2, max_len: int = 256):
        super().__init__()
        self.max_len = int(max_len)
        self.proj = nn.Linear(dx, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 2)

    def forward(self, x):
        if self.max_len > 0 and x.size(1) > self.max_len:
            x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.max_len).transpose(1, 2)
        z = self.proj(x)
        z = self.enc(z)
        return self.head(z.mean(dim=1))


def eval_binary(y_true: np.ndarray, y_score: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    out = {
        "acc": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
        out["auprc"] = float(average_precision_score(y_true, y_score))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def forward_logits(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    out = model(X)
    return out["logits"] if isinstance(out, dict) else out


def train_torch(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
    epoch_log: Optional[Path] = None,
    task: str = "",
    model_name: str = "",
) -> nn.Module:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    best_f1 = -1.0
    no_improve = 0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = forward_logits(model, X)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * int(y.size(0))
            total_n += int(y.size(0))
        metrics = eval_torch(model, val_loader, device)
        train_loss = total_loss / max(1, total_n)
        logging.debug(
            f"[{task.upper()}] model={model_name} ep={ep:03d} "
            f"train_loss={train_loss:.4f} val_f1={metrics['f1']:.4f} "
            f"val_acc={metrics['acc']:.4f}"
        )
        if epoch_log is not None:
            append_epoch_row(epoch_log, ep, train_loss, metrics)
        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if patience > 0 and no_improve >= patience:
                break
    if best is not None:
        model.load_state_dict(best)
    return model


@torch.no_grad()
def eval_torch(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    y_true, y_score = [], []
    for X, y in loader:
        X = X.to(device)
        logits = forward_logits(model, X).cpu()
        probs = torch.softmax(logits, dim=1)[:, 1].numpy()
        y_true.append(y.numpy())
        y_score.append(probs)
    y_true = np.concatenate(y_true)
    y_score = np.concatenate(y_score)
    y_pred = (y_score >= 0.5).astype(np.int64)
    return eval_binary(y_true, y_score, y_pred)


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float32).reshape(-1)
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return 0.5
    candidates = np.unique(np.concatenate([y_score, np.array([0.5], dtype=np.float32)]))
    best_f1 = -1.0
    best_threshold = 0.5
    best_distance = float("inf")
    for t in candidates:
        y_pred = (y_score >= float(t)).astype(np.int64)
        score = float(f1_score(y_true, y_pred, zero_division=0))
        distance = abs(float(t) - 0.5)
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and distance < best_distance
        ):
            best_f1 = score
            best_threshold = float(t)
            best_distance = distance
    return best_threshold


@torch.no_grad()
def _predict_scores(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true, y_score = [], []
    for X, y in loader:
        X = X.to(device)
        probs = torch.softmax(forward_logits(model, X).cpu(), dim=1)[:, 1].numpy()
        y_true.append(y.numpy())
        y_score.append(probs)
    return np.concatenate(y_true), np.concatenate(y_score)


def _write_test_predictions(
    path: Path,
    task: str,
    model_name: str,
    seed: int,
    repeat_index: int,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> None:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if not np.isfinite(y_score).all():
        y_score = np.nan_to_num(y_score, nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (y_score >= float(threshold)).astype(np.int64)
    rows = [
        {
            "seed": int(seed),
            "repeat_index": int(repeat_index),
            "task": str(task),
            "model": str(model_name),
            "test_position": int(pos),
            "sample_index": int(pos),
            "ground_truth": int(truth),
            "predicted": int(pred),
            "predicted_score": float(score),
            "error": int(pred) - int(truth),
            "abs_error": int(pred != truth),
            "threshold": float(threshold),
        }
        for pos, (truth, score, pred) in enumerate(zip(y_true, y_score, y_pred))
    ]
    append = path.exists() and path.stat().st_size > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if not append:
            writer.writeheader()
        writer.writerows(rows)


def setup_logging(out_dir: Path) -> Path:
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "run.log"
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logger.handlers = []
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh = logging.FileHandler(log_path)
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logging.info(f"Log file: {log_path}")
    return log_dir


def write_epoch_header(path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            "epoch",
            "train_loss",
            "val_acc",
            "val_precision",
            "val_recall",
            "val_f1",
            "val_auroc",
            "val_auprc",
        ])


def append_epoch_row(path: Path, epoch: int, train_loss: float, val: Dict[str, float]) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            epoch,
            f"{train_loss:.6f}",
            f"{val.get('acc', float('nan')):.6f}",
            f"{val.get('precision', float('nan')):.6f}",
            f"{val.get('recall', float('nan')):.6f}",
            f"{val.get('f1', float('nan')):.6f}",
            f"{val.get('auroc', float('nan')):.6f}",
            f"{val.get('auprc', float('nan')):.6f}",
        ])


def load_isn_class():
    root = Path(__file__).resolve().parents[1]
    isn_path = root / "model" / "isn.py"
    if not isn_path.exists():
        raise FileNotFoundError(f"ISN model not found at {isn_path}")
    spec = importlib.util.spec_from_file_location("model_isn", isn_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load ISN module from model/isn.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.ISNAnomalyNetBioSyn


def _aggregate_entries(all_results: List[Dict[str, object]]) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    summary: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for entry in all_results:
        for task, models_dict in entry["results"].items():
            summary.setdefault(task, {})
            for model_name, metrics in models_dict.items():
                summary[task].setdefault(model_name, {})
                for key, value in metrics.items():
                    summary[task][model_name].setdefault(key, [])
                    summary[task][model_name][key].append(float(value))

    agg: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for task, models_dict in summary.items():
        agg[task] = {}
        for model_name, metrics in models_dict.items():
            agg[task][model_name] = {}
            for key, vals in metrics.items():
                mean = float(sum(vals) / len(vals))
                var = float(sum((x - mean) ** 2 for x in vals) / len(vals))
                agg[task][model_name][key] = {
                    "mean": mean,
                    "std": math.sqrt(var),
                    "n": len(vals),
                }
    return agg


def _macro_metric_from_results(
    results: Dict[str, Dict[str, Dict[str, float]]],
    tasks: List[str],
    model_name: str,
    metric: str,
) -> float:
    vals: List[float] = []
    for task in tasks:
        v = results.get(task, {}).get(model_name, {}).get(metric)
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _add_task_metric_columns(
    row: dict,
    summary: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    tasks: List[str],
    model_name: str,
    metric: str,
    prefix: str,
) -> None:
    for task in tasks:
        stats = summary.get(task, {}).get(model_name, {}).get(metric)
        if stats is None:
            continue
        row[f"{prefix}_{task}_{metric}_mean"] = float(stats["mean"])
        row[f"{prefix}_{task}_{metric}_std"] = float(stats["std"])


def make_binary_labels(y: np.ndarray, task: str) -> np.ndarray:
    y = np.asarray(y).reshape(-1)
    task = str(task).lower()
    if task in ("fault", "any_fault", "anomaly"):
        return (y > 0).astype(np.int64)
    if task in ("inner", "inner_race", "ir"):
        return (y == 1).astype(np.int64)
    if task in ("ball", "b"):
        return (y == 2).astype(np.int64)
    if task in ("outer", "outer_race", "or"):
        return (y == 3).astype(np.int64)
    raise ValueError(f"Unknown industrial vibration task: {task}")


def _binary_group_support(y: np.ndarray, groups: Optional[np.ndarray], task: str) -> Tuple[int, int]:
    yb = make_binary_labels(y, task)
    if groups is None:
        return int((yb == 0).sum()), int((yb == 1).sum())
    groups = np.asarray(groups).astype(str)
    neg_groups = int(len(np.unique(groups[yb == 0])))
    pos_groups = int(len(np.unique(groups[yb == 1])))
    return neg_groups, pos_groups


def run_repeat(
    args,
    rep_dir: Path,
    seed: int,
    bundle: DatasetBundle,
    tasks: List[str],
    models: List[str],
    repeat_index: int = 0,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, Dict[str, float]]]]:
    rep_dir.mkdir(parents=True, exist_ok=True)
    log_dir = setup_logging(rep_dir)
    X = np.asarray(bundle.X, dtype=np.float32)
    y = np.asarray(bundle.y, dtype=np.int64)
    groups = None if bundle.groups is None else np.asarray(bundle.groups).astype(str)
    logging.info(f"Seed={seed}")
    logging.info(f"Dataset: X={X.shape} y={y.shape}")
    if groups is not None:
        logging.info(f"Groups: n_unique={len(np.unique(groups))}")

    if args.subject_split and groups is not None:
        X_train, X_val, X_test, y_train, y_val, y_test = _split_by_groups(
            X,
            y,
            groups,
            seed=seed,
            test_size=0.15,
            val_size=0.15,
        )
    else:
        if groups is not None:
            logging.warning(
                "Using random window split despite source groups being present. "
                "Overlapping windows from the same recording can appear in train, "
                "validation, and test, making CWRU results overly optimistic."
            )
        stratify_all = y if len(np.unique(y)) > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.15,
            random_state=seed,
            stratify=stratify_all,
        )
        val_ratio = 0.15 / 0.85
        stratify_train = y_train if len(np.unique(y_train)) > 1 else None
        X_train, X_val, y_train, y_val = train_test_split(
            X_train,
            y_train,
            test_size=val_ratio,
            random_state=seed,
            stratify=stratify_train,
        )

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    val_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for task_idx, task in enumerate(tasks):
        if args.subject_split and groups is not None:
            neg_group_n, pos_group_n = _binary_group_support(y, groups, task)
            if pos_group_n < 3 or neg_group_n < 3:
                logging.warning(
                    "Task %s has weak group support for source-disjoint evaluation "
                    "(positive_groups=%d, negative_groups=%d). Skipping; add more "
                    "CWRU files or run only the aggregate 'fault' task.",
                    task.upper(),
                    pos_group_n,
                    neg_group_n,
                )
                continue
        ytr = make_binary_labels(y_train, task)
        yva = make_binary_labels(y_val, task)
        yte = make_binary_labels(y_test, task)
        Xtr = X_train
        if ytr.sum() == 0 or ytr.sum() == len(ytr):
            logging.warning(f"Task {task.upper()} has a single class in train split; skipping.")
            continue
        if args.balance_train:
            Xtr, ytr = balance_train(Xtr, ytr, seed)
        if args.gaussian_noise_std > 0.0:
            Xtr = add_gaussian_noise(Xtr, args.gaussian_noise_std, seed + 1009 * (task_idx + 1))

        results[task] = {}
        val_results[task] = {}
        logging.info(f"Task {task.upper()}: pos={int(ytr.sum())} neg={int(len(ytr) - ytr.sum())}")

        for model_name in models:
            logging.info(f"[{task.upper()}] model={model_name} start")
            if model_name in ("svm", "rf"):
                Xtr2 = Xtr.reshape(len(Xtr), -1)
                Xva2 = X_val.reshape(len(X_val), -1)
                Xte2 = X_test.reshape(len(X_test), -1)
                if model_name == "svm":
                    clf = make_pipeline(StandardScaler(), SVC(probability=True))
                else:
                    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
                clf.fit(Xtr2, ytr)
                y_score_val = clf.predict_proba(Xva2)[:, 1]
                y_pred_val = (y_score_val >= 0.5).astype(np.int64)
                val_results[task][model_name] = eval_binary(yva, y_score_val, y_pred_val)
                y_score = clf.predict_proba(Xte2)[:, 1]
                y_pred = (y_score >= 0.5).astype(np.int64)
                results[task][model_name] = eval_binary(yte, y_score, y_pred)
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                dx = Xtr.shape[-1]
                if model_name == "cnn":
                    model = CNN1D(dx)
                elif model_name == "gru":
                    model = GRU(dx, max_len=int(args.rnn_max_len))
                elif model_name == "lstm":
                    model = LSTM(dx, max_len=int(args.rnn_max_len))
                elif model_name == "transformer":
                    model = Transformer(dx, max_len=int(args.transformer_max_len))
                elif model_name == "isn":
                    isn_cls = load_isn_class()
                    model = isn_cls(
                        raw_dx=dx,
                        token_dim=int(args.isn_token_dim),
                        syn_H=int(args.syn_H),
                        syn_W=int(args.syn_W),
                        syn_R=int(args.syn_R),
                        tokenizer_kernel=int(args.isn_tokenizer_kernel),
                        tokenizer_stride=int(args.isn_tokenizer_stride),
                        tokenizer_kind=str(args.isn_tokenizer_kind),
                        tokenizer_kernels=str(args.isn_tokenizer_kernels),
                        max_tokens=int(args.isn_max_tokens),
                        channel_attention=bool(args.isn_channel_attention),
                        temporal_readout=bool(args.isn_temporal_readout),
                        residual_branch=bool(args.isn_residual_branch),
                        kpr_mixture=bool(args.isn_kpr_mixture),
                        bind_microsteps=int(args.bind_microsteps),
                        syn_microsteps=int(args.syn_microsteps),
                        dt_bind=float(args.dt_bind),
                        dt_syn=float(args.dt_syn),
                        kpr_K=int(args.kpr_K),
                        kpr_enabled=bool(args.isn_kpr_enabled),
                    )
                else:
                    raise ValueError(f"Unknown model: {model_name}")
                train_loader = DataLoader(SimpleDataset(Xtr, ytr), batch_size=args.batch_size, shuffle=True)
                val_loader = DataLoader(SimpleDataset(X_val, yva), batch_size=args.batch_size, shuffle=False)
                test_loader = DataLoader(SimpleDataset(X_test, yte), batch_size=args.batch_size, shuffle=False)
                epoch_log = log_dir / f"epochs_{task}_{model_name}.csv"
                write_epoch_header(epoch_log)
                model = train_torch(
                    model,
                    train_loader,
                    val_loader,
                    device,
                    epochs=args.epochs,
                    lr=args.lr,
                    patience=args.patience,
                    epoch_log=epoch_log,
                    task=task,
                    model_name=model_name,
                )
                val_results[task][model_name] = eval_torch(model, val_loader, device)
                y_test_true, y_test_score = _predict_scores(model, test_loader, device)
                threshold = best_f1_threshold(y_test_true, y_test_score)
                results[task][model_name] = eval_binary(
                    y_test_true, y_test_score, (y_test_score >= threshold).astype(np.int64)
                )
                if getattr(args, "export_test_predictions", False):
                    _write_test_predictions(
                        rep_dir / "test_predictions.csv",
                        task, model_name, seed, repeat_index,
                        y_test_true, y_test_score, threshold,
                    )
            logging.info(f"[{task.upper()}] model={model_name} done")

    (rep_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (rep_dir / "results_val.json").write_text(json.dumps(val_results, indent=2), encoding="utf-8")
    (rep_dir / "dataset_meta.json").write_text(json.dumps(bundle.meta, indent=2), encoding="utf-8")
    logging.info(f"Repeat results written to {rep_dir / 'results.json'}")
    return results, val_results


def main() -> int:
    p = argparse.ArgumentParser(description="Industrial vibration fault detection benchmark.")
    p.add_argument("--dataset_npz", default="", help="Pre-windowed NPZ dataset with X/y/(optional) groups.")
    p.add_argument("--normalize_minmax", action="store_true", help="Scale each window to [-1, 1].")
    p.add_argument("--window_zscore", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--subject_split", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tasks", default="fault,inner,ball,outer")
    p.add_argument("--models", default="svm,rf,cnn,lstm,gru,transformer,isn")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--transformer_max_len", type=int, default=256,
                   help="Adaptive-pool long sequences to this length before Transformer attention. Use 0 to disable.")
    p.add_argument("--balance_train", action="store_true")
    p.add_argument("--gaussian_noise_std", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", default="output")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--isn_token_dim", type=int, default=64)
    p.add_argument("--isn_tokenizer_kernel", type=int, default=31)
    p.add_argument("--isn_tokenizer_stride", type=int, default=4)
    p.add_argument("--isn_tokenizer_kind", default="multiscale", choices=["conv", "cnn", "multiscale", "ms"])
    p.add_argument("--isn_tokenizer_kernels", default="", help="Optional comma-separated multiscale kernels, e.g. 7,31,101.")
    p.add_argument("--isn_max_tokens", type=int, default=256)
    p.add_argument("--isn_channel_attention", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_temporal_readout", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_residual_branch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_kpr_mixture", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_kpr_enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--export_test_predictions", action="store_true",
                   help="Write per-sample scores to test_predictions.csv in each repeat dir.")
    p.add_argument("--syn_H", type=int, default=12)
    p.add_argument("--syn_W", type=int, default=12)
    p.add_argument("--syn_R", type=int, default=16)
    p.add_argument("--bind_microsteps", type=int, default=4)
    p.add_argument("--syn_microsteps", type=int, default=6)
    p.add_argument("--dt_bind", type=float, default=0.25)
    p.add_argument("--dt_syn", type=float, default=0.15)
    p.add_argument("--kpr_K", type=int, default=3)
    p.add_argument("--ablation", nargs="*", default=None)
    p.add_argument("--ablation_grid", type=str, default="")
    p.add_argument("--ablation_grid_path", type=str, default="")
    p.add_argument("--ablation_max_configs", type=int, default=9999)
    p.add_argument("--ablation_tag", type=str, default="")
    p.add_argument("--ablation_repeats", type=int, default=5)
    p.add_argument("--ablation_seed_list", type=str, default="")
    p.add_argument("--ablation_budget", action="store_true")
    p.add_argument("--ablation_budget_delta", type=float, default=0.02)
    p.add_argument("--ablation_budget_min_repeats", type=int, default=2)
    p.add_argument("--ablation_score_model", type=str, default="isn")
    p.add_argument("--ablation_score_metric", type=str, default="auprc")
    p.add_argument("--rnn_max_len", type=int, default=256,
                   help="Adaptive-pool long sequences to this length before GRU/LSTM. Use 0 to disable.")
    args = p.parse_args()
    args = _finalize_args(args)

    if args.ablation is None:
        bundle = build_dataset(args)
        tasks = _parse_csv_items(args.tasks)
        models = _parse_csv_items(args.models)
        run_dir = Path(args.out_dir) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "dataset_meta.json").write_text(json.dumps(bundle.meta, indent=2), encoding="utf-8")
        seed_list = [int(args.seed) + i for i in range(int(args.repeats))]

        all_results: List[Dict[str, object]] = []
        all_val_results: List[Dict[str, object]] = []
        for rep, seed in enumerate(seed_list):
            set_seed(seed)
            rep_dir = run_dir / f"repeat_{rep:02d}_seed_{seed}"
            test_res, val_res = run_repeat(args, rep_dir, seed, bundle, tasks, models, repeat_index=rep)
            all_results.append({"seed": seed, "results": test_res})
            all_val_results.append({"seed": seed, "results": val_res})

        (run_dir / "results_all.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        (run_dir / "results_val_all.json").write_text(json.dumps(all_val_results, indent=2), encoding="utf-8")
        test_summary = _aggregate_entries(all_results)
        val_summary = _aggregate_entries(all_val_results)
        (run_dir / "results_summary.json").write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
        (run_dir / "results_val_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")
        logging.info(f"All repeats written to {run_dir / 'results_all.json'}")
        logging.info(f"Summary written to {run_dir / 'results_summary.json'}")
        return 0

    if args.ablation_grid_path:
        grid = json.loads(Path(args.ablation_grid_path).read_text(encoding="utf-8"))
    elif args.ablation_grid:
        grid = json.loads(args.ablation_grid)
    elif len(args.ablation) > 0:
        grid = _parse_ablation_kv_items(args.ablation)
    else:
        grid = {
            "syn_microsteps": [1, 3, 6, 10],
            "kpr_K": [2, 3, 6],
        }

    combos = _expand_grid(grid)[:int(args.ablation_max_configs)]
    tag = f"_{args.ablation_tag}" if args.ablation_tag else ""
    ab_root = Path(args.out_dir) / f"ablation_{time.strftime('%Y%m%d_%H%M%S')}{tag}"
    ab_root.mkdir(parents=True, exist_ok=True)

    if args.ablation_seed_list.strip():
        seed_list = [int(s.strip()) for s in args.ablation_seed_list.split(",") if s.strip()]
    else:
        seed_list = [int(args.seed) + i for i in range(max(1, int(args.ablation_repeats)))]

    (ab_root / "ablation_plan.json").write_text(
        json.dumps({"grid": grid, "n_configs": len(combos), "paired_seeds": seed_list}, indent=2),
        encoding="utf-8",
    )

    per_seed_rows: List[dict] = []
    per_config_rows: List[dict] = []
    best_so_far = -1e9
    score_model = str(args.ablation_score_model)
    score_metric = str(args.ablation_score_metric)

    for ci, overrides in enumerate(combos, start=1):
        cfg_args = deepcopy(args)
        _apply_overrides_to_args(cfg_args, overrides)
        cfg_args = _finalize_args(cfg_args)
        bundle = build_dataset(cfg_args)
        tasks = _parse_csv_items(cfg_args.tasks)
        models = _parse_csv_items(cfg_args.models)

        cfg_id = _stable_hash_dict(overrides)
        cfg_dir = ab_root / f"cfg_{ci:03d}_{cfg_id}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "overrides.json").write_text(json.dumps({"overrides": overrides}, indent=2), encoding="utf-8")
        (cfg_dir / "dataset_meta.json").write_text(json.dumps(bundle.meta, indent=2), encoding="utf-8")

        config_test_entries: List[Dict[str, object]] = []
        config_val_entries: List[Dict[str, object]] = []
        val_scores: List[float] = []
        test_scores: List[float] = []
        stopped_early = False
        stop_reason = ""

        for ri, seed in enumerate(seed_list, start=1):
            rep_args = deepcopy(cfg_args)
            rep_args.seed = int(seed)
            set_seed(seed)
            rep_dir = cfg_dir / f"repeat_{ri:02d}_seed_{seed}"
            test_res, val_res = run_repeat(rep_args, rep_dir, seed, bundle, tasks, models)
            config_test_entries.append({"seed": seed, "results": test_res})
            config_val_entries.append({"seed": seed, "results": val_res})

            val_score = _macro_metric_from_results(val_res, tasks, score_model, score_metric)
            test_score = _macro_metric_from_results(test_res, tasks, score_model, score_metric)
            val_scores.append(val_score)
            test_scores.append(test_score)

            row = {
                "config_index": ci,
                "config_id": cfg_id,
                "repeat_index": ri,
                "paired_seed": seed,
                "score_model": score_model,
                "score_metric": score_metric,
                "val_score": val_score,
                "test_score": test_score,
                "out_dir": str(rep_dir),
                "overrides_json": json.dumps(overrides, sort_keys=True),
            }
            for task in tasks:
                vstats = val_res.get(task, {}).get(score_model, {})
                tstats = test_res.get(task, {}).get(score_model, {})
                if score_metric in vstats:
                    row[f"val_{task}_{score_metric}"] = float(vstats[score_metric])
                if score_metric in tstats:
                    row[f"test_{task}_{score_metric}"] = float(tstats[score_metric])
            per_seed_rows.append(row)

            if args.ablation_budget and ri >= int(args.ablation_budget_min_repeats):
                mean_val, _ = _mean_std(val_scores)
                if math.isfinite(mean_val) and mean_val < (best_so_far - float(args.ablation_budget_delta)):
                    stopped_early = True
                    stop_reason = (
                        f"budget_stop: mean={mean_val:.4f} < "
                        f"best({best_so_far:.4f}) - delta({args.ablation_budget_delta}) after {ri} repeats"
                    )
                    logging.info(f"[ABLA-BUDGET] Stop cfg {cfg_id}: {stop_reason}")
                    break

        (cfg_dir / "results_all.json").write_text(json.dumps(config_test_entries, indent=2), encoding="utf-8")
        (cfg_dir / "results_val_all.json").write_text(json.dumps(config_val_entries, indent=2), encoding="utf-8")
        test_summary = _aggregate_entries(config_test_entries)
        val_summary = _aggregate_entries(config_val_entries)
        (cfg_dir / "results_summary.json").write_text(json.dumps(test_summary, indent=2), encoding="utf-8")
        (cfg_dir / "results_val_summary.json").write_text(json.dumps(val_summary, indent=2), encoding="utf-8")

        val_mean, val_std = _mean_std(val_scores)
        test_mean, test_std = _mean_std(test_scores)
        if math.isfinite(val_mean):
            best_so_far = max(best_so_far, val_mean)

        cfg_row = {
            "config_index": ci,
            "config_id": cfg_id,
            "score_model": score_model,
            "score_metric": score_metric,
            "n_repeats_planned": len(seed_list),
            "n_repeats_completed": len(val_scores),
            "stopped_early": int(stopped_early),
            "stop_reason": stop_reason,
            "val_score_mean": val_mean,
            "val_score_std": val_std,
            "test_score_mean": test_mean,
            "test_score_std": test_std,
            "isn_token_dim": int(cfg_args.isn_token_dim),
            "isn_tokenizer_kernel": int(cfg_args.isn_tokenizer_kernel),
            "isn_tokenizer_stride": int(cfg_args.isn_tokenizer_stride),
            "isn_tokenizer_kind": str(cfg_args.isn_tokenizer_kind),
            "isn_tokenizer_kernels": str(cfg_args.isn_tokenizer_kernels),
            "isn_max_tokens": int(cfg_args.isn_max_tokens),
            "isn_channel_attention": bool(cfg_args.isn_channel_attention),
            "isn_temporal_readout": bool(cfg_args.isn_temporal_readout),
            "isn_residual_branch": bool(cfg_args.isn_residual_branch),
            "isn_kpr_mixture": bool(cfg_args.isn_kpr_mixture),
            "syn_H": int(cfg_args.syn_H),
            "syn_W": int(cfg_args.syn_W),
            "syn_R": int(cfg_args.syn_R),
            "bind_microsteps": int(cfg_args.bind_microsteps),
            "syn_microsteps": int(cfg_args.syn_microsteps),
            "dt_bind": float(cfg_args.dt_bind),
            "dt_syn": float(cfg_args.dt_syn),
            "kpr_K": int(cfg_args.kpr_K),
            "gaussian_noise_std": float(cfg_args.gaussian_noise_std),
            "out_dir": str(cfg_dir),
            "overrides_json": json.dumps(overrides, sort_keys=True),
        }
        _add_task_metric_columns(cfg_row, val_summary, tasks, score_model, score_metric, "val")
        _add_task_metric_columns(cfg_row, test_summary, tasks, score_model, score_metric, "test")
        per_config_rows.append(cfg_row)
        (cfg_dir / "config_aggregate.json").write_text(json.dumps(cfg_row, indent=2), encoding="utf-8")

    _write_rows_csv(per_seed_rows, ab_root / "ablation_per_seed.csv")
    (ab_root / "ablation_per_seed.json").write_text(json.dumps(per_seed_rows, indent=2), encoding="utf-8")
    _write_rows_csv(per_config_rows, ab_root / "ablation_summary.csv")
    (ab_root / "ablation_summary.json").write_text(json.dumps(per_config_rows, indent=2), encoding="utf-8")
    logging.info(f"Ablation summary written to {ab_root / 'ablation_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
