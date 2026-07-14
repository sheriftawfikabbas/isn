#!/usr/bin/env python3
"""
UCR 2018 Earthquakes benchmark using the shared ISN ISN implementation.

The official UCR train/test split is preserved. Each repeat uses a fresh
stratified validation split carved from the training set only.
"""

from __future__ import annotations

import argparse
import csv
from copy import deepcopy
from dataclasses import dataclass
import importlib.util
import json
import logging
import math
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from sklearn.ensemble import RandomForestClassifier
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
except Exception as exc:
    raise ImportError("scikit-learn is required for this script.") from exc

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
MODEL_DIR = REPO_ROOT / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))


@dataclass
class TrainTestBundle:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    meta: dict


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_csv_items(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def _mean_std(vals: List[float]) -> Tuple[float, float]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return float("nan"), float("nan")
    if len(clean) == 1:
        return clean[0], 0.0
    mean = float(sum(clean) / len(clean))
    var = float(sum((x - mean) ** 2 for x in clean) / len(clean))
    return mean, math.sqrt(var)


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
                mean, std = _mean_std(vals)
                agg[task][model_name][key] = {
                    "mean": mean,
                    "std": std,
                    "n": len(vals),
                }
    return agg


def apply_window_zscore(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((X - mean) / std).astype(np.float32)


def apply_window_minmax(X: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    lo = X.min(axis=1, keepdims=True)
    hi = X.max(axis=1, keepdims=True)
    scale = np.where((hi - lo) < eps, 1.0, hi - lo)
    return (2.0 * ((X - lo) / scale) - 1.0).astype(np.float32)


def load_ucr_txt(path: Path) -> Tuple[np.ndarray, np.ndarray, dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    arr = np.loadtxt(path, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] < 2:
        raise ValueError(f"Expected label + series columns in {path}")

    raw_labels = arr[:, 0]
    X = arr[:, 1:].astype(np.float32)
    unique = np.unique(raw_labels)
    if unique.size != 2:
        raise ValueError(f"Expected binary labels in {path}, got {unique.tolist()}")

    neg_label = float(unique.min())
    pos_label = float(unique.max())
    y = (raw_labels == pos_label).astype(np.int64)
    meta = {
        "path": str(path),
        "raw_negative_label": neg_label,
        "raw_positive_label": pos_label,
        "seq_len": int(X.shape[1]),
        "n_samples": int(X.shape[0]),
        "class_balance": {
            "neg": int((y == 0).sum()),
            "pos": int((y == 1).sum()),
        },
    }
    return X, y, meta


def build_dataset(args) -> TrainTestBundle:
    data_dir = Path(args.data_dir)
    train_path = data_dir / "Earthquakes_TRAIN.txt"
    test_path = data_dir / "Earthquakes_TEST.txt"
    X_train, y_train, train_meta = load_ucr_txt(train_path)
    X_test, y_test, test_meta = load_ucr_txt(test_path)
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            f"Train/test length mismatch: {X_train.shape[1]} vs {X_test.shape[1]}"
        )

    X_train = X_train[:, :, None]
    X_test = X_test[:, :, None]

    if args.normalize_minmax:
        X_train = apply_window_minmax(X_train)
        X_test = apply_window_minmax(X_test)
    if args.window_zscore:
        X_train = apply_window_zscore(X_train)
        X_test = apply_window_zscore(X_test)

    meta = {
        "dataset": "Earthquakes",
        "source": "UCR Time Series Classification Archive 2018",
        "ucr_archive_url": "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/",
        "description_url": "https://timeseriesclassification.com/description.php?Dataset=Earthquakes",
        "download_url": "https://timeseriesclassification.com/aeon-toolkit/Earthquakes.zip",
        "positive_label": "major_event_imminent",
        "negative_label": "non_event",
        "train_file": train_meta,
        "test_file": test_meta,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "seq_len": int(X_train.shape[1]),
        "channels": int(X_train.shape[2]),
        "class_balance_train": {
            "neg": int((y_train == 0).sum()),
            "pos": int((y_train == 1).sum()),
        },
        "class_balance_test": {
            "neg": int((y_test == 0).sum()),
            "pos": int((y_test == 1).sum()),
        },
    }
    return TrainTestBundle(
        X_train=np.asarray(X_train, dtype=np.float32),
        y_train=np.asarray(y_train, dtype=np.int64),
        X_test=np.asarray(X_test, dtype=np.float32),
        y_test=np.asarray(y_test, dtype=np.int64),
        meta=meta,
    )


def balance_train(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    idx0 = np.flatnonzero(y == 0)
    idx1 = np.flatnonzero(y == 1)
    if len(idx0) == 0 or len(idx1) == 0:
        return X, y
    maj = idx0 if len(idx0) >= len(idx1) else idx1
    mino = idx1 if len(idx0) >= len(idx1) else idx0
    rng = np.random.default_rng(seed)
    extra = rng.choice(mino, size=len(maj) - len(mino), replace=True)
    keep = np.concatenate([maj, mino, extra])
    rng.shuffle(keep)
    return X[keep], y[keep]


def add_gaussian_noise(X: np.ndarray, std: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return X + rng.standard_normal(X.shape, dtype=np.float32) * std


class SimpleDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = np.asarray(X, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.int64).reshape(-1)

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
    def __init__(self, dx: int, d_model: int = 32, n_heads: int = 2, n_layers: int = 2):
        super().__init__()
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


def eval_binary_at_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    y_pred = (y_score >= float(threshold)).astype(np.int64)
    out = eval_binary(y_true, y_score, y_pred)
    out["threshold"] = float(threshold)
    return out


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float32).reshape(-1)
    candidates = np.unique(np.concatenate([y_score, np.array([0.5], dtype=np.float32)]))
    best_threshold = 0.5
    best_f1 = -1.0
    best_distance = float("inf")
    for threshold in candidates:
        y_pred = (y_score >= float(threshold)).astype(np.int64)
        score = float(f1_score(y_true, y_pred, zero_division=0))
        distance = abs(float(threshold) - 0.5)
        if score > best_f1 + 1e-12 or (
            abs(score - best_f1) <= 1e-12 and distance < best_distance
        ):
            best_f1 = score
            best_threshold = float(threshold)
            best_distance = distance
    return best_threshold


def forward_logits(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    out = model(X)
    return out["logits"] if isinstance(out, dict) else out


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
        csv.writer(f).writerow(
            [
                "epoch",
                "train_loss",
                "val_acc",
                "val_precision",
                "val_recall",
                "val_f1",
                "val_auroc",
                "val_auprc",
                "val_threshold",
            ]
        )


def append_epoch_row(path: Path, epoch: int, train_loss: float, val: Dict[str, float]) -> None:
    with open(path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                epoch,
                f"{train_loss:.6f}",
                f"{val.get('acc', float('nan')):.6f}",
                f"{val.get('precision', float('nan')):.6f}",
                f"{val.get('recall', float('nan')):.6f}",
                f"{val.get('f1', float('nan')):.6f}",
                f"{val.get('auroc', float('nan')):.6f}",
                f"{val.get('auprc', float('nan')):.6f}",
                f"{val.get('threshold', float('nan')):.6f}",
            ]
        )


def _write_test_predictions(
    path: Path,
    task: str,
    model_name: str,
    seed: int,
    repeat_index: int,
    sample_indices: np.ndarray,
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> None:
    y_true = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_score = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if not np.isfinite(y_score).all():
        y_score = np.nan_to_num(y_score, nan=0.5, posinf=1.0, neginf=0.0)
    y_pred = (y_score >= float(threshold)).astype(np.int64)
    sample_indices = np.asarray(sample_indices, dtype=np.int64).reshape(-1)
    rows: List[dict] = []
    for pos, (idx, truth, score, pred) in enumerate(zip(sample_indices, y_true, y_score, y_pred)):
        rows.append({
            "seed": int(seed),
            "repeat_index": int(repeat_index),
            "task": str(task),
            "model": str(model_name),
            "test_position": int(pos),
            "sample_index": int(idx),
            "ground_truth": int(truth),
            "predicted": int(pred),
            "predicted_score": float(score),
            "error": int(pred) - int(truth),
            "abs_error": int(pred != truth),
            "threshold": float(threshold),
        })
    append = path.exists() and path.stat().st_size > 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if not append:
            writer.writeheader()
        writer.writerows(rows)


def _plot_test_signals(
    out_dir: Path,
    X_test: np.ndarray,
    y_test: np.ndarray,
    sample_indices: np.ndarray,
    meta: Dict[str, object],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logging.warning(f"Unable to import matplotlib for test-signal plots: {exc}")
        return

    X_arr = np.asarray(X_test, dtype=np.float32)
    y_arr = np.asarray(y_test, dtype=np.int64).reshape(-1)
    sample_indices = np.asarray(sample_indices, dtype=np.int64).reshape(-1)
    seq_len = int(meta.get("seq_len", X_arr.shape[1])) if isinstance(meta, dict) else X_arr.shape[1]
    x_axis = np.arange(seq_len, dtype=np.float32)
    for pos, signal in enumerate(X_arr):
        if signal.ndim == 1:
            signal = signal[:, None]
        fig, axes = plt.subplots(signal.shape[1], 1, figsize=(10.0, max(2.4, 1.6 * signal.shape[1])), sharex=True, squeeze=False)
        axes_flat = axes.reshape(-1)
        for ch, ax in enumerate(axes_flat):
            ax.plot(x_axis[: signal.shape[0]], signal[:, ch], linewidth=0.8, color="#1f77b4")
            ax.set_ylabel(f"ch{ch}")
            ax.grid(True, alpha=0.22, linewidth=0.5)
        fig.suptitle(f"Earthquakes test sample={int(sample_indices[pos])} truth={int(y_arr[pos])}")
        axes_flat[-1].set_xlabel("time index")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out_dir / f"test_{pos:05d}_sample_{int(sample_indices[pos]):06d}.png", dpi=140)
        plt.close(fig)


def _merge_test_predictions(run_dir: Path) -> int:
    out_path = run_dir / "test_predictions.csv"
    prediction_paths = sorted(
        p for p in run_dir.rglob("test_predictions.csv")
        if p.resolve() != out_path.resolve()
    )
    rows_written = 0
    fieldnames = None
    with open(out_path, "w", newline="", encoding="utf-8") as out_f:
        writer = None
        for path in prediction_paths:
            with open(path, "r", newline="", encoding="utf-8") as in_f:
                reader = csv.DictReader(in_f)
                if reader.fieldnames is None:
                    continue
                extra = ["prediction_file"]
                if fieldnames is None:
                    fieldnames = extra + list(reader.fieldnames)
                    writer = csv.DictWriter(out_f, fieldnames=fieldnames)
                    writer.writeheader()
                for row in reader:
                    merged = {"prediction_file": str(path)}
                    merged.update(row)
                    writer.writerow({k: merged.get(k, "") for k in fieldnames})
                    rows_written += 1
    if fieldnames is None:
        out_path.write_text("", encoding="utf-8")
    return rows_written


def _write_signal_plot_manifest(run_dir: Path) -> int:
    out_path = run_dir / "test_signal_plot_manifest.csv"
    plot_paths = sorted(run_dir.rglob("test_signal_plots/*.png"))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["plot_file", "repeat_dir"])
        writer.writeheader()
        for path in plot_paths:
            writer.writerow({"plot_file": str(path), "repeat_dir": str(path.parent.parent)})
    return len(plot_paths)


def load_isn_class():
    isn_path = MODEL_DIR / "isn.py"
    if not isn_path.exists():
        raise FileNotFoundError(f"ISN model not found at {isn_path}")
    spec = importlib.util.spec_from_file_location("model_isn", isn_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load ISN module from model/isn.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.ISNAnomalyNetBioSyn


def build_torch_model(model_name: str, dx: int, args) -> nn.Module:
    if model_name == "cnn":
        return CNN1D(dx)
    if model_name == "gru":
        return GRU(dx, max_len=int(args.rnn_max_len))
    if model_name == "lstm":
        return LSTM(dx, max_len=int(args.rnn_max_len))
    if model_name == "transformer":
        return Transformer(dx)
    if model_name == "isn":
        isn_cls = load_isn_class()
        return isn_cls(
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
            kpr_enabled=bool(args.isn_kpr_enabled),
            kpr_mixture=bool(args.isn_kpr_mixture),
            bind_microsteps=int(args.bind_microsteps),
            syn_microsteps=int(args.syn_microsteps),
            dt_bind=float(args.dt_bind),
            dt_syn=float(args.dt_syn),
            kpr_K=int(args.kpr_K),
        )
    raise ValueError(f"Unknown model: {model_name}")


def train_torch(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    patience: int,
    class_weights: Optional[torch.Tensor] = None,
    epoch_log: Optional[Path] = None,
    model_name: str = "",
    early_stop_metric: str = "f1",
) -> nn.Module:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = None
    best_score = -1.0
    no_improve = 0
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = forward_logits(model, X)
            loss = F.cross_entropy(logits, y, weight=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * int(y.size(0))
            total_n += int(y.size(0))
        y_val_true, y_val_score = predict_torch_scores(model, val_loader, device)
        threshold = best_f1_threshold(y_val_true, y_val_score)
        metrics = eval_binary_at_threshold(y_val_true, y_val_score, threshold)
        train_loss = total_loss / max(1, total_n)
        logging.debug(
            f"[{model_name}] ep={ep:03d} train_loss={train_loss:.4f} "
            f"val_f1={metrics['f1']:.4f} val_acc={metrics['acc']:.4f}"
        )
        if epoch_log is not None:
            append_epoch_row(epoch_log, ep, train_loss, metrics)
        score = float(metrics.get(early_stop_metric, float("nan")))
        if not math.isfinite(score):
            score = -1.0
        if score > best_score + 1e-6:
            best_score = score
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
def predict_torch_scores(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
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
    return y_true, y_score


def run_repeat(
    args,
    rep_dir: Path,
    seed: int,
    bundle: TrainTestBundle,
    tasks: Sequence[str],
    models: Sequence[str],
    repeat_index: int = 0,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, Dict[str, float]]]]:
    rep_dir.mkdir(parents=True, exist_ok=True)
    log_dir = setup_logging(rep_dir)
    X_train_full = np.asarray(bundle.X_train, dtype=np.float32)
    y_train_full = np.asarray(bundle.y_train, dtype=np.int64)
    X_test = np.asarray(bundle.X_test, dtype=np.float32)
    y_test = np.asarray(bundle.y_test, dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=float(args.val_frac),
        random_state=seed,
        stratify=y_train_full,
    )

    if args.balance_train:
        X_train, y_train = balance_train(X_train, y_train, seed)
    if args.gaussian_noise_std > 0.0:
        X_train = add_gaussian_noise(X_train, float(args.gaussian_noise_std), seed + 1009)

    logging.info(
        f"Seed={seed} train={X_train.shape} val={X_val.shape} test={X_test.shape} "
        f"train_pos={int(y_train.sum())} val_pos={int(y_val.sum())} test_pos={int(y_test.sum())}"
    )

    test_indices = np.arange(len(y_test), dtype=np.int64)
    prediction_path = rep_dir / "test_predictions.csv" if args.export_test_predictions else None
    if args.plot_test_signals:
        _plot_test_signals(rep_dir / "test_signal_plots", X_test, y_test, test_indices, bundle.meta)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    val_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    for task in tasks:
        results[task] = {}
        val_results[task] = {}
        for model_name in models:
            logging.info(f"[{task.upper()}] model={model_name} start")
            if model_name in ("svm", "rf"):
                Xtr2 = X_train.reshape(len(X_train), -1)
                Xva2 = X_val.reshape(len(X_val), -1)
                Xte2 = X_test.reshape(len(X_test), -1)
                if model_name == "svm":
                    clf = make_pipeline(StandardScaler(), SVC(probability=True))
                else:
                    clf = RandomForestClassifier(
                        n_estimators=int(args.rf_trees),
                        random_state=seed,
                        n_jobs=1,
                    )
                clf.fit(Xtr2, y_train)
                y_score_val = clf.predict_proba(Xva2)[:, 1]
                threshold = best_f1_threshold(y_val, y_score_val)
                val_results[task][model_name] = eval_binary_at_threshold(
                    y_val,
                    y_score_val,
                    threshold,
                )
                y_score = clf.predict_proba(Xte2)[:, 1]
                results[task][model_name] = eval_binary_at_threshold(
                    y_test,
                    y_score,
                    threshold,
                )
                if prediction_path is not None:
                    _write_test_predictions(
                        prediction_path, task, model_name, seed, repeat_index,
                        test_indices, y_test, y_score, threshold,
                    )
            else:
                model = build_torch_model(model_name, X_train.shape[-1], args)
                train_loader = DataLoader(
                    SimpleDataset(X_train, y_train),
                    batch_size=int(args.batch_size),
                    shuffle=True,
                )
                val_loader = DataLoader(
                    SimpleDataset(X_val, y_val),
                    batch_size=int(args.batch_size),
                    shuffle=False,
                )
                test_loader = DataLoader(
                    SimpleDataset(X_test, y_test),
                    batch_size=int(args.batch_size),
                    shuffle=False,
                )
                counts = np.bincount(y_train, minlength=2).astype(np.float32)
                if args.class_weighted_loss and np.all(counts > 0):
                    weights = counts.sum() / np.maximum(counts, 1.0)
                    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
                else:
                    class_weights = None
                epoch_log = log_dir / f"epochs_{task}_{model_name}.csv"
                write_epoch_header(epoch_log)
                model = train_torch(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    epochs=int(args.epochs),
                    lr=float(args.lr),
                    patience=int(args.patience),
                    class_weights=class_weights,
                    epoch_log=epoch_log,
                    model_name=model_name,
                    early_stop_metric=str(args.early_stop_metric),
                )
                y_val_true, y_val_score = predict_torch_scores(model, val_loader, device)
                threshold = best_f1_threshold(y_val_true, y_val_score)
                val_results[task][model_name] = eval_binary_at_threshold(
                    y_val_true,
                    y_val_score,
                    threshold,
                )
                y_test_true, y_test_score = predict_torch_scores(model, test_loader, device)
                results[task][model_name] = eval_binary_at_threshold(
                    y_test_true,
                    y_test_score,
                    threshold,
                )
                if prediction_path is not None:
                    _write_test_predictions(
                        prediction_path, task, model_name, seed, repeat_index,
                        test_indices, y_test_true, y_test_score, threshold,
                    )
            logging.info(f"[{task.upper()}] model={model_name} done")

    (rep_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (rep_dir / "results_val.json").write_text(json.dumps(val_results, indent=2), encoding="utf-8")
    (rep_dir / "dataset_meta.json").write_text(json.dumps(bundle.meta, indent=2), encoding="utf-8")
    return results, val_results


def main() -> int:
    p = argparse.ArgumentParser(description="UCR Earthquakes benchmark.")
    p.add_argument(
        "--data_dir",
        default=str(REPO_ROOT / "data" / "ucr_earthquakes" / "raw"),
        help="Directory containing Earthquakes_TRAIN.txt and Earthquakes_TEST.txt.",
    )
    p.add_argument("--tasks", default="earthquakes")
    p.add_argument("--models", default="isn,cnn,lstm,gru,transformer")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val_frac", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument(
        "--early_stop_metric",
        default="f1",
        choices=["f1", "auroc", "auprc"],
        help="Validation metric used for early stopping and best checkpoint selection.",
    )
    p.add_argument("--balance_train", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--class_weighted_loss", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--gaussian_noise_std", type=float, default=0.0)
    p.add_argument("--normalize_minmax", action="store_true")
    p.add_argument("--window_zscore", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--rf_trees", type=int, default=300)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out_dir", default="output")
    p.add_argument("--export_test_predictions", action="store_true",
                   help="Write per-sample test predictions with ground truth and errors for each repeat.")
    p.add_argument("--plot_test_signals", action="store_true",
                   help="Plot every official test-set signal into repeat-level test_signal_plots folders.")

    p.add_argument("--isn_token_dim", type=int, default=64)
    p.add_argument("--isn_tokenizer_kernel", type=int, default=31)
    p.add_argument("--isn_tokenizer_stride", type=int, default=4)
    p.add_argument("--isn_tokenizer_kind", default="multiscale", choices=["conv", "cnn", "multiscale", "ms"])
    p.add_argument("--isn_tokenizer_kernels", default="")
    p.add_argument("--isn_max_tokens", type=int, default=256)
    p.add_argument("--isn_channel_attention", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_temporal_readout", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_residual_branch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_kpr_enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--isn_kpr_mixture", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--syn_H", type=int, default=12)
    p.add_argument("--syn_W", type=int, default=12)
    p.add_argument("--syn_R", type=int, default=16)
    p.add_argument("--bind_microsteps", type=int, default=4)
    p.add_argument("--syn_microsteps", type=int, default=6)
    p.add_argument("--dt_bind", type=float, default=0.25)
    p.add_argument("--dt_syn", type=float, default=0.15)
    p.add_argument("--kpr_K", type=int, default=3)
    p.add_argument(
        "--rnn_max_len",
        type=int,
        default=256,
        help="Adaptive-pool long sequences to this length before GRU/LSTM. Use 0 to disable.",
    )
    args = p.parse_args()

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
    (run_dir / "results_summary.json").write_text(
        json.dumps(_aggregate_entries(all_results), indent=2),
        encoding="utf-8",
    )
    (run_dir / "results_val_summary.json").write_text(
        json.dumps(_aggregate_entries(all_val_results), indent=2),
        encoding="utf-8",
    )
    if args.export_test_predictions:
        n_prediction_rows = _merge_test_predictions(run_dir)
        logging.info(f"Merged test predictions written to {run_dir / 'test_predictions.csv'} ({n_prediction_rows} rows)")
    if args.plot_test_signals:
        n_plots = _write_signal_plot_manifest(run_dir)
        logging.info(f"Test signal plot manifest written to {run_dir / 'test_signal_plot_manifest.csv'} ({n_plots} PNGs)")

    logging.info(f"All repeats written to {run_dir / 'results_all.json'}")
    logging.info(f"Summary written to {run_dir / 'results_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
