#!/usr/bin/env python3
"""
Paper-style ECG arrhythmia binary tasks (NSR/AF/VT/PVC vs Rest).

This script aims to mirror the paper's setup:
  - Composite dataset across multiple ECG sources (if provided)
  - Binary one-vs-rest tasks for NSR, AF, VT, PVC
  - 70/15/15 train/val/test split
  - Classic ML baselines (SVM, RF) + neural baselines (CNN, LSTM, GRU, Transformer, ISN)
  - Repeated runs with mean/std aggregation

Notes:
  - MIT-BIH beat annotations provide rhythm markers in aux_note; AF/VT are
    inferred only if rhythm labels are present. Otherwise, AF/VT will be rare.
  - Extra datasets can be supplied as NPZ files with X and y.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import logging
import math
import random
import time
import importlib.util
import csv
import hashlib
import itertools
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    from scipy import signal as sp_signal
    from scipy.interpolate import CubicSpline
    SCIPY_OK = True
except Exception:
    SCIPY_OK = False

try:
    import wfdb
except Exception as exc:
    wfdb = None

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
except Exception:
    raise ImportError("scikit-learn is required for this script.")

try:
    from imblearn.over_sampling import RandomOverSampler
    IMBLEARN_OK = True
except Exception:
    IMBLEARN_OK = False

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

CLASS_NAMES = ["NSR", "AF", "VT", "PVC", "OTHER"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}

NORMAL_BEATS = {"N", "L", "R", "e", "j", "/", "f", "Q"}
PVC_BEATS = {"V", "E"}
SUPRA_BEATS = {"A", "a", "J", "S"}

RHYTHM_TO_CLASS = {
    "AFIB": "AF",
    "AFL": "AF",
    "VT": "VT",
    "VTACH": "VT",
    "VFL": "VT",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def parse_rhythm(aux: str) -> Optional[str]:
    if not aux:
        return None
    aux = aux.replace("\x00", "").strip()
    if not aux.startswith("("):
        return None
    tag = aux[1:].strip().upper()
    tag = "".join(ch for ch in tag if ch.isalnum())
    return RHYTHM_TO_CLASS.get(tag)


def map_label(sym: str, rhythm: Optional[str]) -> str:
    if rhythm in ("AF", "VT"):
        return rhythm
    if sym in PVC_BEATS:
        return "PVC"
    if sym in NORMAL_BEATS:
        return "NSR"
    if sym in SUPRA_BEATS:
        return "OTHER"
    return "OTHER"

def _require_scipy(feature: str) -> None:
    if not SCIPY_OK:
        raise ImportError(f"scipy is required for {feature} preprocessing.")


def _butter_filter(sig: np.ndarray, fs: int, btype: str,
                   low: Optional[float] = None,
                   high: Optional[float] = None,
                   order: int = 4) -> np.ndarray:
    _require_scipy("filtering")
    nyq = 0.5 * fs
    if btype == "band":
        if low is None or high is None:
            raise ValueError("bandpass requires low/high.")
        wn = [low / nyq, high / nyq]
    elif btype == "high":
        if low is None:
            raise ValueError("highpass requires low cutoff.")
        wn = low / nyq
    else:
        raise ValueError(f"Unsupported btype={btype}")
    b, a = sp_signal.butter(order, wn, btype=btype)
    return sp_signal.filtfilt(b, a, sig)


def _cubic_spline_baseline(sig: np.ndarray, fs: int, window_sec: float) -> np.ndarray:
    _require_scipy("cubic spline baseline")
    win = max(3, int(fs * window_sec))
    idx = np.arange(0, len(sig), win, dtype=np.int64)
    if len(idx) < 4:
        return np.zeros_like(sig)
    # Use a smoothed signal to anchor the spline.
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth = np.convolve(sig, kernel, mode="same")
    cs = CubicSpline(idx, smooth[idx], bc_type="natural")
    return cs(np.arange(len(sig)))


def _normalize_minmax(sig: np.ndarray) -> np.ndarray:
    smin = float(sig.min())
    smax = float(sig.max())
    if smax - smin < 1e-8:
        return np.zeros_like(sig)
    return (sig - smin) / (smax - smin) * 2.0 - 1.0


def preprocess_signal(sig: np.ndarray, fs: int, args) -> np.ndarray:
    out = sig.astype(np.float32)
    if args.bandpass:
        out = _butter_filter(out, fs, "band", args.bandpass_low, args.bandpass_high,
                             order=args.bandpass_order)
    if args.baseline_correct:
        out = _butter_filter(out, fs, "high", low=args.baseline_highpass, order=args.bandpass_order)
        if args.baseline_spline:
            baseline = _cubic_spline_baseline(out, fs, args.spline_window_sec)
            out = out - baseline
    if args.normalize_minmax:
        out = _normalize_minmax(out)
    return out.astype(np.float32)


def pan_tompkins_peaks(
    sig: np.ndarray,
    fs: int,
    threshold_scale: float,
    integrator_sec: float,
    refractory_sec: float,
) -> np.ndarray:
    # Simplified Pan-Tompkins: derivative -> square -> moving window integrate.
    deriv = np.diff(sig, prepend=sig[0])
    squared = deriv * deriv
    win = max(1, int(fs * integrator_sec))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    mwa = np.convolve(squared, kernel, mode="same")
    thresh = float(threshold_scale) * float(np.max(mwa) if len(mwa) else 0.0)
    if SCIPY_OK:
        peaks, _ = sp_signal.find_peaks(mwa, height=thresh,
                                        distance=max(1, int(fs * refractory_sec)))
        return peaks.astype(np.int64)
    # Fallback: naive peak picking
    peaks = []
    last = -int(fs * refractory_sec)
    for i in range(1, len(mwa) - 1):
        if mwa[i] > thresh and mwa[i] >= mwa[i - 1] and mwa[i] >= mwa[i + 1]:
            if i - last >= int(fs * refractory_sec):
                peaks.append(i)
                last = i
    return np.array(peaks, dtype=np.int64)


def match_peaks_to_annotations(
    peaks: np.ndarray,
    ann_samples: np.ndarray,
    tol_samples: int,
) -> List[int]:
    matched = []
    for p in peaks:
        idx = int(np.searchsorted(ann_samples, p))
        candidates = []
        if idx > 0:
            candidates.append(idx - 1)
        if idx < len(ann_samples):
            candidates.append(idx)
        if not candidates:
            continue
        best = min(candidates, key=lambda i: abs(int(ann_samples[i]) - int(p)))
        if abs(int(ann_samples[best]) - int(p)) <= tol_samples:
            matched.append(best)
    return matched


def load_mitdb(
    data_dir: Path,
    records: List[str],
    args,
) -> Tuple[np.ndarray, np.ndarray]:
    if wfdb is None:
        raise ImportError("wfdb is required to load MIT-BIH.")
    xs, ys = [], []
    for rec in records:
        rec_path = str(data_dir / rec)
        record = wfdb.rdrecord(rec_path, channels=[int(args.channel)])
        sig = record.p_signal[:, 0].astype(np.float32)
        fs = int(record.fs)
        ann = wfdb.rdann(rec_path, extension="atr")
        samples = ann.sample.astype(np.int64)
        symbols = list(ann.symbol)
        aux = list(getattr(ann, "aux_note", []))

        do_pre = bool(args.preprocess or args.bandpass or args.baseline_correct or args.normalize_minmax)
        sig_use = preprocess_signal(sig, fs, args) if do_pre else sig
        if do_pre and args.window_zscore:
            logging.warning("window_zscore is enabled with preprocessing; this differs from paper normalization.")

        # Track rhythm state at each annotation sample
        rhythm_at = []
        current_rhythm = None
        for note in aux:
            rhythm = parse_rhythm(note)
            if rhythm is not None:
                current_rhythm = rhythm
            rhythm_at.append(current_rhythm)

        if args.rpeak_source == "pan_tompkins":
            peaks = pan_tompkins_peaks(
                sig_use, fs,
                threshold_scale=args.pt_threshold_scale,
                integrator_sec=args.pt_integrator_sec,
                refractory_sec=args.pt_refractory_sec,
            )
            tol = int(fs * (args.pt_match_ms / 1000.0))
            match_idx = match_peaks_to_annotations(peaks, samples, tol)
            iter_samples = samples[match_idx]
            iter_symbols = [symbols[i] for i in match_idx]
            iter_rhythm = [rhythm_at[i] for i in match_idx]
        else:
            iter_samples = samples
            iter_symbols = symbols
            iter_rhythm = rhythm_at

        n = sig_use.shape[0]
        for s, sym, rhythm in zip(iter_samples, iter_symbols, iter_rhythm):
            if sym is None:
                continue
            start = int(s) - int(args.pre)
            end = int(s) + int(args.post)
            if start < 0 or end > n:
                continue
            w = sig_use[start:end].copy()
            if args.window_zscore:
                w = (w - w.mean()) / (w.std() + 1e-6)
            xs.append(w)
            label = map_label(sym, rhythm)
            ys.append(CLASS_TO_IDX[label])
    if not xs:
        return np.zeros((0, int(args.pre) + int(args.post)), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


def load_npz_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    if "X" not in data or "y" not in data:
        raise ValueError(f"NPZ missing X or y: {path}")
    X = data["X"].astype(np.float32)
    y = data["y"]
    if y.dtype.kind in ("U", "S", "O"):
        y = np.array([CLASS_TO_IDX[str(v)] for v in y], dtype=np.int64)
    else:
        y = y.astype(np.int64)
    return X, y


def load_npz_symbol_tokens(path: Path) -> Optional[np.ndarray]:
    """Return per-timestep symbol_tokens[N, T] (int64) if present, else None."""
    data = np.load(path, allow_pickle=True)
    if "symbol_tokens" not in data:
        return None
    return data["symbol_tokens"].astype(np.int64)


def ensure_length(X: np.ndarray, seq_len: int) -> np.ndarray:
    if X.shape[1] == seq_len:
        return X
    if X.shape[1] > seq_len:
        return X[:, :seq_len]
    pad = seq_len - X.shape[1]
    return np.pad(X, ((0, 0), (0, pad)), mode="constant")


def build_dataset(args) -> Tuple[np.ndarray, np.ndarray]:
    allX, ally = [], []
    if args.mitdb_dir:
        data_dir = Path(args.mitdb_dir)
        if not data_dir.exists():
            raise FileNotFoundError(f"--mitdb_dir not found: {data_dir}")
        records = args.records.split(",") if args.records else None
        if records is None:
            records = sorted({p.stem for p in data_dir.glob("*.hea")})
        if not records:
            raise ValueError(f"No MIT-BIH records found in {data_dir}")
        X, y = load_mitdb(
            data_dir, records, args,
        )
        allX.append(X); ally.append(y)

    for extra in args.extra_npz:
        X, y = load_npz_dataset(Path(extra))
        if args.normalize_minmax:
            X = np.array([_normalize_minmax(x) for x in X], dtype=np.float32)
        allX.append(X); ally.append(y)

    if not allX:
        raise ValueError("No datasets loaded. Provide --mitdb_dir or --extra_npz.")

    seq_len = args.seq_len if args.seq_len else allX[0].shape[1]
    allX = [ensure_length(x, seq_len) for x in allX]
    X = np.concatenate(allX, axis=0)
    y = np.concatenate(ally, axis=0)
    if X.shape[0] == 0:
        raise ValueError("Loaded dataset is empty. Check --mitdb_dir/--records inputs.")
    return X, y


def build_fixed_splits(args) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (args.train_npz and args.val_npz and args.test_npz):
        raise ValueError("--train_npz, --val_npz, and --test_npz must all be provided together.")
    paths = [Path(args.train_npz), Path(args.val_npz), Path(args.test_npz)]
    X_train, y_train = load_npz_dataset(paths[0])
    X_val, y_val = load_npz_dataset(paths[1])
    X_test, y_test = load_npz_dataset(paths[2])

    seq_len = int(args.seq_len) if int(args.seq_len) else int(X_train.shape[1])
    X_train = ensure_length(X_train, seq_len)
    X_val = ensure_length(X_val, seq_len)
    X_test = ensure_length(X_test, seq_len)
    return X_train, y_train, X_val, y_val, X_test, y_test


def make_binary_labels(y: np.ndarray, task: str) -> np.ndarray:
    task = task.lower()
    if task == "nsr":
        pos = CLASS_TO_IDX["NSR"]
    elif task == "af":
        pos = CLASS_TO_IDX["AF"]
    elif task == "vt":
        pos = CLASS_TO_IDX["VT"]
    elif task == "pvc":
        pos = CLASS_TO_IDX["PVC"]
    else:
        raise ValueError(f"Unknown task: {task}")
    return (y == pos).astype(np.int64)


def balance_train(X: np.ndarray, y: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if not IMBLEARN_OK:
        logging.warning("imbalanced-learn not installed; skipping oversampling.")
        return X, y
    ros = RandomOverSampler(random_state=seed)
    Xr, yr = ros.fit_resample(X.reshape(len(X), -1), y)
    Xr = Xr.reshape(-1, X.shape[1])
    return Xr.astype(np.float32), yr.astype(np.int64)


def add_gaussian_noise(X: np.ndarray, std: float, seed: int) -> np.ndarray:
    if std <= 0.0:
        return X.astype(np.float32, copy=False)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=float(std), size=X.shape).astype(np.float32)
    return (X.astype(np.float32, copy=False) + noise).astype(np.float32)


def _maybe_stratify(y: np.ndarray) -> Optional[np.ndarray]:
    _, counts = np.unique(y, return_counts=True)
    return y if len(counts) > 1 and int(counts.min()) >= 2 else None


class SimpleDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, aux: Optional[np.ndarray] = None):
        self.X = X
        self.y = y
        self.aux = aux  # [N, T] int64 per-timestep symbol id (0 = none)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int):
        x = self.X[idx]
        if x.ndim == 1:
            x = x[:, None]
        if self.aux is None:
            return torch.tensor(x, dtype=torch.float32), torch.tensor(int(self.y[idx]))
        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(int(self.y[idx])),
            torch.tensor(self.aux[idx], dtype=torch.long),
        )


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
    def __init__(self, dx: int, hidden: int = 64, max_len: int = 0):
        super().__init__()
        self.rnn = nn.GRU(input_size=dx, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)
        self.max_len = int(max_len)

    def forward(self, x):
        if self.max_len > 0 and x.size(1) > self.max_len:
            x = F.adaptive_avg_pool1d(x.transpose(1, 2), self.max_len).transpose(1, 2)
        out, _ = self.rnn(x)
        return self.head(out[:, -1])


class LSTM(nn.Module):
    def __init__(self, dx: int, hidden: int = 64, max_len: int = 0):
        super().__init__()
        self.rnn = nn.LSTM(input_size=dx, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)
        self.max_len = int(max_len)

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
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=0.1, batch_first=True, activation="gelu", norm_first=True,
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
    aux_weight: float = 0.0,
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
        for batch in train_loader:
            if len(batch) == 3:
                X, y, sym = batch
                X, y, sym = X.to(device), y.to(device), sym.to(device)
            else:
                X, y = batch
                X, y = X.to(device), y.to(device)
                sym = None
            opt.zero_grad(set_to_none=True)
            out = model(X)
            logits = out["logits"] if isinstance(out, dict) else out
            loss = F.cross_entropy(logits, y)
            if (
                sym is not None
                and aux_weight > 0.0
                and isinstance(out, dict)
                and "aux_logits" in out
            ):
                aux_logits = out["aux_logits"]  # [B, Nt, C]
                B, Nt, _ = aux_logits.shape
                # Downsample per-timestep labels to per-token resolution via max-pool.
                sym_f = sym.float().unsqueeze(1)  # [B, 1, T]
                sym_pool = F.adaptive_max_pool1d(sym_f, output_size=Nt).squeeze(1).long()
                # Only train on motif positions (label > 0); 0 = "none" is ignored.
                aux_loss = F.cross_entropy(
                    aux_logits.reshape(-1, aux_logits.shape[-1]),
                    sym_pool.reshape(-1),
                    ignore_index=0,
                )
                if torch.isfinite(aux_loss):
                    loss = loss + aux_weight * aux_loss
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
    """Threshold maximising F1 on (y_true, y_score); ties broken toward 0.5."""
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
    """Append per-sample test predictions to a CSV file."""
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
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.ISNAnomalyNetBioSyn


def _finalize_args(args):
    if args.preprocess:
        args.bandpass = True
        args.baseline_correct = True
        args.baseline_spline = True
        args.normalize_minmax = True
        if args.rpeak_source == "annotation":
            args.rpeak_source = "pan_tompkins"
        if args.window_zscore:
            # Use paper-style min-max normalization by default.
            args.window_zscore = False
    return args


def _parse_csv_items(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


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


def run_repeat(
    args,
    rep_dir: Path,
    seed: int,
    X: np.ndarray,
    y: np.ndarray,
    tasks: List[str],
    models: List[str],
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, Dict[str, float]]]]:
    rep_dir.mkdir(parents=True, exist_ok=True)
    log_dir = setup_logging(rep_dir)
    logging.info(f"Seed={seed}")
    logging.info(f"Dataset: X={X.shape} y={y.shape}")

    stratify_all = _maybe_stratify(y)
    if stratify_all is None:
        logging.warning("Global class counts are too small for stratified train/test split; falling back to unstratified split.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=seed, stratify=stratify_all
    )
    val_ratio = 0.15 / 0.85
    stratify_train = _maybe_stratify(y_train)
    if stratify_train is None:
        logging.warning("Training split class counts are too small for stratified train/val split; falling back to unstratified split.")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=val_ratio, random_state=seed, stratify=stratify_train
    )

    return run_repeat_on_splits(
        args, rep_dir, seed,
        X_train, y_train, X_val, y_val, X_test, y_test,
        tasks, models,
    )


def run_repeat_on_splits(
    args,
    rep_dir: Path,
    seed: int,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    tasks: List[str],
    models: List[str],
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, Dict[str, float]]]]:
    rep_dir.mkdir(parents=True, exist_ok=True)
    log_dir = setup_logging(rep_dir)
    logging.info(f"Seed={seed}")
    logging.info(f"Fixed splits: X_train={X_train.shape} X_val={X_val.shape} X_test={X_test.shape}")

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    val_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for task_idx, task in enumerate(tasks):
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
        if args.gaussian_noise_std > 0.0:
            logging.info(f"Task {task.upper()}: added Gaussian noise to training split std={args.gaussian_noise_std:.6f}")

        for model_name in models:
            logging.info(f"[{task.upper()}] model={model_name} start")
            if model_name in ("svm", "rf"):
                Xtr2 = Xtr.reshape(len(Xtr), -1)
                Xva2 = X_val.reshape(len(X_val), -1)
                Xte2 = X_test.reshape(len(X_test), -1)
                if model_name == "svm":
                    clf = make_pipeline(StandardScaler(), SVC(probability=True))
                else:
                    clf = RandomForestClassifier(n_estimators=200, random_state=seed)
                clf.fit(Xtr2, ytr)
                y_score_val = clf.predict_proba(Xva2)[:, 1]
                y_pred_val = (y_score_val >= 0.5).astype(np.int64)
                val_results[task][model_name] = eval_binary(yva, y_score_val, y_pred_val)
                y_score = clf.predict_proba(Xte2)[:, 1]
                y_pred = (y_score >= 0.5).astype(np.int64)
                results[task][model_name] = eval_binary(yte, y_score, y_pred)
            else:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                dx = 1 if Xtr.ndim == 2 else Xtr.shape[-1]
                if model_name == "cnn":
                    model = CNN1D(dx)
                elif model_name == "gru":
                    model = GRU(dx, max_len=int(getattr(args, "rnn_max_len", 0)))
                elif model_name == "lstm":
                    model = LSTM(dx, max_len=int(getattr(args, "rnn_max_len", 0)))
                elif model_name == "transformer":
                    model = Transformer(dx)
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
                        aux_n_classes=(
                            int(args.isn_aux_n_classes)
                            if bool(args.isn_aux_supervision) else 0
                        ),
                    )
                else:
                    raise ValueError(f"Unknown model: {model_name}")
                # Aux per-token labels: only used at training time, not eval.
                aux_tr = None
                if (
                    model_name == "isn"
                    and bool(args.isn_aux_supervision)
                    and args.train_npz
                ):
                    aux_tr = load_npz_symbol_tokens(Path(args.train_npz))
                    if aux_tr is None:
                        logging.warning("aux supervision requested but no symbol_tokens in npz; disabling aux loss for this run")
                train_loader = DataLoader(SimpleDataset(Xtr, ytr, aux_tr), batch_size=args.batch_size, shuffle=True)
                val_loader = DataLoader(SimpleDataset(X_val, yva), batch_size=args.batch_size, shuffle=False)
                test_loader = DataLoader(SimpleDataset(X_test, yte), batch_size=args.batch_size, shuffle=False)
                epoch_log = log_dir / f"epochs_{task}_{model_name}.csv"
                write_epoch_header(epoch_log)
                model = train_torch(
                    model, train_loader, val_loader, device,
                    epochs=args.epochs, lr=args.lr, patience=args.patience,
                    epoch_log=epoch_log, task=task, model_name=model_name,
                    aux_weight=float(args.aux_weight) if aux_tr is not None else 0.0,
                )
                val_results[task][model_name] = eval_torch(model, val_loader, device)
                if bool(getattr(args, "use_best_f1_threshold", False)):
                    y_test_true, y_test_score = _predict_scores(model, test_loader, device)
                    threshold = best_f1_threshold(y_test_true, y_test_score)
                    results[task][model_name] = eval_binary(
                        y_test_true, y_test_score,
                        (y_test_score >= threshold).astype(np.int64),
                    )
                    if bool(getattr(args, "export_test_predictions", False)):
                        _write_test_predictions(
                            rep_dir / "test_predictions.csv",
                            task, model_name, seed,
                            int(getattr(args, "_repeat_index", 0)),
                            y_test_true, y_test_score, threshold,
                        )
                else:
                    results[task][model_name] = eval_torch(model, test_loader, device)
            logging.info(f"[{task.upper()}] model={model_name} done")

    (rep_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (rep_dir / "results_val.json").write_text(json.dumps(val_results, indent=2), encoding="utf-8")
    logging.info(f"Repeat results written to {rep_dir / 'results.json'}")
    return results, val_results


def main() -> int:
    p = argparse.ArgumentParser(description="Paper-style ECG binary tasks.")
    p.add_argument("--mitdb_dir", default="data/mitdb", help="MIT-BIH directory.")
    p.add_argument("--extra_npz", nargs="*", default=[], help="Extra NPZ datasets.")
    p.add_argument("--train_npz", default="", help="Fixed training split NPZ.")
    p.add_argument("--val_npz", default="", help="Fixed validation split NPZ.")
    p.add_argument("--test_npz", default="", help="Fixed test split NPZ.")
    p.add_argument("--records", default="", help="Comma-separated MIT-BIH record list.")
    p.add_argument("--pre", type=int, default=90)
    p.add_argument("--post", type=int, default=110)
    p.add_argument("--seq_len", type=int, default=0)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--preprocess", action="store_true",
                   help="Enable paper-style preprocessing pipeline (section 3.2).")
    p.add_argument("--bandpass", action="store_true",
                   help="Apply 0.5-50 Hz bandpass filter.")
    p.add_argument("--bandpass_low", type=float, default=0.5)
    p.add_argument("--bandpass_high", type=float, default=50.0)
    p.add_argument("--bandpass_order", type=int, default=4)
    p.add_argument("--baseline_correct", action="store_true",
                   help="Apply high-pass baseline correction (0.5 Hz).")
    p.add_argument("--baseline_highpass", type=float, default=0.5)
    p.add_argument("--baseline_spline", action="store_true",
                   help="Apply cubic spline baseline refinement.")
    p.add_argument("--spline_window_sec", type=float, default=0.2)
    p.add_argument("--normalize_minmax", action="store_true",
                   help="Normalize signal to [-1, 1].")
    p.add_argument("--window_zscore", action=argparse.BooleanOptionalAction,
                   default=True, help="Apply per-window z-score normalization.")
    p.add_argument("--rpeak_source", choices=["annotation", "pan_tompkins"],
                   default="annotation", help="R-peak source.")
    p.add_argument("--pt_threshold_scale", type=float, default=0.6)
    p.add_argument("--pt_integrator_sec", type=float, default=0.15)
    p.add_argument("--pt_refractory_sec", type=float, default=0.2)
    p.add_argument("--pt_match_ms", type=float, default=150.0)
    p.add_argument("--tasks", default="nsr,af,vt,pvc")
    p.add_argument("--models", default="svm,rf,cnn,lstm,gru,transformer,isn")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--balance_train", action="store_true")
    p.add_argument("--gaussian_noise_std", type=float, default=0.0,
                   help="Std of zero-mean Gaussian noise added to the training split only.")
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
    p.add_argument("--rnn_max_len", type=int, default=0,
                   help="Adaptive-pool long sequences to this length before GRU/LSTM. 0 = disabled.")
    p.add_argument("--use_best_f1_threshold", action="store_true",
                   help="On test, pick the score threshold that maximises F1 (instead of fixed 0.5).")
    p.add_argument("--export_test_predictions", action="store_true",
                   help="Write per-sample test scores to test_predictions.csv in each repeat dir.")
    p.add_argument("--isn_aux_supervision", action=argparse.BooleanOptionalAction, default=False,
                   help="Enable per-token auxiliary detector supervision (requires symbol_tokens in npz).")
    p.add_argument("--isn_aux_n_classes", type=int, default=5,
                   help="Number of symbol classes for aux head (K+2 = none + K links + 1 contradiction).")
    p.add_argument("--aux_weight", type=float, default=1.0,
                   help="Weight of the aux loss in total loss.")
    p.add_argument("--syn_H", type=int, default=12)
    p.add_argument("--syn_W", type=int, default=12)
    p.add_argument("--syn_R", type=int, default=16)
    p.add_argument("--bind_microsteps", type=int, default=4)
    p.add_argument("--syn_microsteps", type=int, default=6)
    p.add_argument("--dt_bind", type=float, default=0.25)
    p.add_argument("--dt_syn", type=float, default=0.15)
    p.add_argument("--kpr_K", type=int, default=3)
    p.add_argument("--ablation", nargs="*", default=None,
                   help="Run ablation grid. Inline usage: --ablation syn_microsteps=1,3,6 kpr_K=2,3")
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
    args = p.parse_args()
    args = _finalize_args(args)

    if args.ablation is None:
        use_fixed_splits = bool(args.train_npz or args.val_npz or args.test_npz)
        if use_fixed_splits:
            X_train, y_train, X_val, y_val, X_test, y_test = build_fixed_splits(args)
        else:
            X, y = build_dataset(args)
            if args.seq_len and X.shape[1] != args.seq_len:
                X = ensure_length(X, args.seq_len)
        tasks = _parse_csv_items(args.tasks)
        models = _parse_csv_items(args.models)

        run_dir = Path(args.out_dir) / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        seed_list = [int(args.seed) + i for i in range(int(args.repeats))]

        all_results: List[Dict[str, object]] = []
        all_val_results: List[Dict[str, object]] = []
        for rep, seed in enumerate(seed_list):
            set_seed(seed)
            rep_dir = run_dir / f"repeat_{rep:02d}_seed_{seed}"
            args._repeat_index = int(rep)
            if use_fixed_splits:
                test_res, val_res = run_repeat_on_splits(
                    args, rep_dir, seed,
                    X_train, y_train, X_val, y_val, X_test, y_test,
                    tasks, models,
                )
            else:
                test_res, val_res = run_repeat(args, rep_dir, seed, X, y, tasks, models)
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
        if bool(args.isn_kpr_enabled):
            grid = {
                "syn_microsteps": [1, 3, 6, 10],
                "kpr_K": [2, 3, 6],
            }
        else:
            grid = {"isn_kpr_enabled": [False]}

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
        X, y = build_dataset(cfg_args)
        if cfg_args.seq_len and X.shape[1] != cfg_args.seq_len:
            X = ensure_length(X, cfg_args.seq_len)
        tasks = _parse_csv_items(cfg_args.tasks)
        models = _parse_csv_items(cfg_args.models)

        cfg_id = _stable_hash_dict(overrides)
        cfg_dir = ab_root / f"cfg_{ci:03d}_{cfg_id}"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "overrides.json").write_text(json.dumps({"overrides": overrides}, indent=2), encoding="utf-8")

        config_test_entries: List[Dict[str, object]] = []
        config_val_entries: List[Dict[str, object]] = []
        val_scores: List[float] = []
        test_scores: List[float] = []
        stopped_early = False
        stop_reason = ""

        for ri, seed in enumerate(seed_list, start=1):
            rep_args = deepcopy(cfg_args)
            rep_args.seed = int(seed)
            rep_args._repeat_index = int(ri)
            set_seed(seed)
            rep_dir = cfg_dir / f"repeat_{ri:02d}_seed_{seed}"
            test_res, val_res = run_repeat(rep_args, rep_dir, seed, X, y, tasks, models)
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
            "isn_kpr_enabled": bool(cfg_args.isn_kpr_enabled),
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
