from __future__ import annotations

import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.io import loadmat
    SCIPY_OK = True
except Exception:
    loadmat = None
    SCIPY_OK = False


@dataclass
class DatasetBundle:
    X: np.ndarray
    y: np.ndarray
    groups: Optional[np.ndarray]
    meta: Dict[str, object]


def apply_window_zscore(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    mean = arr.mean(axis=1, keepdims=True)
    std = arr.std(axis=1, keepdims=True)
    return ((arr - mean) / (std + 1e-6)).astype(np.float32)


def apply_window_minmax(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    x_min = arr.min(axis=1, keepdims=True)
    x_max = arr.max(axis=1, keepdims=True)
    return (((arr - x_min) / (x_max - x_min + 1e-6)) * 2.0 - 1.0).astype(np.float32)


def load_windowed_npz(path: Path) -> DatasetBundle:
    data = np.load(path, allow_pickle=True)
    if "X" not in data or "y" not in data:
        raise ValueError(f"NPZ must contain X and y: {path}")
    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64).reshape(-1)
    groups = np.asarray(data["groups"]).reshape(-1).astype(str) if "groups" in data else None
    if X.ndim == 2:
        X = X[:, :, None]
    if X.ndim != 3:
        raise ValueError(f"Expected X to have shape [N, T, C], got {tuple(X.shape)}")
    if len(X) != len(y):
        raise ValueError(f"Mismatched X/y lengths: {len(X)} vs {len(y)}")
    if groups is not None and len(groups) != len(y):
        raise ValueError(f"Mismatched X/groups lengths: {len(X)} vs {len(groups)}")

    meta: Dict[str, object] = {"source": str(path)}
    if "channel_names" in data:
        meta["channel_names"] = [str(x) for x in np.asarray(data["channel_names"]).reshape(-1).tolist()]
    if "fs" in data:
        fs_arr = np.asarray(data["fs"]).reshape(-1)
        if len(fs_arr):
            meta["fs"] = float(fs_arr[0])
    if "meta_json" in data:
        raw = np.asarray(data["meta_json"]).reshape(-1)
        if len(raw):
            try:
                meta.update(json.loads(str(raw[0])))
            except Exception:
                pass
    return DatasetBundle(X=X, y=y, groups=groups, meta=meta)


def save_windowed_npz(path: Path, bundle: DatasetBundle) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(bundle.meta, sort_keys=True)
    groups = bundle.groups if bundle.groups is not None else np.asarray([], dtype="<U1")
    channels = np.asarray(bundle.meta.get("channel_names", []), dtype="<U64")
    fs = np.asarray([float(bundle.meta.get("fs", 0.0))], dtype=np.float32)
    np.savez_compressed(
        path,
        X=np.asarray(bundle.X, dtype=np.float32),
        y=np.asarray(bundle.y, dtype=np.int64),
        groups=np.asarray(groups),
        channel_names=channels,
        fs=fs,
        meta_json=np.asarray([meta_json]),
    )


def _read_csv_matrix(path: Path, signal_cols: Sequence[str], label_col: str, group_col: str) -> Tuple[np.ndarray, np.ndarray, Optional[str]]:
    rows: List[dict] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = [c for c in signal_cols if c not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing signal columns in {path}: {missing}")
        if label_col and label_col not in reader.fieldnames:
            raise ValueError(f"Missing label column in {path}: {label_col}")
        if group_col and group_col not in reader.fieldnames:
            raise ValueError(f"Missing group column in {path}: {group_col}")
        rows.extend(reader)
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")

    X = np.asarray([[float(r[c]) for c in signal_cols] for r in rows], dtype=np.float32)
    labels = np.asarray([int(float(r[label_col])) if label_col else 0 for r in rows], dtype=np.int64)
    group = str(rows[0][group_col]) if group_col else path.stem
    return X, labels, group


def extract_windows(
    signal: np.ndarray,
    sample_labels: np.ndarray,
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
) -> Tuple[np.ndarray, np.ndarray]:
    if signal.ndim == 1:
        signal = signal[:, None]
    if signal.ndim != 2:
        raise ValueError(f"Expected signal [T, C], got {tuple(signal.shape)}")
    labels = np.asarray(sample_labels, dtype=np.int64).reshape(-1)
    if len(labels) != len(signal):
        raise ValueError(f"Signal/label length mismatch: {len(signal)} vs {len(labels)}")
    win = int(window_size)
    stride = int(stride_size)
    if win <= 0 or stride <= 0:
        raise ValueError("window_size and stride_size must be positive.")

    xs: List[np.ndarray] = []
    ys: List[int] = []
    threshold = max(1, int(round(float(min_positive_fraction) * win)))
    for start in range(0, max(0, len(signal) - win) + 1, stride):
        end = start + win
        xs.append(signal[start:end].copy())
        ys.append(int((labels[start:end] > 0).sum() >= threshold))
    if not xs:
        return np.zeros((0, win, signal.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)


def build_windows_from_csv(
    csv_paths: Sequence[Path],
    signal_cols: Sequence[str],
    label_col: str,
    group_col: str,
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    dataset_name: str,
    fs: float = 0.0,
) -> DatasetBundle:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    for path in csv_paths:
        signal, sample_labels, group = _read_csv_matrix(path, signal_cols, label_col, group_col)
        X_file, y_file = extract_windows(signal, sample_labels, window_size, stride_size, min_positive_fraction)
        if len(X_file) == 0:
            continue
        xs.append(X_file)
        ys.append(y_file)
        groups.extend([group or path.stem] * len(y_file))
    if not xs:
        raise ValueError("No windows were extracted.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": dataset_name,
        "source_format": "csv_sample_labels",
        "channel_names": list(signal_cols),
        "fs": float(fs),
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "n_source_files": int(len(csv_paths)),
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)


def _clean_header(name: str) -> str:
    return str(name).strip().replace("\ufeff", "")


def _parse_float_or_nan(text: object) -> float:
    try:
        val = float(str(text).strip())
    except Exception:
        return float("nan")
    if not math.isfinite(val):
        return float("nan")
    return val


def _cic_label_to_binary(text: object) -> int:
    label = str(text).strip().upper()
    return 0 if label == "BENIGN" else 1


def _read_cicids2017_csv(path: Path, max_rows_per_file: int = 0) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        header_map = {_clean_header(h): h for h in reader.fieldnames}
        if "Label" not in header_map:
            raise ValueError(f"CICIDS2017 CSV is missing Label column: {path}")
        label_col = header_map["Label"]
        feature_cols = [raw for clean, raw in header_map.items() if clean != "Label"]
        rows: List[List[float]] = []
        labels: List[int] = []
        for row_idx, row in enumerate(reader):
            if max_rows_per_file > 0 and row_idx >= max_rows_per_file:
                break
            vals = [_parse_float_or_nan(row.get(col, "")) for col in feature_cols]
            if all(math.isnan(v) for v in vals):
                continue
            rows.append(vals)
            labels.append(_cic_label_to_binary(row.get(label_col, "")))
    if not rows:
        raise ValueError(f"No usable rows found in {path}")
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0).astype(np.float32)
    nan_rows, nan_cols = np.where(~np.isfinite(X))
    if len(nan_rows):
        X[nan_rows, nan_cols] = col_means[nan_cols]
    return X, y, [_clean_header(c) for c in feature_cols]


def build_windows_from_cicids2017_csv(
    csv_paths: Sequence[Path],
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    max_rows_per_file: int = 0,
) -> DatasetBundle:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    channel_names: Optional[List[str]] = None
    loaded_files = 0
    skipped_files = 0

    for path in csv_paths:
        try:
            signal, sample_labels, cols = _read_cicids2017_csv(path, max_rows_per_file=max_rows_per_file)
        except Exception as exc:
            skipped_files += 1
            print(f"[skip] {path}: {exc}")
            continue
        if channel_names is None:
            channel_names = cols
        elif cols != channel_names:
            skipped_files += 1
            print(f"[skip] {path}: feature columns differ from previous CICIDS2017 files")
            continue
        X_file, y_file = extract_windows(
            signal,
            sample_labels,
            window_size=window_size,
            stride_size=stride_size,
            min_positive_fraction=min_positive_fraction,
        )
        if len(X_file) == 0:
            skipped_files += 1
            print(f"[skip] {path}: shorter than window_size={window_size}")
            continue
        xs.append(X_file)
        ys.append(y_file)
        groups.extend([path.stem] * len(y_file))
        loaded_files += 1

    if not xs:
        raise ValueError("No CICIDS2017 windows were extracted.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": "network_intrusion",
        "source_format": "cicids2017_csv",
        "channel_names": channel_names or [],
        "fs": 0.0,
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "max_rows_per_file": int(max_rows_per_file),
        "n_source_files": int(loaded_files),
        "n_skipped_files": int(skipped_files),
        "label_policy": "BENIGN=0, any attack label=1",
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)


def _require_scipy(feature: str) -> None:
    if not SCIPY_OK:
        raise ImportError(f"scipy is required for {feature}.")


def _find_cwru_channel(data: Dict[str, object], channel: str) -> np.ndarray:
    suffix = f"_{channel.upper()}_TIME"
    matches = [k for k in data.keys() if not k.startswith("__") and k.upper().endswith(suffix)]
    if not matches:
        available = [k for k in data.keys() if not k.startswith("__")]
        raise ValueError(f"No CWRU channel ending in {suffix}. Available keys: {available}")
    arr = np.asarray(data[matches[0]], dtype=np.float32).reshape(-1)
    return arr


def _cwru_label_from_path(path: Path) -> int:
    parts = {p.lower() for p in path.parts}
    name = path.stem.lower()
    if "normal" in parts or name.startswith("normal"):
        return 0
    if "ir" in name:
        return 1
    if re.search(r"(^|[^a-z])b\d+", name) or name.startswith("b"):
        return 2
    if "or" in name:
        return 3
    return 1


def build_windows_from_cwru_mat(
    mat_paths: Sequence[Path],
    mat_channels: Sequence[str],
    window_size: int,
    stride_size: int,
    dataset_name: str = "industrial_vibration",
    fs: float = 12000.0,
) -> DatasetBundle:
    _require_scipy("CWRU .mat loading")
    channels = [str(c).strip().upper() for c in mat_channels if str(c).strip()]
    if not channels:
        raise ValueError("At least one CWRU channel is required, e.g. DE or DE,FE,BA.")

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    loaded_files = 0
    skipped_files = 0

    for path in mat_paths:
        data = loadmat(path)
        try:
            series = [_find_cwru_channel(data, ch) for ch in channels]
        except ValueError as exc:
            skipped_files += 1
            print(f"[skip] {path}: {exc}")
            continue
        min_len = min(len(s) for s in series)
        if min_len <= 0:
            skipped_files += 1
            print(f"[skip] {path}: empty selected channels")
            continue
        signal = np.stack([s[:min_len] for s in series], axis=1).astype(np.float32)
        file_label = _cwru_label_from_path(path)
        win = int(window_size)
        stride = int(stride_size)
        starts = range(0, max(0, len(signal) - win) + 1, stride)
        windows = [signal[start:start + win].copy() for start in starts]
        if windows:
            X_file = np.asarray(windows, dtype=np.float32)
            y_file = np.full((len(X_file),), file_label, dtype=np.int64)
        else:
            X_file = np.zeros((0, win, signal.shape[1]), dtype=np.float32)
            y_file = np.zeros((0,), dtype=np.int64)
        if len(X_file) == 0:
            skipped_files += 1
            print(f"[skip] {path}: shorter than window_size={window_size}")
            continue
        xs.append(X_file)
        ys.append(y_file)
        group = f"{path.parent.name}/{path.stem}"
        groups.extend([group] * len(y_file))
        loaded_files += 1

    if not xs:
        raise ValueError("No windows were extracted from CWRU .mat files.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": dataset_name,
        "source_format": "cwru_mat",
        "channel_names": channels,
        "fs": float(fs),
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "n_source_files": int(loaded_files),
        "n_skipped_files": int(skipped_files),
        "label_policy": "0=normal, 1=inner race, 2=ball, 3=outer race",
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)
