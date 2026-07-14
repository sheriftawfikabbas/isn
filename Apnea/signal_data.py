from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import wfdb
    WFDB_OK = True
except Exception:
    wfdb = None
    WFDB_OK = False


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


def _require_wfdb(feature: str) -> None:
    if not WFDB_OK:
        raise ImportError(f"wfdb is required for {feature}.")


def _requested_apnea_channels(signal_cols: Sequence[str], available: Sequence[str]) -> Tuple[List[int], List[str]]:
    available_norm = [str(x).strip().lower() for x in available]
    requested = [str(x).strip().lower() for x in signal_cols if str(x).strip()]
    if not requested:
        requested = ["ecg"]
    indices: List[int] = []
    names: List[str] = []
    for req in requested:
        aliases = [req]
        if req in ("ecg", "airflow", "spo2", "resp_abd", "resp_thor"):
            aliases.append("ecg")
        found = None
        for alias in aliases:
            if alias in available_norm:
                found = available_norm.index(alias)
                break
        if found is not None and found not in indices:
            indices.append(found)
            names.append(str(available[found]))
    if not indices:
        indices = [0]
        names = [str(available[0]) if available else "ECG"]
    return indices, names


def _apnea_labels_from_ann(record_base: Path, n_samples: int, fs: float) -> np.ndarray:
    ann = wfdb.rdann(str(record_base), "apn")
    labels = np.zeros((int(n_samples),), dtype=np.int64)
    samples = np.asarray(ann.sample, dtype=np.int64)
    symbols = list(ann.symbol)
    if len(samples) == 0:
        return labels
    for i, start in enumerate(samples):
        end = int(samples[i + 1]) if i + 1 < len(samples) else min(int(n_samples), int(start + round(60.0 * fs)))
        start = max(0, min(int(start), int(n_samples)))
        end = max(start, min(end, int(n_samples)))
        labels[start:end] = 1 if str(symbols[i]).upper() == "A" else 0
    return labels


def build_windows_from_apnea_ecg(
    record_bases: Sequence[Path],
    signal_cols: Sequence[str],
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    dataset_name: str = "apnea",
    fs: float = 100.0,
) -> DatasetBundle:
    _require_wfdb("Apnea-ECG loading")
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    loaded_records = 0
    skipped_records = 0
    used_channels: List[str] = []

    for base in record_bases:
        try:
            rec = wfdb.rdrecord(str(base))
            if not (base.with_suffix(".apn")).exists():
                raise FileNotFoundError(f"Missing annotation file: {base.with_suffix('.apn')}")
            indices, names = _requested_apnea_channels(signal_cols, rec.sig_name)
            signal = np.asarray(rec.p_signal[:, indices], dtype=np.float32)
            labels = _apnea_labels_from_ann(base, len(signal), float(rec.fs))
        except Exception as exc:
            skipped_records += 1
            print(f"[skip] {base}: {exc}")
            continue
        X_file, y_file = extract_windows(signal, labels, window_size, stride_size, min_positive_fraction)
        if len(X_file) == 0:
            skipped_records += 1
            print(f"[skip] {base}: shorter than window_size={window_size}")
            continue
        xs.append(X_file)
        ys.append(y_file)
        groups.extend([base.name] * len(y_file))
        used_channels = names
        loaded_records += 1

    if not xs:
        raise ValueError("No windows were extracted from Apnea-ECG records.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": dataset_name,
        "source_format": "apnea_ecg",
        "channel_names": used_channels,
        "fs": float(fs),
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "n_source_files": int(loaded_records),
        "n_skipped_files": int(skipped_records),
        "label_policy": "WFDB apn symbol A -> 1, other symbols -> 0",
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)
