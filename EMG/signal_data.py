from __future__ import annotations

import csv
from io import BytesIO
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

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


def _require_scipy(feature: str) -> None:
    if not SCIPY_OK:
        raise ImportError(f"scipy is required for {feature}.")


def _emg_channel_indices(channel_names: Sequence[str], n_channels: int) -> List[int]:
    indices: List[int] = []
    for name in channel_names:
        raw = str(name).strip().lower()
        if not raw:
            continue
        if raw.startswith("emg_"):
            raw = raw.split("_", 1)[1]
        idx = int(raw) - 1
        if idx < 0 or idx >= n_channels:
            raise ValueError(f"EMG channel {name} is outside available 1..{n_channels}.")
        indices.append(idx)
    if not indices:
        indices = list(range(n_channels))
    return indices


def _load_ninapro_mat_bytes(payload: bytes, source_name: str, channel_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, str]:
    _require_scipy("NinaPro .mat loading")
    data = loadmat(BytesIO(payload))
    if "emg" not in data:
        raise ValueError(f"{source_name} has no 'emg' array.")
    label_key = "restimulus" if "restimulus" in data else "stimulus"
    if label_key not in data:
        raise ValueError(f"{source_name} has no restimulus/stimulus label array.")
    emg = np.asarray(data["emg"], dtype=np.float32)
    if emg.ndim != 2:
        raise ValueError(f"{source_name} emg must be [T, C], got {tuple(emg.shape)}")
    indices = _emg_channel_indices(channel_names, emg.shape[1])
    signal = emg[:, indices].astype(np.float32)
    labels = (np.asarray(data[label_key]).reshape(-1) > 0).astype(np.int64)
    if len(labels) != len(signal):
        raise ValueError(f"{source_name} emg/label length mismatch: {len(signal)} vs {len(labels)}")
    subject = int(np.asarray(data.get("subject", [[-1]])).reshape(-1)[0])
    exercise = int(np.asarray(data.get("exercise", [[-1]])).reshape(-1)[0])
    group = f"s{subject}_e{exercise}_{Path(source_name).stem}"
    return signal, labels, group


def build_windows_from_ninapro(
    input_paths: Sequence[Path],
    channel_names: Sequence[str],
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    dataset_name: str = "emg",
    fs: float = 1000.0,
) -> DatasetBundle:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    loaded_files = 0
    skipped_files = 0

    for path in input_paths:
        if path.suffix.lower() == ".zip":
            with ZipFile(path, "r") as zf:
                mat_names = [n for n in zf.namelist() if n.lower().endswith(".mat")]
                for name in sorted(mat_names):
                    try:
                        signal, labels, group = _load_ninapro_mat_bytes(zf.read(name), name, channel_names)
                    except Exception as exc:
                        skipped_files += 1
                        print(f"[skip] {path}:{name}: {exc}")
                        continue
                    X_file, y_file = extract_windows(signal, labels, window_size, stride_size, min_positive_fraction)
                    if len(X_file) == 0:
                        skipped_files += 1
                        print(f"[skip] {path}:{name}: shorter than window_size={window_size}")
                        continue
                    xs.append(X_file)
                    ys.append(y_file)
                    groups.extend([group] * len(y_file))
                    loaded_files += 1
        else:
            try:
                payload = path.read_bytes()
                signal, labels, group = _load_ninapro_mat_bytes(payload, path.name, channel_names)
            except Exception as exc:
                skipped_files += 1
                print(f"[skip] {path}: {exc}")
                continue
            X_file, y_file = extract_windows(signal, labels, window_size, stride_size, min_positive_fraction)
            if len(X_file) == 0:
                skipped_files += 1
                print(f"[skip] {path}: shorter than window_size={window_size}")
                continue
            xs.append(X_file)
            ys.append(y_file)
            groups.extend([group] * len(y_file))
            loaded_files += 1

    if not xs:
        raise ValueError("No windows were extracted from NinaPro files.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    selected = [f"emg_{i + 1}" for i in _emg_channel_indices(channel_names, X.shape[2] if not channel_names else 10)]
    meta = {
        "dataset": dataset_name,
        "source_format": "ninapro_db1",
        "channel_names": selected,
        "fs": float(fs),
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "n_source_files": int(loaded_files),
        "n_skipped_files": int(skipped_files),
        "label_policy": "restimulus > 0, falling back to stimulus > 0",
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)
