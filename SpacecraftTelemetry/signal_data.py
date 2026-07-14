from __future__ import annotations

import csv
import ast
import json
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


def _read_labeled_anomalies(path: Path) -> Dict[str, List[Tuple[int, int]]]:
    out: Dict[str, List[Tuple[int, int]]] = {}
    with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        for row in reader:
            chan = str(row.get("chan_id", "")).strip()
            if not chan:
                continue
            raw = row.get("anomaly_sequences", "[]")
            try:
                seqs = ast.literal_eval(raw)
            except Exception:
                seqs = []
            intervals: List[Tuple[int, int]] = []
            for item in seqs:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    start, end = int(item[0]), int(item[1])
                    if end > start:
                        intervals.append((start, end))
            out[chan] = intervals
    return out


def _labels_from_intervals(n: int, intervals: Sequence[Tuple[int, int]]) -> np.ndarray:
    y = np.zeros((int(n),), dtype=np.int64)
    for start, end in intervals:
        s = max(0, int(start))
        e = min(int(n), int(end))
        if e > s:
            y[s:e] = 1
    return y


def build_windows_from_nasa_smap_msl(
    root_dir: Path,
    split: str,
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    max_channels: int = 0,
) -> DatasetBundle:
    root_dir = Path(root_dir)
    data_root = root_dir / "nasa_smap_msl" / "data" if (root_dir / "nasa_smap_msl" / "data").exists() else root_dir / "data"
    if not data_root.exists():
        raise ValueError(f"Could not find NASA SMAP/MSL data directory under {root_dir}")
    split_dir = data_root / split
    if not split_dir.exists():
        raise ValueError(f"Could not find NASA split directory: {split_dir}")
    labels_path = root_dir / "labeled_anomalies.csv"
    if not labels_path.exists():
        labels_path = root_dir / "nasa_smap_msl" / "labeled_anomalies.csv"
    if not labels_path.exists():
        raise ValueError(f"Could not find labeled_anomalies.csv under {root_dir}")
    anomaly_map = _read_labeled_anomalies(labels_path)

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    feature_counts: Dict[int, int] = {}
    npy_paths = sorted(split_dir.glob("*.npy"))
    if max_channels > 0:
        npy_paths = npy_paths[: int(max_channels)]
    loaded = 0
    skipped = 0
    n_features = 0
    for path in npy_paths:
        chan = path.stem
        arr = np.asarray(np.load(path), dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim != 2:
            skipped += 1
            print(f"[skip] {path}: expected [T,C], got {arr.shape}")
            continue
        if split == "test":
            sample_labels = _labels_from_intervals(len(arr), anomaly_map.get(chan, []))
        else:
            sample_labels = np.zeros((len(arr),), dtype=np.int64)
        X_file, y_file = extract_windows(arr, sample_labels, window_size, stride_size, min_positive_fraction)
        if len(X_file) == 0:
            skipped += 1
            print(f"[skip] {path}: shorter than window_size={window_size}")
            continue
        xs.append(X_file)
        ys.append(y_file)
        groups.extend([chan] * len(y_file))
        loaded += 1
        n_features = int(arr.shape[1])
        feature_counts[n_features] = feature_counts.get(n_features, 0) + 1
    if not xs:
        raise ValueError("No NASA SMAP/MSL windows were extracted.")
    max_features = max(int(x.shape[2]) for x in xs)
    if any(int(x.shape[2]) != max_features for x in xs):
        padded: List[np.ndarray] = []
        for x in xs:
            if int(x.shape[2]) == max_features:
                padded.append(x)
                continue
            pad_width = max_features - int(x.shape[2])
            padded.append(np.pad(x, ((0, 0), (0, 0), (0, pad_width)), mode="constant"))
        xs = padded
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": "spacecraft_telemetry",
        "source_format": "nasa_smap_msl",
        "split": split,
        "channel_names": [f"x{i}" for i in range(max_features)],
        "fs": 0.0,
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "n_source_files": int(loaded),
        "n_skipped_files": int(skipped),
        "feature_counts": {str(k): int(v) for k, v in sorted(feature_counts.items())},
        "padded_feature_dim": int(max_features),
        "label_policy": "test anomaly_sequences intervals from labeled_anomalies.csv; train split treated as normal",
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)


def _read_nab_windows_json(path: Path) -> Dict[str, List[Tuple[str, str]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, List[Tuple[str, str]]] = {}
    for rel, intervals in raw.items():
        pairs: List[Tuple[str, str]] = []
        for item in intervals:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                pairs.append((str(item[0]), str(item[1])))
        out[str(rel)] = pairs
    return out


def build_windows_from_nab(
    root_dir: Path,
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    subset: str = "realAWSCloudwatch",
    max_files: int = 0,
) -> DatasetBundle:
    root_dir = Path(root_dir)
    nab_root = root_dir / "nab" if (root_dir / "nab").exists() else root_dir
    data_root = nab_root / "data"
    labels_path = nab_root / "labels" / "combined_windows.json"
    if not data_root.exists() or not labels_path.exists():
        raise ValueError(f"Could not find NAB data/labels under {nab_root}")
    window_map = _read_nab_windows_json(labels_path)
    csv_paths = sorted((data_root / subset).glob("*.csv")) if subset else sorted(data_root.glob("*/*.csv"))
    if max_files > 0:
        csv_paths = csv_paths[: int(max_files)]
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    loaded = 0
    skipped = 0
    for path in csv_paths:
        rel = str(path.relative_to(data_root))
        rows: List[Tuple[str, float]] = []
        with open(path, "r", newline="", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "value" not in reader.fieldnames or "timestamp" not in reader.fieldnames:
                skipped += 1
                continue
            for row in reader:
                try:
                    rows.append((str(row["timestamp"]), float(row["value"])))
                except Exception:
                    pass
        if not rows:
            skipped += 1
            continue
        signal = np.asarray([[v] for _, v in rows], dtype=np.float32)
        sample_labels = np.zeros((len(rows),), dtype=np.int64)
        intervals = window_map.get(rel, [])
        timestamps = [ts for ts, _ in rows]
        for i, ts in enumerate(timestamps):
            if any(start <= ts <= end for start, end in intervals):
                sample_labels[i] = 1
        X_file, y_file = extract_windows(signal, sample_labels, window_size, stride_size, min_positive_fraction)
        if len(X_file) == 0:
            skipped += 1
            continue
        xs.append(X_file)
        ys.append(y_file)
        groups.extend([rel] * len(y_file))
        loaded += 1
    if not xs:
        raise ValueError("No NAB windows were extracted.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": "spacecraft_telemetry",
        "source_format": "nab",
        "subset": subset,
        "channel_names": ["value"],
        "fs": 0.0,
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "n_source_files": int(loaded),
        "n_skipped_files": int(skipped),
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
