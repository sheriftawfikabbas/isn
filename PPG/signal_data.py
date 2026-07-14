from __future__ import annotations

import csv
from io import BytesIO
import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from zipfile import ZipFile

import numpy as np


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


def _resample_to_len(arr: np.ndarray, target_len: int) -> np.ndarray:
    values = np.asarray(arr, dtype=np.float32)
    if values.ndim == 1:
        values = values[:, None]
    if len(values) == target_len:
        return values.astype(np.float32, copy=False)
    if len(values) == 0:
        return np.zeros((target_len, values.shape[1] if values.ndim == 2 else 1), dtype=np.float32)
    src = np.linspace(0.0, 1.0, num=len(values), dtype=np.float32)
    dst = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)
    cols = [np.interp(dst, src, values[:, i]).astype(np.float32) for i in range(values.shape[1])]
    return np.stack(cols, axis=1).astype(np.float32)


def _ppg_dalia_signal(obj: dict, channels: Sequence[str]) -> Tuple[np.ndarray, List[str]]:
    wrist = obj.get("signal", {}).get("wrist", {})
    if "BVP" not in wrist:
        raise ValueError("PPG-DaLiA subject has no signal.wrist.BVP array.")
    bvp = np.asarray(wrist["BVP"], dtype=np.float32).reshape(-1, 1)
    selected_arrays: List[np.ndarray] = []
    selected_names: List[str] = []
    for channel in channels:
        name = str(channel).strip().lower()
        if name in ("ppg", "bvp", "wrist_bvp"):
            selected_arrays.append(bvp)
            selected_names.append("ppg")
        elif name in ("acc", "acc_x", "acc_y", "acc_z"):
            if "ACC" not in wrist:
                raise ValueError("Requested wrist ACC channel but signal.wrist.ACC is missing.")
            acc = _resample_to_len(np.asarray(wrist["ACC"], dtype=np.float32), len(bvp))
            if name == "acc":
                for idx, axis in enumerate(("x", "y", "z")):
                    selected_arrays.append(acc[:, idx:idx + 1])
                    selected_names.append(f"acc_{axis}")
            else:
                idx = {"acc_x": 0, "acc_y": 1, "acc_z": 2}[name]
                selected_arrays.append(acc[:, idx:idx + 1])
                selected_names.append(name)
        else:
            raise ValueError(f"Unsupported PPG-DaLiA channel '{channel}'. Use ppg,bvp,acc_x,acc_y,acc_z.")
    if not selected_arrays:
        selected_arrays = [bvp]
        selected_names = ["ppg"]
    return np.concatenate(selected_arrays, axis=1).astype(np.float32), selected_names


def _load_ppg_dalia_pkl(payload: bytes, source_name: str, channels: Sequence[str], hr_threshold: float) -> Tuple[np.ndarray, np.ndarray, str, List[str]]:
    obj = pickle.loads(payload, encoding="latin1")
    if not isinstance(obj, dict):
        raise ValueError(f"{source_name} did not decode to a dict.")
    signal, selected_names = _ppg_dalia_signal(obj, channels)
    if "label" not in obj:
        raise ValueError(f"{source_name} has no label array.")
    hr = np.asarray(obj["label"], dtype=np.float32).reshape(-1)
    hr_at_signal = _resample_to_len(hr, len(signal)).reshape(-1)
    labels = (hr_at_signal >= float(hr_threshold)).astype(np.int64)
    subject = str(obj.get("subject", Path(source_name).stem))
    return signal, labels, subject, selected_names


def _iter_ppg_dalia_payloads(path: Path):
    if path.suffix.lower() == ".pkl":
        yield path.name, path.read_bytes()
        return
    if path.suffix.lower() != ".zip":
        return
    with ZipFile(path, "r") as outer:
        names = outer.namelist()
        if "data.zip" in names:
            with ZipFile(BytesIO(outer.read("data.zip")), "r") as inner:
                for name in sorted(n for n in inner.namelist() if n.lower().endswith(".pkl")):
                    yield name, inner.read(name)
        else:
            for name in sorted(n for n in names if n.lower().endswith(".pkl")):
                yield name, outer.read(name)


def build_windows_from_ppg_dalia(
    input_paths: Sequence[Path],
    channels: Sequence[str],
    window_size: int,
    stride_size: int,
    min_positive_fraction: float,
    hr_threshold: float,
    dataset_name: str = "ppg",
    fs: float = 64.0,
) -> DatasetBundle:
    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    groups: List[str] = []
    selected_names: List[str] = []
    loaded_files = 0
    skipped_files = 0

    for path in input_paths:
        for source_name, payload in _iter_ppg_dalia_payloads(path):
            try:
                signal, labels, group, names = _load_ppg_dalia_pkl(payload, source_name, channels, hr_threshold)
            except Exception as exc:
                skipped_files += 1
                print(f"[skip] {path}:{source_name}: {exc}")
                continue
            X_file, y_file = extract_windows(signal, labels, window_size, stride_size, min_positive_fraction)
            if len(X_file) == 0:
                skipped_files += 1
                print(f"[skip] {path}:{source_name}: shorter than window_size={window_size}")
                continue
            xs.append(X_file)
            ys.append(y_file)
            groups.extend([group] * len(y_file))
            selected_names = names
            loaded_files += 1

    if not xs:
        raise ValueError("No windows were extracted from PPG-DaLiA files.")
    X = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    meta = {
        "dataset": dataset_name,
        "source_format": "ppg_dalia",
        "channel_names": selected_names,
        "fs": float(fs),
        "window_size": int(window_size),
        "stride_size": int(stride_size),
        "min_positive_fraction": float(min_positive_fraction),
        "n_source_files": int(loaded_files),
        "n_skipped_files": int(skipped_files),
        "label_policy": f"heart_rate >= {float(hr_threshold):g} bpm",
    }
    return DatasetBundle(X=X, y=y, groups=np.asarray(groups, dtype=str), meta=meta)
