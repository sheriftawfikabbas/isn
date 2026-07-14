#!/usr/bin/env python3
"""
Simple KPR-specific weak-motif sequence world.

This generator creates the cleanest stress test for kinetic proofreading (KPR):
large transient distractors are not anomalies, isolated weak motifs are not
anomalies, and motif count/energy are matched across classes. The label is only
whether weak motif evidence recurs with valid close spacing long enough for a
K-step cascade to survive.

Signal model:

    x_t = b_t + eta_t + d_t + epsilon * sum_i m(t - c_i)

where b_t is a low-frequency background, eta_t is noise, d_t is a large
class-independent transient distractor process, m is one weak biphasic motif,
and c_i are motif centers.

Default class rule:

    y=1: 10 weak motifs with valid close spacing
    y=0: the same 10 motif budget split into two-motif clusters by reset gaps

Outputs match the existing synthetic generator contract:
    train.npz / val.npz / test.npz with X, y, anomaly_mask, distractor_mask, meta
    train.txt / val.txt / test.txt flattened text copies
    metadata.json, sanity_check.json, examples.png
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


@dataclass
class KPRSimpleConfig:
    T: int = 200
    C: int = 1
    pos_frac: float = 0.5

    # Background and noise.
    base_freq_cycles: float = 3.0
    base_amp_range: Tuple[float, float] = (0.55, 0.85)
    harmonic_amp_range: Tuple[float, float] = (0.03, 0.10)
    noise_std: float = 0.08
    ar_noise_std: float = 0.045
    ar_rho: float = 0.92

    # Label-relevant weak motifs. These are deliberately much smaller than the
    # transient distractors and only modestly above the noise scale.
    motif_count: int = 10
    motif_width_range: Tuple[int, int] = (5, 6)
    motif_amp_range: Tuple[float, float] = (0.20, 0.30)
    valid_step_range: Tuple[int, int] = (5, 7)
    reset_gap_range: Tuple[int, int] = (18, 24)
    negative_cluster_len: int = 2

    # Label-balanced decoy two-motif bursts in both classes.
    decoy_count_range: Tuple[int, int] = (1, 2)
    decoy_len_range: Tuple[int, int] = (2, 3)
    decoy_step_range: Tuple[int, int] = (5, 7)
    decoy_amp_scale_range: Tuple[float, float] = (0.85, 1.15)

    # Large transient distractors, deliberately class-independent.
    distractor_count_range: Tuple[int, int] = (2, 4)
    distractor_amp_range: Tuple[float, float] = (4.0, 7.0)
    distractor_width_range: Tuple[int, int] = (1, 2)
    distractor_prob: float = 1.0

    multichannel_motif_decay: float = 0.75


def ar1_noise(T: int, std: float, rho: float) -> np.ndarray:
    eps = np.random.randn(T).astype(np.float32) * std
    z = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        z[t] = rho * z[t - 1] + eps[t]
    return z


def sinusoidal_base(T: int, cfg: KPRSimpleConfig, channel: int = 0) -> np.ndarray:
    u = np.linspace(0.0, 1.0, T, endpoint=False, dtype=np.float32)
    phase = np.random.uniform(0.0, 2.0 * np.pi) + channel * np.random.uniform(0.3, 0.9)
    amp = np.random.uniform(*cfg.base_amp_range)
    harm_amp = np.random.uniform(*cfg.harmonic_amp_range)
    x = amp * np.sin(2.0 * np.pi * cfg.base_freq_cycles * u + phase)
    x += harm_amp * np.sin(2.0 * np.pi * 2.0 * cfg.base_freq_cycles * u + 0.5 * phase)
    x += np.random.randn(T).astype(np.float32) * cfg.noise_std
    x += ar1_noise(T, cfg.ar_noise_std, cfg.ar_rho)
    return x.astype(np.float32)


def gaussian_spike(T: int, center: int, width: int, amp: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float32)
    sigma = max(0.5, float(width) / 2.0)
    return amp * np.exp(-0.5 * ((t - float(center)) / sigma) ** 2).astype(np.float32)


def weak_motif(T: int, center: int, width: int, amp: float, sign: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float32)
    sigma = max(1.0, float(width) / 2.5)
    main = np.exp(-0.5 * ((t - float(center)) / sigma) ** 2)
    shoulder = 0.40 * np.exp(-0.5 * ((t - float(center + width)) / (sigma * 1.35)) ** 2)
    return (float(sign) * float(amp) * (main - shoulder)).astype(np.float32)


def add_transient_distractors(
    x: np.ndarray,
    cfg: KPRSimpleConfig,
    forbidden_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    T = cfg.T
    out = x.copy()
    mask = np.zeros(T, dtype=np.float32)
    events: List[Dict[str, Any]] = []
    if np.random.rand() > cfg.distractor_prob:
        return out, mask, events
    n_spikes = int(np.random.randint(cfg.distractor_count_range[0], cfg.distractor_count_range[1] + 1))
    for _ in range(n_spikes):
        width = int(np.random.randint(cfg.distractor_width_range[0], cfg.distractor_width_range[1] + 1))
        amp = float(np.random.uniform(*cfg.distractor_amp_range) * np.random.choice([-1.0, 1.0]))
        for _attempt in range(50):
            center = int(np.random.randint(4, T - 4))
            if forbidden_mask is None or forbidden_mask[center] < 0.5 or np.random.rand() < 0.2:
                break
        spike = gaussian_spike(T, center, width, amp)
        out += spike
        local = np.abs(spike) > (0.05 * abs(amp))
        mask[local] = 1.0
        events.append({"center": center, "width": width, "amp": amp})
    return out.astype(np.float32), mask.astype(np.float32), events


def sample_centers(label: int, cfg: KPRSimpleConfig) -> Tuple[np.ndarray, str]:
    T = cfg.T
    n = int(cfg.motif_count)
    max_width = int(cfg.motif_width_range[1])
    margin = max_width + 8
    for _attempt in range(400):
        if int(label) == 1:
            steps = np.random.randint(cfg.valid_step_range[0], cfg.valid_step_range[1] + 1, size=n - 1)
            span = int(np.sum(steps))
            low = margin
            high = T - span - margin
            if high <= low:
                continue
            first = int(np.random.randint(low, high))
            centers = first + np.concatenate([[0], np.cumsum(steps)]).astype(np.int64)
            return centers.astype(np.int64), "valid_close_motif_train"

        cluster_len = max(1, min(int(cfg.negative_cluster_len), n))
        gaps: List[int] = []
        remaining = n
        while remaining > 0:
            take = min(cluster_len, remaining)
            for _ in range(take - 1):
                gaps.append(int(np.random.randint(cfg.valid_step_range[0], cfg.valid_step_range[1] + 1)))
            remaining -= take
            if remaining > 0:
                gaps.append(int(np.random.randint(cfg.reset_gap_range[0], cfg.reset_gap_range[1] + 1)))
        steps = np.asarray(gaps, dtype=np.int64)
        span = int(np.sum(steps))
        low = margin
        high = T - span - margin
        if high <= low:
            continue
        first = int(np.random.randint(low, high))
        centers = first + np.concatenate([[0], np.cumsum(steps)]).astype(np.int64)
        return centers.astype(np.int64), "matched_two_motif_clusters_with_reset_gaps"
    raise RuntimeError("Could not sample motif centers that fit inside the window")


def motif_sequence(T: int, cfg: KPRSimpleConfig, label: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    centers, kind = sample_centers(label, cfg)
    n = int(cfg.motif_count)
    widths = np.random.randint(cfg.motif_width_range[0], cfg.motif_width_range[1] + 1, size=n)
    amp_base = float(np.random.uniform(*cfg.motif_amp_range))
    amps = amp_base * np.random.uniform(0.92, 1.08, size=n)
    sign = float(np.random.choice([-1.0, 1.0]))

    signal = np.zeros(T, dtype=np.float32)
    mask = np.zeros(T, dtype=np.float32)
    events: List[Dict[str, Any]] = []
    for center, width, amp in zip(centers, widths, amps):
        pulse = weak_motif(T, int(center), int(width), float(amp), sign)
        signal += pulse
        local = np.abs(pulse) > (0.08 * abs(float(amp)))
        mask[local] = 1.0
        events.append({"center": int(center), "width": int(width), "amp": float(amp), "sign": sign})

    return signal.astype(np.float32), mask.astype(np.float32), {
        "rule": "longest_valid_close_motif_run",
        "sequence_kind": kind,
        "count": n,
        "events": events,
        "valid_step_range": [int(cfg.valid_step_range[0]), int(cfg.valid_step_range[1])],
        "reset_gap_range": [int(cfg.reset_gap_range[0]), int(cfg.reset_gap_range[1])],
        "total_abs_energy": float(np.abs(signal).sum()),
        "signed_area": float(signal.sum()),
    }


def decoy_bursts(T: int, cfg: KPRSimpleConfig) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    n_decoys = int(np.random.randint(cfg.decoy_count_range[0], cfg.decoy_count_range[1] + 1)) if cfg.decoy_count_range[1] > 0 else 0
    signal = np.zeros(T, dtype=np.float32)
    mask = np.zeros(T, dtype=np.float32)
    metas: List[Dict[str, Any]] = []
    max_width = int(cfg.motif_width_range[1])
    for _ in range(n_decoys):
        n = int(np.random.randint(cfg.decoy_len_range[0], cfg.decoy_len_range[1] + 1))
        step = int(np.random.randint(cfg.decoy_step_range[0], cfg.decoy_step_range[1] + 1))
        span = (n - 1) * step
        low = max_width + 8
        high = T - span - max_width - 8
        if high <= low:
            continue
        first = int(np.random.randint(low, high))
        centers = first + np.arange(n, dtype=np.int64) * step
        sign = float(np.random.choice([-1.0, 1.0]))
        amp_base = float(np.random.uniform(*cfg.motif_amp_range) * np.random.uniform(*cfg.decoy_amp_scale_range))
        events: List[Dict[str, Any]] = []
        for center in centers:
            width = int(np.random.randint(cfg.motif_width_range[0], cfg.motif_width_range[1] + 1))
            amp = amp_base * float(np.random.uniform(0.92, 1.08))
            pulse = weak_motif(T, int(center), width, amp, sign)
            signal += pulse
            local = np.abs(pulse) > (0.08 * abs(float(amp)))
            mask[local] = 1.0
            events.append({"center": int(center), "width": width, "amp": float(amp), "sign": sign})
        metas.append({"kind": "label_balanced_short_motif_decoy", "events": events})
    return signal.astype(np.float32), mask.astype(np.float32), metas


def make_one_sequence(label: int, cfg: KPRSimpleConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    T, C = cfg.T, cfg.C
    X = np.zeros((T, C), dtype=np.float32)
    distractor_mask_total = np.zeros(T, dtype=np.float32)
    motif_signal, motif_mask, motif_meta = motif_sequence(T, cfg, label)
    decoy_signal, decoy_mask, decoy_meta = decoy_bursts(T, cfg)

    meta: Dict[str, Any] = {"label": int(label), "channels": []}
    if int(label) == 1:
        meta["true_anomaly"] = motif_meta
        meta["matched_weak_control"] = None
    else:
        meta["true_anomaly"] = None
        meta["matched_weak_control"] = motif_meta
    if decoy_meta:
        meta["label_balanced_decoys"] = decoy_meta

    for c in range(C):
        decay = cfg.multichannel_motif_decay ** c
        x = sinusoidal_base(T, cfg, channel=c)
        x += decay * motif_signal
        x += decay * decoy_signal
        x, dmask, devents = add_transient_distractors(x, cfg, forbidden_mask=motif_mask)
        distractor_mask_total = np.maximum(distractor_mask_total, dmask)
        X[:, c] = x
        meta["channels"].append({"channel": c, "distractors": devents})

    X *= np.random.uniform(0.9, 1.1)
    return X.astype(np.float32), motif_mask.astype(np.float32), distractor_mask_total.astype(np.float32), meta


def make_dataset(n: int, cfg: KPRSimpleConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    X = np.zeros((n, cfg.T, cfg.C), dtype=np.float32)
    y = (np.random.rand(n) < cfg.pos_frac).astype(np.int64)
    anomaly_masks = np.zeros((n, cfg.T), dtype=np.float32)
    distractor_masks = np.zeros((n, cfg.T), dtype=np.float32)
    metas: List[Dict[str, Any]] = []
    for i in range(n):
        X[i], anomaly_masks[i], distractor_masks[i], meta = make_one_sequence(int(y[i]), cfg)
        metas.append(meta)
    perm = np.random.permutation(n)
    return X[perm], y[perm], anomaly_masks[perm], distractor_masks[perm], [metas[i] for i in perm]


def rank_auc(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        for k in np.where(counts > 1)[0]:
            idx = inverse == k
            ranks[idx] = ranks[idx].mean()
    rank_sum_pos = ranks[pos].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def timing_rule_score_from_meta(item: Dict[str, Any]) -> float:
    event_meta = item.get("true_anomaly") or item.get("matched_weak_control") or {}
    events = event_meta.get("events", [])
    centers = sorted(float(ev["center"]) for ev in events if "center" in ev)
    if not centers:
        return 0.0
    valid_min, valid_max = event_meta.get("valid_step_range", [5, 7])
    longest = 1
    current = 1
    for step in np.diff(np.asarray(centers, dtype=np.float32)):
        if float(valid_min) <= float(step) <= float(valid_max):
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return float(longest) / float(max(1, len(centers)))


def rolling_mean_abs(a: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float32) / float(window)
    return np.convolve(np.abs(a), kernel, mode="same")


def sinusoid_residual_score(x: np.ndarray, base_freq_cycles: float) -> np.ndarray:
    T = x.shape[0]
    u = np.linspace(0.0, 1.0, T, endpoint=False)
    A = np.stack([
        np.sin(2.0 * np.pi * base_freq_cycles * u),
        np.cos(2.0 * np.pi * base_freq_cycles * u),
        np.sin(2.0 * np.pi * 2.0 * base_freq_cycles * u),
        np.cos(2.0 * np.pi * 2.0 * base_freq_cycles * u),
        np.ones(T),
    ], axis=1)
    x_fit = np.clip(x.astype(np.float64), -2.5, 2.5)
    coef, *_ = np.linalg.lstsq(A, x_fit, rcond=None)
    fit = A @ coef
    return (x.astype(np.float64) - fit).astype(np.float32)


def sanity_check_detectors(X: np.ndarray, y: np.ndarray, cfg: KPRSimpleConfig, meta: List[Dict[str, Any]]) -> Dict[str, float]:
    x0 = X[:, :, 0]
    instant_max_abs = np.max(np.abs(x0), axis=1)
    instant_max_positive = np.max(x0, axis=1)
    spike_count = (np.abs(x0) > 3.0).sum(axis=1)
    broad_persistence = []
    for i in range(X.shape[0]):
        residual = sinusoid_residual_score(x0[i], cfg.base_freq_cycles)
        residual = np.clip(residual, -0.45, 0.45)
        broad_persistence.append(np.max(rolling_mean_abs(residual, window=35)))
    broad_persistence = np.asarray(broad_persistence, dtype=np.float32)
    oracle = np.asarray([timing_rule_score_from_meta(m) for m in meta], dtype=np.float32)
    return {
        "instant_max_abs_auc": rank_auc(y, instant_max_abs),
        "instant_max_positive_auc": rank_auc(y, instant_max_positive),
        "spike_count_auc": rank_auc(y, spike_count),
        "broad_persistence_proxy_auc": rank_auc(y, broad_persistence),
        "timing_rule_oracle_auc": rank_auc(y, oracle),
        "mean_max_abs_y0": float(instant_max_abs[y == 0].mean()) if np.any(y == 0) else float("nan"),
        "mean_max_abs_y1": float(instant_max_abs[y == 1].mean()) if np.any(y == 1) else float("nan"),
        "mean_timing_oracle_y0": float(oracle[y == 0].mean()) if np.any(y == 0) else float("nan"),
        "mean_timing_oracle_y1": float(oracle[y == 1].mean()) if np.any(y == 1) else float("nan"),
    }


def save_txt(X: np.ndarray, y: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    N, T, C = X.shape
    columns = [f"x{t}_ch{c}" for t in range(T) for c in range(C)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("id,label," + ",".join(columns) + "\n")
        for i in range(N):
            flat = X[i].reshape(-1)
            row = [str(i), str(int(y[i]))] + [f"{v:.7f}" for v in flat]
            f.write(",".join(row) + "\n")


def save_split(out_dir: Path, name: str, X: np.ndarray, y: np.ndarray, anomaly_mask: np.ndarray, distractor_mask: np.ndarray, meta: List[Dict[str, Any]]) -> None:
    np.savez_compressed(
        out_dir / f"{name}.npz",
        X=X.astype(np.float32),
        y=y.astype(np.int64),
        anomaly_mask=anomaly_mask.astype(np.float32),
        distractor_mask=distractor_mask.astype(np.float32),
        meta=np.asarray(meta, dtype=object),
    )
    save_txt(X, y, out_dir / f"{name}.txt")


def plot_examples(out_dir: Path, X: np.ndarray, y: np.ndarray, anomaly_mask: np.ndarray, distractor_mask: np.ndarray, n_each: int = 4) -> None:
    if plt is None:
        return
    idx0 = np.where(y == 0)[0][:n_each]
    idx1 = np.where(y == 1)[0][:n_each]
    idxs = list(idx0) + list(idx1)
    if not idxs:
        return
    fig, axes = plt.subplots(len(idxs), 1, figsize=(13, 2.25 * len(idxs)), sharex=True)
    if len(idxs) == 1:
        axes = [axes]
    t = np.arange(X.shape[1])
    for ax, i in zip(axes, idxs):
        sig = X[i, :, 0]
        ax.plot(t, sig, lw=1.1, label="signal ch0")
        ymin = float(sig.min())
        ymax = float(sig.max())
        if distractor_mask[i].max() > 0:
            ax.fill_between(t, ymin, ymax, where=distractor_mask[i] > 0.5, alpha=0.15, label="transient distractor")
        if anomaly_mask[i].max() > 0:
            ax.fill_between(t, ymin, ymax, where=anomaly_mask[i] > 0.5, alpha=0.20, label="label-relevant weak motifs")
        ax.set_title(f"label={int(y[i])} | max_abs={np.max(np.abs(sig)):.2f}")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("timestep")
    fig.tight_layout()
    fig.savefig(out_dir / "examples.png", dpi=160)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate simple KPR-specific weak-motif sequence data.")
    p.add_argument("--out_dir", type=str, default="data/synthetic_kpr_simple")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--T", type=int, default=200)
    p.add_argument("--C", type=int, default=1)
    p.add_argument("--n_train", type=int, default=8000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--pos_frac", type=float, default=0.5)
    p.add_argument("--noise_std", type=float, default=0.08)
    p.add_argument("--motif_count", type=int, default=10)
    p.add_argument("--motif_amp_min", type=float, default=0.20)
    p.add_argument("--motif_amp_max", type=float, default=0.30)
    p.add_argument("--valid_step_min", type=int, default=5)
    p.add_argument("--valid_step_max", type=int, default=7)
    p.add_argument("--reset_gap_min", type=int, default=18)
    p.add_argument("--reset_gap_max", type=int, default=24)
    p.add_argument("--negative_cluster_len", type=int, default=2)
    p.add_argument("--decoy_min_count", type=int, default=1)
    p.add_argument("--decoy_max_count", type=int, default=2)
    p.add_argument("--distractor_amp_min", type=float, default=4.0)
    p.add_argument("--distractor_amp_max", type=float, default=7.0)
    p.add_argument("--distractor_min_count", type=int, default=2)
    p.add_argument("--distractor_max_count", type=int, default=4)
    # Compatibility with existing synthetic wrapper arguments.
    p.add_argument("--model_path", type=str, default="")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--token_dim", type=int, default=64)
    p.add_argument("--syn_H", type=int, default=12)
    p.add_argument("--syn_W", type=int, default=12)
    p.add_argument("--syn_R", type=int, default=16)
    p.add_argument("--kpr_K", type=int, default=3)
    return p.parse_args()


def build_cfg(args: argparse.Namespace) -> KPRSimpleConfig:
    return KPRSimpleConfig(
        T=int(args.T),
        C=int(args.C),
        pos_frac=float(args.pos_frac),
        noise_std=float(args.noise_std),
        motif_count=int(args.motif_count),
        motif_amp_range=(float(args.motif_amp_min), float(args.motif_amp_max)),
        valid_step_range=(int(args.valid_step_min), int(args.valid_step_max)),
        reset_gap_range=(int(args.reset_gap_min), int(args.reset_gap_max)),
        negative_cluster_len=int(args.negative_cluster_len),
        decoy_count_range=(int(args.decoy_min_count), int(args.decoy_max_count)),
        distractor_count_range=(int(args.distractor_min_count), int(args.distractor_max_count)),
        distractor_amp_range=(float(args.distractor_amp_min), float(args.distractor_amp_max)),
    )


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    cfg = build_cfg(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Xtr, ytr, atr, dtr, mtr = make_dataset(int(args.n_train), cfg)
    Xva, yva, ava, dva, mva = make_dataset(int(args.n_val), cfg)
    Xte, yte, ate, dte, mte = make_dataset(int(args.n_test), cfg)

    save_split(out_dir, "train", Xtr, ytr, atr, dtr, mtr)
    save_split(out_dir, "val", Xva, yva, ava, dva, mva)
    save_split(out_dir, "test", Xte, yte, ate, dte, mte)

    sanity = {
        "train": sanity_check_detectors(Xtr, ytr, cfg, mtr),
        "val": sanity_check_detectors(Xva, yva, cfg, mva),
        "test": sanity_check_detectors(Xte, yte, cfg, mte),
    }
    metadata = {
        "name": "KPR-only-style weak motif sequence world",
        "intent": "The label is survival of repeated weak motif evidence through valid close spacing; amplitude, count, energy and distractors are class-matched.",
        "equation": "x_t = b_t + eta_t + d_t + epsilon * sum_i m(t - c_i)",
        "class_rule": {
            "positive_y1": "same weak motif appears repeatedly with valid close spacing",
            "negative_y0": "same weak motif budget is split into two-motif clusters by reset gaps",
        },
        "cfg": asdict(cfg),
        "shapes": {"train": list(Xtr.shape), "val": list(Xva.shape), "test": list(Xte.shape)},
        "positive_fraction": {"train": float(ytr.mean()), "val": float(yva.mean()), "test": float(yte.mean())},
        "sanity_expectation": {
            "instantaneous_detectors": "AUC should be near chance because large transients and motif counts are class-independent.",
            "broad_persistence_proxy": "A broad duration/energy proxy should not solve the reset-gap timing rule.",
            "timing_rule_oracle": "AUC should be high because positives have a longer valid close-spaced motif run.",
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out_dir / "sanity_check.json").write_text(json.dumps(sanity, indent=2), encoding="utf-8")
    plot_examples(out_dir, Xtr, ytr, atr, dtr)

    print(f"Wrote simple KPR synthetic data to {out_dir}")
    print(json.dumps({"shapes": metadata["shapes"], "sanity_test": sanity["test"]}, indent=2))


if __name__ == "__main__":
    main()
