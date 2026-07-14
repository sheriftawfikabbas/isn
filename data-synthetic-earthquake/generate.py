#!/usr/bin/env python3
"""
Synthetic analogue of the UCR Earthquakes task.

UCR Earthquakes facts (Northern California, hourly seismic windows):
  * T=512 timesteps, 1 channel
  * binary label: "major event imminent in the next 24 h" vs "non-event"
  * ~18% positive (heavy imbalance)
  * z-normalised per window: mean≈0, std≈1, heavy positive tail (max ≈ +7.9)

Predictive structure (from foreshock literature):
  * A single small tremor is noise.
  * Counting tremors over the window is noise (both classes have similar counts).
  * Predictive feature = "accelerating cluster of tremors ending close to now":
    K small precursor wavelets arrive with progressively shorter inter-arrival
    times, ending in the last quarter of the window.
  * Aftershocks / unrelated big spikes are class-independent distractors.

Construction (matched-pair so order-<K statistics cannot discriminate):
  Both classes get
    * the same AR(1)/pink background
    * the same number M of small tremor wavelets (Gabor pulses, heavy-tailed amp)
    * the same 1-2 huge "main shock"-like distractor spikes
  Positive
    * K of the M tremors are arranged as an accelerating cluster ending at
      ~0.85*T: inter-arrival times τ, τ/r, τ/r^2, ... with r>1
    * Remaining (M-K) tremors are placed at random positions outside the cluster
  Negative
    * The K cluster tremors are *shuffled* in time (the same K wavelets, but
      with permuted positions over the same window). Cluster broken.
  Per-sequence z-score is applied at the end (matches UCR preprocessing).

Output contract: matches the ISN/data-synthetic* npz format:
    {train,val,test}.npz with X[N,T,C], y[N], anomaly_mask[N,T],
                              distractor_mask[N,T], meta (object array)
    metadata.json, sanity_check.json, examples.png
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class QuakeConfig:
    T: int = 512
    C: int = 1
    pos_frac: float = 0.18

    # Background: AR(1) noise + small pink-noise-like component
    bg_std: float = 0.10
    ar_rho: float = 0.85
    pink_std: float = 0.05

    # Small foreshock-style tremor wavelets (Gabor pulses).
    n_tremors_range: Tuple[int, int] = (6, 10)
    tremor_width: float = 4.0                  # Gaussian envelope sigma (timesteps)
    tremor_freq: float = 0.6                   # cycles per sigma  (high-freq pulse)
    tremor_amp_lognorm_mu: float = 0.4         # log-normal log-amplitude mean (post-bg)
    tremor_amp_lognorm_sigma: float = 0.5      # log-normal spread

    # Foreshock cascade: K progressively-closer tremors ending near the present.
    K: int = 3
    tau_init: float = 80.0                     # initial inter-arrival time (timesteps)
    cluster_ratio: float = 1.8                 # ratio r > 1 (each gap = previous / r)
    cluster_end_frac: float = 0.85             # last cluster tremor at ~0.85*T

    # Background tremors (outside the cluster, in both classes).
    bg_tremor_margin: int = 12                 # min gap from any cluster tremor

    # Main-shock-like distractor spikes (class-independent).
    n_distractor_range: Tuple[int, int] = (1, 2)
    distractor_amp_range: Tuple[float, float] = (5.0, 8.0)
    distractor_width: float = 1.5


# ---------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------

def ar1_noise(T: int, std: float, rho: float) -> np.ndarray:
    eps = np.random.randn(T).astype(np.float32) * std
    z = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        z[t] = rho * z[t - 1] + eps[t]
    return z


def pink_noise(T: int, std: float) -> np.ndarray:
    """1/f-ish noise via filtered white noise; cheap approximation."""
    w = np.random.randn(T).astype(np.float32)
    # cumulative + decayed gives a 1/f-ish process
    z = np.zeros(T, dtype=np.float32)
    for t in range(1, T):
        z[t] = 0.95 * z[t - 1] + 0.1 * w[t]
    z -= z.mean()
    if z.std() > 1e-8:
        z = z / z.std() * std
    return z.astype(np.float32)


def gabor_pulse(T: int, center: int, width: float, freq: float, amp: float) -> np.ndarray:
    t = np.arange(T, dtype=np.float32)
    env = np.exp(-0.5 * ((t - float(center)) / float(width)) ** 2)
    # asymmetric carrier so the wavelet has a clear positive lobe (matches the
    # one-sided amplitude tail of the real Earthquakes signal).
    carrier = np.sin(2.0 * np.pi * float(freq) * (t - float(center)) / float(width * 4.0))
    return (float(amp) * env * (0.6 + 0.4 * np.maximum(carrier, 0.0))).astype(np.float32)


def sample_tremor_amps(n: int, cfg: QuakeConfig, rng=np.random) -> np.ndarray:
    """Log-normal amplitudes (matches the heavy-tailed real signal)."""
    return np.exp(
        cfg.tremor_amp_lognorm_mu + cfg.tremor_amp_lognorm_sigma * rng.standard_normal(n)
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# Cluster placement
# ---------------------------------------------------------------------------

def accelerating_cluster_centers(cfg: QuakeConfig) -> List[int]:
    """K accelerating-cluster centers ending at ~cluster_end_frac * T.

    Forward-time gaps are *decreasing* (foreshock acceleration): the cluster
    starts with a large gap and the inter-arrival times shrink as the main
    event approaches.
    """
    K = int(cfg.K)
    end = int(round(cfg.cluster_end_frac * cfg.T))
    # Forward-time gaps (largest first), e.g. K=3 -> [80, 44]; we want
    # t[0] = end - sum(forward_gaps), t[1] = t[0] + forward_gaps[0], ...
    forward_gaps: List[int] = []
    g = float(cfg.tau_init)
    for _ in range(K - 1):
        forward_gaps.append(int(round(g)))
        g = g / cfg.cluster_ratio
    span = sum(forward_gaps)
    start = end - span
    centers = [start]
    for gap in forward_gaps:
        centers.append(centers[-1] + gap)
    # centers is already in forward order, but sort defensively.
    centers = sorted(centers)
    # Clip to interior; if too long, rescale uniformly.
    if centers[0] < 16:
        shift = 16 - centers[0]
        centers = [c + shift for c in centers]
    if centers[-1] > cfg.T - 16:
        scale = (cfg.T - 32) / max(1, centers[-1] - centers[0])
        centers = [int(round(centers[0] + (c - centers[0]) * scale)) for c in centers]
    return centers


def place_background_tremors(
    n_bg: int, cfg: QuakeConfig, forbidden_centers: List[int]
) -> List[int]:
    """Random tremor centers avoiding any cluster centers by `bg_tremor_margin`."""
    out: List[int] = []
    forbidden = sorted(forbidden_centers + out)
    for _ in range(int(n_bg)):
        for _attempt in range(60):
            c = int(np.random.randint(10, cfg.T - 10))
            ok = True
            for f in forbidden:
                if abs(c - f) < cfg.bg_tremor_margin:
                    ok = False; break
            if ok:
                out.append(c); forbidden.append(c); break
    return out


# ---------------------------------------------------------------------------
# Single-sample factory
# ---------------------------------------------------------------------------

def make_one(label: int, cfg: QuakeConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    T, C = cfg.T, cfg.C
    K = int(cfg.K)
    # Total tremor budget (same distribution in both classes).
    M = int(np.random.randint(cfg.n_tremors_range[0], cfg.n_tremors_range[1] + 1))
    M = max(M, K)  # at least K tremors so the cluster fits

    # Cluster centers (always defined; we use them for positives directly and
    # for negatives we use the SAME K positions then shuffle them in time).
    cluster_centers = accelerating_cluster_centers(cfg)
    n_bg_tremors = max(0, M - K)
    bg_centers = place_background_tremors(n_bg_tremors, cfg, forbidden_centers=cluster_centers)

    # K cluster amplitudes (same distribution both classes).
    cluster_amps = sample_tremor_amps(K, cfg)
    bg_amps = sample_tremor_amps(len(bg_centers), cfg)

    if int(label) == 1:
        # POSITIVE: accelerating cluster at end_frac*T
        K_centers = list(cluster_centers)
        K_amps = list(cluster_amps)
        rule = "accelerating_cluster_at_end"
    else:
        # NEGATIVE: same K amplitudes but at random positions (cluster broken).
        # Use the same forbidden margin so cluster tremors don't accidentally land
        # in a tight accelerating pattern.
        K_centers = place_background_tremors(K, cfg, forbidden_centers=bg_centers)
        # If we couldn't place all K (unlikely), pad with random non-clustered.
        while len(K_centers) < K:
            K_centers.append(int(np.random.randint(20, cfg.T - 20)))
        K_amps = list(cluster_amps)  # same amplitudes — matched between classes
        rule = "shuffled_cluster"

    all_centers = K_centers + bg_centers
    all_amps = K_amps + list(bg_amps)
    is_cluster = [True] * K + [False] * len(bg_centers)

    # Background signal.
    x = ar1_noise(T, cfg.bg_std, cfg.ar_rho) + pink_noise(T, cfg.pink_std)
    anomaly = np.zeros(T, dtype=np.float32)

    # Add tremor wavelets.
    for ctr, amp, in_cluster in zip(all_centers, all_amps, is_cluster):
        pulse = gabor_pulse(T, ctr, cfg.tremor_width, cfg.tremor_freq, amp)
        x = x + pulse
        if in_cluster:
            anomaly[np.abs(pulse) > 0.1 * float(amp)] = 1.0

    # Distractor (class-independent) main-shock-like spikes.
    distractor_mask = np.zeros(T, dtype=np.float32)
    n_dist = int(np.random.randint(cfg.n_distractor_range[0], cfg.n_distractor_range[1] + 1))
    t_arr = np.arange(T, dtype=np.float32)
    for _ in range(n_dist):
        a = float(np.random.uniform(*cfg.distractor_amp_range) * np.random.choice([-1.0, 1.0]))
        # Bias huge positives (matches the >0 heavy tail of real Earthquakes).
        if np.random.rand() < 0.85:
            a = abs(a)
        c = int(np.random.randint(8, T - 8))
        spike = a * np.exp(-0.5 * ((t_arr - c) / cfg.distractor_width) ** 2)
        x = x + spike.astype(np.float32)
        distractor_mask[np.abs(spike) > 0.05 * abs(a)] = 1.0

    # Per-sequence z-score (matches UCR Earthquakes preprocessing).
    mu = float(x.mean())
    sd = float(x.std())
    if sd < 1e-6:
        sd = 1.0
    x = ((x - mu) / sd).astype(np.float32)

    X = x.reshape(T, 1)
    meta: Dict[str, Any] = {
        "label": int(label),
        "rule": rule,
        "K": K,
        "cluster_centers": [int(c) for c in K_centers],
        "bg_tremor_centers": [int(c) for c in bg_centers],
        "n_tremors": int(M),
        "cluster_inter_arrival": [
            int(K_centers[i + 1] - K_centers[i]) for i in range(len(K_centers) - 1)
        ],
    }
    return X, anomaly, distractor_mask, meta


# ---------------------------------------------------------------------------
# Dataset / split helpers
# ---------------------------------------------------------------------------

def make_dataset(n: int, cfg: QuakeConfig):
    y = (np.random.rand(n) < cfg.pos_frac).astype(np.int64)
    X = np.zeros((n, cfg.T, cfg.C), dtype=np.float32)
    amask = np.zeros((n, cfg.T), dtype=np.float32)
    dmask = np.zeros((n, cfg.T), dtype=np.float32)
    metas: List[Dict[str, Any]] = []
    for i in range(n):
        X[i], amask[i], dmask[i], m = make_one(int(y[i]), cfg)
        metas.append(m)
    perm = np.random.permutation(n)
    return X[perm], y[perm], amask[perm], dmask[perm], [metas[p] for p in perm]


# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------

def rank_auc(y: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y).astype(np.int64)
    scores = np.asarray(scores).astype(np.float64)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def cluster_oracle_score(meta: Dict[str, Any], cfg: QuakeConfig) -> float:
    """Order-K oracle: are inter-arrival times monotonically decreasing AND last
    tremor close to the present? Returns a score in [0, 1]."""
    gaps = meta.get("cluster_inter_arrival", [])
    centers = meta.get("cluster_centers", [])
    if len(gaps) < 1 or not centers:
        return 0.0
    # Monotonic-decrease score (fraction of consecutive pairs g[i+1] < g[i]).
    mono = float(sum(1 for i in range(len(gaps) - 1) if gaps[i + 1] < gaps[i])) / max(1, len(gaps) - 1) \
        if len(gaps) >= 2 else (1.0 if gaps[0] > 0 else 0.0)
    # Last tremor proximity to ~0.85 * T (within ±0.1*T window).
    last = float(max(centers))
    prox = 1.0 - min(1.0, abs(last / cfg.T - cfg.cluster_end_frac) / 0.10)
    return 0.5 * (mono + prox)


def sanity_check(X, y, meta, cfg: QuakeConfig) -> Dict[str, float]:
    x0 = X[:, :, 0]
    n_tremors = np.array([m["n_tremors"] for m in meta], dtype=np.float32)
    oracle = np.array([cluster_oracle_score(m, cfg) for m in meta], dtype=np.float32)
    return {
        "instant_max_abs_auc": float(rank_auc(y, np.max(np.abs(x0), axis=1))),
        "instant_max_positive_auc": float(rank_auc(y, np.max(x0, axis=1))),
        "mean_abs_auc": float(rank_auc(y, np.mean(np.abs(x0), axis=1))),
        "std_auc": float(rank_auc(y, x0.std(axis=1))),
        "n_tremors_auc": float(rank_auc(y, n_tremors)),
        "cluster_oracle_auc": float(rank_auc(y, oracle)),
        "pos_frac": float(y.mean()),
    }


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------

def save_split(out_dir: Path, name: str, X, y, am, dm, meta) -> None:
    np.savez_compressed(
        out_dir / f"{name}.npz",
        X=X.astype(np.float32),
        y=y.astype(np.int64),
        anomaly_mask=am.astype(np.float32),
        distractor_mask=dm.astype(np.float32),
        meta=np.asarray(meta, dtype=object),
    )


def plot_examples(out_dir: Path, X, y, am, dm, meta, n_each: int = 3) -> None:
    """Plot examples with separate colours for the three signal components:
      * foreshock cluster Gabor pulses    → red    vertical markers + bands
      * background (matched) Gabor pulses → blue   vertical markers
      * main-shock-like distractor spikes → grey   shading from the distractor mask
    The base z-scored trace is drawn in a muted colour underneath.
    """
    if plt is None:
        return
    idx0 = list(np.where(y == 0)[0][:n_each])
    idx1 = list(np.where(y == 1)[0][:n_each])
    idxs = idx0 + idx1
    if not idxs:
        return
    FORE = "#E53935"   # foreshock cluster — red
    BG   = "#1E88E5"   # background tremors — blue
    DIST = "#9E9E9E"   # main-shock distractors — grey

    fig, axes = plt.subplots(len(idxs), 1, figsize=(13, 2.4 * len(idxs)), sharex=True)
    if len(idxs) == 1:
        axes = [axes]
    t = np.arange(X.shape[1])
    for ax, i in zip(axes, idxs):
        sig = X[i, :, 0]
        ax.plot(t, sig, lw=0.7, color="#455A64", alpha=0.85, label="signal (z-scored)")
        lo, hi = float(sig.min()), float(sig.max())
        # Distractor spike shading first (background layer).
        if dm[i].max() > 0:
            ax.fill_between(t, lo, hi, where=dm[i] > 0.5, alpha=0.18,
                            color=DIST, label="main-shock distractor")
        m = meta[i]
        # Background tremor centres (matched count, scattered in both classes).
        bg_centers = m.get("bg_tremor_centers", [])
        for j, c in enumerate(bg_centers):
            ax.axvline(c, color=BG, lw=1.2, alpha=0.7,
                       label="background Gabor tremor" if j == 0 else None)
        # Cluster Gabor centres (this is the only between-class difference).
        cluster_centers = m.get("cluster_centers", [])
        for j, c in enumerate(cluster_centers):
            ax.axvline(c, color=FORE, lw=2.0, alpha=0.85,
                       label="cluster Gabor tremor (K-th order signal)" if j == 0 else None)
        # Light shading to mark the cluster span for the positive class.
        if int(y[i]) == 1 and cluster_centers:
            ax.axvspan(min(cluster_centers) - 4, max(cluster_centers) + 4,
                       alpha=0.07, color=FORE)
        rule = m.get("rule", "?")
        ax.set_title(
            f"y={int(y[i])}  rule={rule}  K={m['K']}  "
            f"cluster@{cluster_centers}  bg@{bg_centers}",
            fontsize=8,
        )
        ax.legend(loc="upper right", fontsize=7, ncol=2)
    axes[-1].set_xlabel("timestep")
    fig.tight_layout()
    fig.savefig(out_dir / "examples.png", dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", default="data/synthetic_earthquake")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--T", type=int, default=512)
    p.add_argument("--K", type=int, default=3)
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--n_val", type=int, default=1000)
    p.add_argument("--n_test", type=int, default=1000)
    p.add_argument("--pos_frac", type=float, default=0.18)
    p.add_argument("--tau_init", type=float, default=80.0)
    p.add_argument("--cluster_ratio", type=float, default=1.8)
    p.add_argument("--cluster_end_frac", type=float, default=0.85)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))
    cfg = QuakeConfig(
        T=int(args.T), K=int(args.K), pos_frac=float(args.pos_frac),
        tau_init=float(args.tau_init), cluster_ratio=float(args.cluster_ratio),
        cluster_end_frac=float(args.cluster_end_frac),
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    splits: Dict[str, Any] = {}
    for name, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
        X, y, am, dm, meta = make_dataset(n, cfg)
        save_split(out_dir, name, X, y, am, dm, meta)
        splits[name] = sanity_check(X, y, meta, cfg)
        if name == "train":
            plot_examples(out_dir, X, y, am, dm, meta)

    metadata = {
        "name": "Synthetic Earthquakes (foreshock-cluster KPR task)",
        "intent": (
            "Mimic the UCR Earthquakes binary task ('major event imminent' vs 'non-event'). "
            "Both classes have identical tremor counts, identical large class-independent "
            "distractor spikes, identical amplitude distributions. They differ only by the "
            "temporal pattern of K cluster tremors: positives form an accelerating cluster "
            "ending near the present (~0.85*T); negatives have the same K wavelets at "
            "random scattered positions."
        ),
        "class_rule": {
            "y1": "K-tremor accelerating cluster (gaps tau, tau/r, tau/r^2,...) ending near present",
            "y0": "same K tremors at random scattered positions; cluster broken",
        },
        "cfg": asdict(cfg),
        "shapes": {
            "train": [args.n_train, cfg.T, cfg.C],
            "val":   [args.n_val,   cfg.T, cfg.C],
            "test":  [args.n_test,  cfg.T, cfg.C],
        },
        "sanity_expectation": {
            "instant_max_abs_auc": "~0.5 (distractor spikes are class-independent)",
            "n_tremors_auc": "~0.5 (matched counts)",
            "mean_abs_auc": "~0.5 (matched energy after z-score)",
            "cluster_oracle_auc": "~1.0 (monotonic-gap + last-cluster proximity is sufficient)",
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (out_dir / "sanity_check.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    print(f"Wrote synthetic Earthquakes data to {out_dir}")
    print(json.dumps({"shapes": metadata["shapes"], "sanity_test": splits["test"]}, indent=2))


if __name__ == "__main__":
    main()
