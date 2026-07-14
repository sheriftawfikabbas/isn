"""
isn.py

Immunological Synapse Network with signal-domain improvements:
  1. max-token adaptive pooling before KPR/synapse simulation
  2. temporal receptor readout in addition to lattice histogram
  3. exposed tokenizer kernel/stride controls
  4. multiscale temporal tokenizer
  5. input channel attention
  6. residual CNN/global signal branch
  7. learned KPR mixture gate between proofreading and direct binding
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention1D(nn.Module):
    """Squeeze-excitation gate over input channels."""

    def __init__(self, raw_dx: int, reduction: int = 4):
        super().__init__()
        hidden = max(1, int(raw_dx) // int(reduction))
        self.net = nn.Sequential(
            nn.Linear(int(raw_dx), hidden),
            nn.GELU(),
            nn.Linear(hidden, int(raw_dx)),
            nn.Sigmoid(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        if X.shape[-1] == 1:
            return X
        stats = X.mean(dim=1)
        gate = self.net(stats).unsqueeze(1)
        return X * gate


class ConvTokenizer1D(nn.Module):
    """Two-layer conv stack -> tokens [B, Nt, token_dim]."""

    def __init__(self, raw_dx: int, token_dim: int, kernel: int = 7, stride: int = 2):
        super().__init__()
        pad = int(kernel) // 2
        self.net = nn.Sequential(
            nn.Conv1d(raw_dx, token_dim, int(kernel), stride=int(stride), padding=pad),
            nn.GELU(),
            nn.Conv1d(token_dim, token_dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X.transpose(1, 2)).transpose(1, 2)


class CNNTokenizer1D(nn.Module):
    """Four-layer CNN tokenizer -> tokens [B, Nt, token_dim]."""

    def __init__(self, raw_dx: int, token_dim: int, kernel: int = 7, stride: int = 2):
        super().__init__()
        mid = max(8, token_dim // 2)
        pad = int(kernel) // 2
        self.net = nn.Sequential(
            nn.Conv1d(raw_dx, mid, int(kernel), stride=int(stride), padding=pad),
            nn.GELU(),
            nn.Conv1d(mid, mid, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(mid, token_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv1d(token_dim, token_dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.net(X.transpose(1, 2)).transpose(1, 2)


class MultiScaleTokenizer1D(nn.Module):
    """Parallel local/mid/slow conv branches followed by a projection."""

    def __init__(
        self,
        raw_dx: int,
        token_dim: int,
        kernel: int = 31,
        stride: int = 4,
        kernels: Optional[str] = None,
    ):
        super().__init__()
        if kernels:
            ks = [max(3, int(k.strip())) for k in str(kernels).split(",") if k.strip()]
        else:
            base = max(7, int(kernel))
            ks = sorted({7, base, max(base * 3, base + 2)})
        ks = [k if k % 2 == 1 else k + 1 for k in ks]
        branch_dim = max(8, int(math.ceil(token_dim / len(ks))))
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(raw_dx, branch_dim, k, stride=int(stride), padding=k // 2),
                    nn.GELU(),
                    nn.Conv1d(branch_dim, branch_dim, 3, padding=1),
                    nn.GELU(),
                )
                for k in ks
            ]
        )
        self.proj = nn.Sequential(
            nn.Conv1d(branch_dim * len(ks), token_dim, 1),
            nn.GELU(),
            nn.Conv1d(token_dim, token_dim, 3, padding=1),
            nn.GELU(),
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        x = X.transpose(1, 2)
        z = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.proj(z).transpose(1, 2)


class ResidualCNNBranch(nn.Module):
    """Small global CNN branch that preserves non-ISN signal evidence."""

    def __init__(self, raw_dx: int, out_dim: int):
        super().__init__()
        hidden = max(16, int(out_dim) // 2)
        self.net = nn.Sequential(
            nn.Conv1d(raw_dx, hidden, 15, padding=7),
            nn.GELU(),
            nn.Conv1d(hidden, out_dim, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(out_dim, out_dim, 3, padding=1),
            nn.GELU(),
        )
        self.norm = nn.LayerNorm(out_dim * 2)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        z = self.net(X.transpose(1, 2))
        pooled = torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=-1)
        return self.norm(pooled)


@dataclass
class BioSynConfig:
    H: int
    W: int
    R: int
    bind_microsteps: int
    syn_microsteps: int
    dt_bind: float
    dt_syn: float
    kpr_K: int
    kpr_enabled: bool = True
    kpr_mixture: bool = True
    temporal_readout: bool = True


class KPRStateOccupancy(nn.Module):
    """Recurrent K-step proofreading cascade over ordered tokens."""

    def __init__(self, K: int, R: int):
        super().__init__()
        self.K = int(K)
        self.R = int(R)
        self.log_kp = nn.Parameter(torch.full((self.K,), 2.0))
        self.log_koff_scale = nn.Parameter(torch.zeros(self.R))
        self.self_threshold = nn.Parameter(torch.full((self.R,), 1.5))
        self.log_dt = nn.Parameter(torch.tensor(-1.0))

    def forward(self, e: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, Nt, _ = e.shape
        dt = torch.sigmoid(self.log_dt) * 0.5
        kp = torch.exp(self.log_kp).clamp(max=10.0)
        koff_scale = torch.exp(self.log_koff_scale).clamp(max=10.0)

        s = [torch.zeros(B, self.R, device=e.device, dtype=e.dtype) for _ in range(self.K + 1)]
        u_buf: List[torch.Tensor] = []
        s_buf: List[List[torch.Tensor]] = [[] for _ in range(self.K + 1)]

        for t in range(Nt):
            e_t = e[:, t, :]
            p_eff = torch.sigmoid(e_t - self.self_threshold).clamp(1e-6, 1.0 - 1e-6)
            k_off = (1.0 - p_eff) * koff_scale
            unbound = (1.0 - sum(s)).clamp(min=0.0)
            s[0] = s[0] + unbound * p_eff * dt

            for k in range(self.K):
                p_fwd = (kp[k] * dt).clamp(0.0, 0.45)
                p_unb = (k_off * dt).clamp(0.0, 0.45)
                mass_fwd = s[k] * p_fwd
                mass_unb = s[k] * p_unb
                mass_stay = (s[k] - mass_fwd - mass_unb).clamp(min=0.0)
                s[k] = mass_stay
                s[k + 1] = s[k + 1] + mass_fwd
                s[0] = s[0] + mass_unb

            u_buf.append(s[self.K])
            for k in range(self.K + 1):
                s_buf[k].append(s[k])

        u = torch.stack(u_buf, dim=1)
        step_mass = torch.stack([torch.stack(s_buf[k], dim=1) for k in range(self.K + 1)], dim=0)
        return u, step_mass


class BioSynapseCore(nn.Module):
    """Binding, KPR, ITAM gating, lattice organisation, and ISN readout."""

    def __init__(self, token_dim: int, cfg: BioSynConfig):
        super().__init__()
        self.cfg = cfg
        d = int(token_dim)

        self.receptors = nn.Parameter(torch.randn(cfg.R, d))
        self.bind_scale = nn.Parameter(torch.tensor(1.0))
        self.bind_bias = nn.Parameter(torch.tensor(0.0))

        self.kpr = KPRStateOccupancy(K=cfg.kpr_K, R=cfg.R) if cfg.kpr_enabled else None
        self.kpr_mix_logit = nn.Parameter(torch.tensor(0.0))
        self.itam_threshold = nn.Parameter(torch.full((cfg.R,), -4.0))
        self.csm_bias = nn.Parameter(torch.tensor(0.0))
        self.to_xy = nn.Linear(d, 2)

        self.diff = nn.Conv2d(cfg.R, cfg.R, kernel_size=3, padding=1, bias=False)
        nn.init.dirac_(self.diff.weight)

        read_in = cfg.R
        if cfg.temporal_readout:
            read_in += cfg.R * 4
        self.read = nn.Sequential(
            nn.LayerNorm(read_in),
            nn.Linear(read_in, d),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d, d),
            nn.GELU(),
        )

    def _binding_affinity(self, tokens: torch.Tensor) -> torch.Tensor:
        d = tokens.shape[-1]
        e = (tokens @ self.receptors.t()) / math.sqrt(d)
        return self.bind_scale * e + self.bind_bias

    def _soft_place_to_lattice(self, tokens: torch.Tensor, u_mean: torch.Tensor) -> torch.Tensor:
        B, Nt, _ = tokens.shape
        cfg = self.cfg
        xy = torch.tanh(self.to_xy(tokens))
        pull = torch.sigmoid(self.csm_bias) * u_mean.view(B, 1, 1)
        xy = xy * (1.0 - pull)

        x = (xy[..., 0] + 1.0) * 0.5 * (cfg.W - 1)
        y = (xy[..., 1] + 1.0) * 0.5 * (cfg.H - 1)
        yy = torch.arange(cfg.H, device=tokens.device).float()[None, None, :, None]
        xx = torch.arange(cfg.W, device=tokens.device).float()[None, None, None, :]
        dist2 = (yy - y[:, :, None, None]) ** 2 + (xx - x[:, :, None, None]) ** 2
        return torch.softmax(-dist2.reshape(B, Nt, -1), dim=-1).reshape(B, Nt, cfg.H, cfg.W)

    @staticmethod
    def _temporal_stats(u: torch.Tensor) -> torch.Tensor:
        std = u.std(dim=1, unbiased=False)
        return torch.cat([u.mean(dim=1), u.amax(dim=1), std, u[:, -1, :]], dim=-1)

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        cfg = self.cfg
        e = self._binding_affinity(tokens)

        b = torch.sigmoid(e).clamp(1e-6, 1.0 - 1e-6)
        for _ in range(max(1, int(cfg.bind_microsteps))):
            target = torch.sigmoid(e)
            b = (b + float(cfg.dt_bind) * (target - b)).clamp(0.0, 1.0)
        p_bind = b

        step_mass: Optional[torch.Tensor] = None
        if cfg.kpr_enabled and self.kpr is not None:
            u_kpr, step_mass = self.kpr(e)
            if cfg.kpr_mixture:
                alpha = torch.sigmoid(self.kpr_mix_logit)
                u = alpha * u_kpr + (1.0 - alpha) * p_bind
            else:
                alpha = torch.ones((), device=tokens.device, dtype=tokens.dtype)
                u = u_kpr
        else:
            alpha = torch.zeros((), device=tokens.device, dtype=tokens.dtype)
            u = p_bind

        itam_gate = torch.sigmoid(self.itam_threshold).view(1, 1, cfg.R)
        u_gated = F.softplus(u - itam_gate, beta=5.0)
        u_mean = u_gated.mean(dim=(1, 2))

        P = self._soft_place_to_lattice(tokens, u_mean)
        M = torch.einsum("bthw,btr->brhw", P, u_gated)
        for _ in range(max(1, int(cfg.syn_microsteps))):
            M = M + float(cfg.dt_syn) * (self.diff(M) - M)
            M = F.relu(M)
            M = M / (M.sum(dim=1, keepdim=True) + 1e-6)

        hist = M.mean(dim=(2, 3))
        read_parts = [hist]
        if cfg.temporal_readout:
            read_parts.append(self._temporal_stats(u_gated))
        z = self.read(torch.cat(read_parts, dim=-1))

        out: Dict[str, torch.Tensor] = {
            "features": z,
            "p_bind_mean": p_bind.mean(),
            "u_mean": u_gated.mean(),
            "kpr_mix_alpha": alpha.detach(),
        }
        if step_mass is not None:
            out["kpr_step_profile"] = step_mass.detach().mean(dim=(2, 3))
        return out


class ISNAnomalyNetBioSyn(nn.Module):
    """ISN with multiscale/token-capped signal support."""

    def __init__(
        self,
        raw_dx: int,
        token_dim: int,
        tokenizer_kernel: int = 31,
        tokenizer_stride: int = 4,
        tokenizer_kind: str = "multiscale",
        tokenizer_kernels: str = "",
        H: Optional[int] = None,
        W: Optional[int] = None,
        R: Optional[int] = None,
        syn_H: Optional[int] = None,
        syn_W: Optional[int] = None,
        syn_R: Optional[int] = None,
        bind_microsteps: int = 4,
        syn_microsteps: int = 6,
        dt_bind: float = 0.25,
        dt_syn: float = 0.15,
        kpr_K: int = 3,
        kpr_enabled: bool = True,
        kpr_mixture: bool = True,
        max_tokens: int = 256,
        channel_attention: bool = True,
        temporal_readout: bool = True,
        residual_branch: bool = True,
        aux_n_classes: int = 0,
    ):
        super().__init__()
        H = syn_H if syn_H is not None else H
        W = syn_W if syn_W is not None else W
        R = syn_R if syn_R is not None else R
        if H is None or W is None or R is None:
            raise ValueError("Must specify syn_H/syn_W/syn_R (or H/W/R).")

        self.max_tokens = int(max_tokens)
        self.channel_attention = ChannelAttention1D(raw_dx) if channel_attention else nn.Identity()
        kind = str(tokenizer_kind).lower()
        if kind in ("multiscale", "ms"):
            self.tokenizer = MultiScaleTokenizer1D(
                raw_dx, token_dim, tokenizer_kernel, tokenizer_stride, tokenizer_kernels
            )
        elif kind == "cnn":
            self.tokenizer = CNNTokenizer1D(raw_dx, token_dim, tokenizer_kernel, tokenizer_stride)
        else:
            self.tokenizer = ConvTokenizer1D(raw_dx, token_dim, tokenizer_kernel, tokenizer_stride)

        cfg = BioSynConfig(
            H=int(H),
            W=int(W),
            R=int(R),
            bind_microsteps=int(bind_microsteps),
            syn_microsteps=int(syn_microsteps),
            dt_bind=float(dt_bind),
            dt_syn=float(dt_syn),
            kpr_K=int(kpr_K),
            kpr_enabled=bool(kpr_enabled),
            kpr_mixture=bool(kpr_mixture),
            temporal_readout=bool(temporal_readout),
        )
        self.core = BioSynapseCore(token_dim=int(token_dim), cfg=cfg)
        self.residual = ResidualCNNBranch(raw_dx, token_dim) if residual_branch else None
        head_in = int(token_dim) + (int(token_dim) * 2 if residual_branch else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(head_in),
            nn.Linear(head_in, int(token_dim)),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(int(token_dim), 2),
        )
        # Optional auxiliary per-token detector head: forces the tokenizer to
        # produce honest symbol-identity features so KPR depth controls the
        # composition (and not the detectors).
        self.aux_n_classes = int(aux_n_classes)
        self.aux_head = (
            nn.Linear(int(token_dim), int(aux_n_classes))
            if aux_n_classes > 0 else None
        )

    @staticmethod
    def _pool_tokens(tokens: torch.Tensor, max_tokens: int) -> torch.Tensor:
        if max_tokens <= 0 or tokens.shape[1] <= max_tokens:
            return tokens
        return F.adaptive_avg_pool1d(tokens.transpose(1, 2), max_tokens).transpose(1, 2)

    def forward(self, X: torch.Tensor) -> Dict[str, torch.Tensor]:
        Xg = self.channel_attention(X)
        tokens = self.tokenizer(Xg)
        tokens = self._pool_tokens(tokens, self.max_tokens)
        out = self.core(tokens)
        features = [out["features"]]
        if self.residual is not None:
            features.append(self.residual(Xg))
        out["logits"] = self.head(torch.cat(features, dim=-1))
        out["n_tokens"] = torch.tensor(tokens.shape[1], device=X.device)
        if self.aux_head is not None:
            out["aux_logits"] = self.aux_head(tokens)  # [B, Nt, aux_n_classes]
        return out
