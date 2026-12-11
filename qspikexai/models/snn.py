"""
Spiking temporal stream (SNN-1D-Attention v2).

Fixes vs. v1
* v1 ran a Python loop over the FULL input length (7,680 steps per LIF layer
  for a 60-s ECG window) -> hours per epoch.  v2 puts a strided convolutional
  stem in front so the spiking layers integrate over ~256 time steps, and the
  membrane recursion is TorchScript-compiled.
* Parametric LIF (per-channel learnable leak) with soft reset (subtract
  threshold) and an arctan surrogate gradient implemented with the
  straight-through trick, so it is scriptable and AMP-safe.
* SEW-style residual spiking blocks (Fang et al. 2021) + transformer temporal
  attention + attention pooling.
* Records the mean firing rate (useful for energy/SynOps reporting).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _lif_scan_py(x: torch.Tensor, decay: torch.Tensor, threshold: float, alpha: float) -> torch.Tensor:
    # x: (T, B, C) input current, decay: (C,) in (0,1)
    v = torch.zeros_like(x[0])
    out = []
    for t in range(x.shape[0]):
        v = decay * v + (1.0 - decay) * x[t]
        u = v - threshold
        sg = torch.atan(alpha * u) / math.pi + 0.5          # surrogate (smooth step)
        hard = (u >= 0).to(x.dtype)
        s = sg + (hard - sg).detach()                        # forward: Heaviside
        v = v - s * threshold                                # soft reset
        out.append(s)
    return torch.stack(out, 0)


try:  # TorchScript fuses the recurrence; fall back to eager if a torch release drops it
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _lif_scan = torch.jit.script(_lif_scan_py)
except Exception:  # noqa: BLE001
    _lif_scan = _lif_scan_py


class PLIF(nn.Module):
    """Parametric leaky integrate-and-fire over the last (time) axis."""

    def __init__(self, channels: int, init_decay: float = 0.8, threshold: float = 1.0,
                 alpha: float = 2.0):
        super().__init__()
        self.w = nn.Parameter(torch.full((channels,), math.log(init_decay / (1 - init_decay))))
        self.threshold = threshold
        self.alpha = alpha
        self.last_rate = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # (B, C, T)
        with torch.autocast(device_type=x.device.type, enabled=False):
            decay = torch.sigmoid(self.w.float())
            s = _lif_scan(x.float().permute(2, 0, 1).contiguous(), decay,
                          self.threshold, self.alpha)
        s = s.permute(1, 2, 0)
        self.last_rate = s.detach().mean()
        return s


class ConvBN(nn.Sequential):
    def __init__(self, cin, cout, k, stride=1):
        super().__init__(nn.Conv1d(cin, cout, k, stride, padding=k // 2, bias=False),
                         nn.BatchNorm1d(cout))


class SpikingBlock(nn.Module):
    """SEW residual: x + LIF(BN(conv(x)))."""

    def __init__(self, ch: int, k: int = 7, dropout: float = 0.1):
        super().__init__()
        self.conv = ConvBN(ch, ch, k)
        self.lif = PLIF(ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.lif(self.conv(x)))


def stem_strides(n_samples: int, target: int) -> int:
    n = 0
    while n_samples / (2 ** n) > target and n < 9:
        n += 1
    return max(n, 1)


class AttentionPool(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)

    def forward(self, h):                                     # (B, L, D)
        out, w = self.attn(self.q.expand(h.shape[0], -1, -1), h, h)
        return out.squeeze(1), w.squeeze(1)


class SNNStream(nn.Module):
    """(B, C, T) -> (B, out_dim)."""

    def __init__(self, n_channels: int, n_samples: int, width: int = 128,
                 out_dim: int = 256, n_blocks: int = 3, snn_steps: int = 256,
                 attn_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        n_down = stem_strides(n_samples, snn_steps)
        layers, cin = [], n_channels
        for i in range(n_down):
            cout = min(width, 32 * 2 ** i)
            layers += [ConvBN(cin, cout, 9 if i == 0 else 7, stride=2), nn.GELU()]
            cin = cout
        if cin != width:
            layers += [ConvBN(cin, width, 1), nn.GELU()]
        self.stem = nn.Sequential(*layers)
        self.encode = PLIF(width)                            # rate/temporal coding
        self.blocks = nn.Sequential(*[SpikingBlock(width, dropout=dropout) for _ in range(n_blocks)])
        self.proj = nn.Linear(width, out_dim)
        self.pos = nn.Parameter(torch.zeros(1, 512, out_dim))
        enc = nn.TransformerEncoderLayer(out_dim, 8, out_dim * 2, dropout, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.attn = nn.TransformerEncoder(enc, attn_layers, enable_nested_tensor=False)
        self.pool = AttentionPool(out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim
        self.last_attention = None

    def spike_rate(self) -> float:
        lifs = [m for m in self.modules() if isinstance(m, PLIF)]
        return float(torch.stack([m.last_rate.float().cpu() for m in lifs]).mean())

    def forward(self, x):
        h = self.stem(x)
        h = self.blocks(self.encode(h))                      # spikes (+ residual)
        h = self.proj(h.transpose(1, 2))                     # (B, L, D)
        L = h.shape[1]
        pos = self.pos if L <= self.pos.shape[1] else F.interpolate(
            self.pos.transpose(1, 2), size=L, mode="linear").transpose(1, 2)
        h = self.attn(h + pos[:, :L])
        z, w = self.pool(h)
        self.last_attention = w.detach()
        return self.norm(z)
