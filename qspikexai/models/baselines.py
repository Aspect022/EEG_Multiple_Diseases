"""
Baseline models.  All take (B, C, T) and return logits (B, n_classes), are
length-agnostic (adaptive pooling / interpolated positional embeddings) and
are built from a TaskSpec, so every baseline runs on every task.

v1 bugs fixed here: baselines took only `x` but the trainer called
model(x_raw, x_scal) (TypeError for every baseline run); EEGNet used `F`
without importing it; class counts were hard-coded to 4/2; ViT required
T % patch == 0.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TaskSpec
from .spectral import MorletCWT


def _k(samples_at_128: int, fs: float) -> int:
    k = max(3, int(round(samples_at_128 * fs / 128.0)))
    return k | 1  # odd


class EEGNet(nn.Module):
    """Lawhern et al. 2018 (EEGNet-8,2)."""

    def __init__(self, spec: TaskSpec, F1=8, D=2, F2=16, dropout=0.25, out_time=16):
        super().__init__()
        C, k = spec.n_channels, _k(64, spec.fs)
        self.features = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding=(0, k // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, 17), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            nn.AdaptiveAvgPool2d((1, out_time)),
        )
        self.classifier = nn.Linear(F2 * out_time, spec.n_classes)

    def forward(self, x):
        return self.classifier(self.features(x.unsqueeze(1)).flatten(1))


class ShallowConvNet(nn.Module):
    """Schirrmeister et al. 2017 - filter-bank-CSP-like log band power net."""

    def __init__(self, spec: TaskSpec, n_filters=40, dropout=0.5, out_time=32):
        super().__init__()
        C = spec.n_channels
        k, pool, stride = _k(13, spec.fs), _k(38, spec.fs), max(1, int(8 * spec.fs / 128))
        self.temporal = nn.Conv2d(1, n_filters, (1, k), padding=(0, k // 2))
        self.spatial = nn.Conv2d(n_filters, n_filters, (C, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)
        self.pool = nn.AvgPool2d((1, pool), (1, stride))
        self.drop = nn.Dropout(dropout)
        self.out_time = out_time
        self.classifier = nn.Linear(n_filters * out_time, spec.n_classes)

    def forward(self, x):
        h = self.bn(self.spatial(self.temporal(x.unsqueeze(1))))
        h = torch.log(torch.clamp(self.pool(h * h), min=1e-6))
        h = F.adaptive_avg_pool2d(self.drop(h), (1, self.out_time))
        return self.classifier(h.flatten(1))


class _TCNBlock(nn.Module):
    def __init__(self, cin, cout, k, dilation, dropout):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.Conv1d(cin, cout, k, dilation=dilation)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, k, dilation=dilation)
        self.b2 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(F.elu(self.b1(self.c1(F.pad(x, (self.pad, 0))))))
        h = self.drop(F.elu(self.b2(self.c2(F.pad(h, (self.pad, 0))))))
        return F.elu(h + self.res(x))


class EEGTCNet(nn.Module):
    """Ingolfsson et al. 2020: EEGNet front-end + dilated causal TCN."""

    def __init__(self, spec: TaskSpec, F1=8, D=2, F2=16, filters=12, depth=2, k=4, dropout=0.3):
        super().__init__()
        C, kt = spec.n_channels, _k(32, spec.fs)
        self.front = nn.Sequential(
            nn.Conv2d(1, F1, (1, kt), padding=(0, kt // 2), bias=False), nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (C, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F2, (1, 17), padding=(0, 8), bias=False), nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(dropout))
        self.tcn = nn.Sequential(*[_TCNBlock(F2 if i == 0 else filters, filters, k, 2 ** i, dropout)
                                   for i in range(depth)])
        self.classifier = nn.Linear(filters, spec.n_classes)

    def forward(self, x):
        h = self.front(x.unsqueeze(1)).squeeze(2)
        return self.classifier(self.tcn(h)[:, :, -1])


class _Basic1D(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride, 3, bias=False)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, 1, 3, bias=False)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = (nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class ResNet1D(nn.Module):
    """1-D ResNet-18 style (kernel 7)."""

    def __init__(self, spec: TaskSpec, base=64, dropout=0.3):
        super().__init__()
        extra = max(0, int(math.log2(max(1, spec.n_samples / 2048))))   # extra stride for long inputs
        self.stem = nn.Sequential(nn.Conv1d(spec.n_channels, base, 15, 2 ** (1 + extra // 2), 7, bias=False),
                                  nn.BatchNorm1d(base), nn.ReLU(),
                                  nn.MaxPool1d(3, 2 ** (1 + extra - extra // 2), 1))
        chans, layers, cin = [base, base * 2, base * 4, base * 8], [], base
        for i, c in enumerate(chans):
            layers += [_Basic1D(cin, c, 1 if i == 0 else 2), _Basic1D(c, c, 1)]
            cin = c
        self.layers = nn.Sequential(*layers)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(cin, spec.n_classes))

    def forward(self, x):
        return self.classifier(self.layers(self.stem(x)).mean(-1))


class _PosEmb(nn.Module):
    def __init__(self, n, d):
        super().__init__()
        self.p = nn.Parameter(torch.randn(1, n, d) * 0.02)

    def forward(self, h):
        L = h.shape[1]
        p = self.p if L == self.p.shape[1] else F.interpolate(
            self.p.transpose(1, 2), size=L, mode="linear").transpose(1, 2)
        return h + p


class ViT1D(nn.Module):
    """Patch transformer over time (all channels per patch)."""

    def __init__(self, spec: TaskSpec, dim=192, depth=6, heads=6, max_tokens=128, dropout=0.1):
        super().__init__()
        patch = max(8, math.ceil(spec.n_samples / max_tokens))
        self.embed = nn.Conv1d(spec.n_channels, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = _PosEmb(spec.n_samples // patch + 1, dim)
        layer = nn.TransformerEncoderLayer(dim, heads, dim * 4, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Linear(dim, spec.n_classes)

    def forward(self, x):
        h = self.embed(x).transpose(1, 2)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], 1)
        h = self.encoder(self.pos(h))
        return self.classifier(self.norm(h[:, 0]))


class EEGConformer(nn.Module):
    """Song et al. 2022 (IEEE TNSRE): conv tokeniser + transformer."""

    def __init__(self, spec: TaskSpec, emb=40, depth=6, heads=10, dropout=0.5):
        super().__init__()
        C, k = spec.n_channels, _k(13, spec.fs)
        pool, stride = _k(38, spec.fs), max(1, int(8 * spec.fs / 128))
        extra = max(1, int(spec.n_samples / stride / 512) + 1)          # cap ~512 tokens
        self.tok = nn.Sequential(
            nn.Conv2d(1, emb, (1, k), padding=(0, k // 2)), nn.Conv2d(emb, emb, (C, 1)),
            nn.BatchNorm2d(emb), nn.ELU(), nn.AvgPool2d((1, pool), (1, stride * extra)),
            nn.Dropout(dropout), nn.Conv2d(emb, emb, 1))
        layer = nn.TransformerEncoderLayer(emb, heads, emb * 4, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.classifier = nn.Sequential(nn.LayerNorm(emb), nn.Linear(emb, 256), nn.ELU(),
                                        nn.Dropout(dropout), nn.Linear(256, spec.n_classes))

    def forward(self, x):
        h = self.tok(x.unsqueeze(1)).squeeze(2).transpose(1, 2)
        return self.classifier(self.encoder(h).mean(1))


class SpectralCNN(nn.Module):
    """Classical 2-D CNN on the SAME Morlet scalogram the quantum stream sees."""

    def __init__(self, spec: TaskSpec, width=64, dropout=0.3):
        super().__init__()
        self.cwt = MorletCWT(spec.fs, spec.fmin, spec.fmax, spec.n_freqs, time_bins=64)

        def blk(i, o, s):
            return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.GELU(),
                                 nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.GELU())
        self.net = nn.Sequential(blk(spec.n_channels, width, 1), blk(width, width * 2, 2),
                                 blk(width * 2, width * 4, 2), nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(width * 4, spec.n_classes))

    def forward(self, x):
        return self.classifier(self.net(self.cwt(x)))
