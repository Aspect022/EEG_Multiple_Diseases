"""
GPU Morlet continuous wavelet transform (differentiable, batched).

Replaces the old per-epoch/per-channel/per-frequency NumPy convolution loop
(which was the slowest part of the pipeline and had to be cached to disk at
~10 GB per task).  The CWT is computed in the frequency domain:

    W_f(t) = IFFT( X(nu) * H_f(nu) ),   H_f(nu) = 2*exp(-0.5*((nu-f)/sigma_f)^2), nu>0

i.e. an analytic Morlet wavelet with `n_cycles` cycles (sigma_f = f/n_cycles).
|W_f(t)| is the amplitude envelope in band f.  Output is log-power, pooled to
a fixed number of time bins and standardised per sample, so gradients flow
from the classifier back to the raw signal (needed for the XAI module).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def log_frequencies(fmin: float, fmax: float, n: int) -> np.ndarray:
    return np.geomspace(fmin, fmax, n)


class MorletCWT(nn.Module):
    def __init__(self, fs: float, fmin: float = 0.5, fmax: float = 45.0,
                 n_freqs: int = 40, n_cycles: float = 6.0, time_bins: int = 64):
        super().__init__()
        self.fs = fs
        self.n_cycles = n_cycles
        self.time_bins = time_bins
        self.register_buffer("freqs", torch.tensor(log_frequencies(fmin, fmax, n_freqs),
                                                   dtype=torch.float32), persistent=False)
        self._cache: dict = {}

    def _filters(self, nfft: int, device) -> torch.Tensor:
        key = (nfft, str(device))
        if key not in self._cache:
            nu = torch.fft.fftfreq(nfft, d=1.0 / self.fs).to(device)          # (nfft,)
            f = self.freqs.to(device)[:, None]                                   # (F,1)
            sigma = f / self.n_cycles
            h = 2.0 * torch.exp(-0.5 * ((nu[None, :] - f) / sigma) ** 2)
            h = h * (nu[None, :] > 0)
            self._cache[key] = h.to(torch.complex64)                             # (F,nfft)
        return self._cache[key]

    def _band(self, X: torch.Tensor, H: torch.Tensor, T: int) -> torch.Tensor:
        B, C, _ = X.shape
        W = torch.fft.ifft(X[:, :, None, :] * H[None, None], dim=-1)[..., :T]
        p = torch.log1p(W.real ** 2 + W.imag ** 2)                          # (B,C,f,T)
        p = F.adaptive_avg_pool1d(p.reshape(B * C * H.shape[0], 1, T), self.time_bins)
        return p.reshape(B, C, H.shape[0], self.time_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) -> (B, C, F, time_bins) standardised log-power.

        Frequencies are processed in chunks so the complex (B, C, f, nfft)
        intermediate stays under QSX_CWT_BUDGET_GB (default 1 GB) - long ECG
        windows (18k samples, nfft 65536) would otherwise need several GB.  When
        gradients w.r.t. the input are needed (XAI), each chunk is recomputed in
        backward instead of stored.
        """
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            B, C, T = x.shape
            nfft = 1 << math.ceil(math.log2(2 * T))
            X = torch.fft.fft(x, n=nfft, dim=-1)                                # (B,C,nfft)
            H = self._filters(nfft, x.device)
            budget = float(os.environ.get("QSX_CWT_BUDGET_GB", "1.0")) * 1e9
            per_freq = B * C * nfft * 8 * 3                                      # complex64 + temps
            chunk = int(max(1, min(H.shape[0], budget // max(per_freq, 1))))
            parts = []
            for i in range(0, H.shape[0], chunk):
                Hc = H[i:i + chunk]
                if X.requires_grad:
                    parts.append(checkpoint(self._band, X, Hc, T, use_reentrant=False))
                else:
                    parts.append(self._band(X, Hc, T))
            p = torch.cat(parts, dim=2)
            mu = p.mean(dim=(-1, -2), keepdim=True)
            sd = p.std(dim=(-1, -2), keepdim=True) + 1e-5
            return (p - mu) / sd
