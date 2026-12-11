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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T) -> (B, C, F, time_bins) standardised log-power."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            B, C, T = x.shape
            nfft = 1 << math.ceil(math.log2(2 * T))
            X = torch.fft.fft(x, n=nfft, dim=-1)                                # (B,C,nfft)
            H = self._filters(nfft, x.device)
            W = torch.fft.ifft(X[:, :, None, :] * H[None, None], dim=-1)[..., :T]
            p = torch.log1p(W.real ** 2 + W.imag ** 2)                          # (B,C,F,T)
            p = F.adaptive_avg_pool1d(p.reshape(B * C, -1, T), self.time_bins)
            p = p.reshape(B, C, -1, self.time_bins)
            mu = p.mean(dim=(-1, -2), keepdim=True)
            sd = p.std(dim=(-1, -2), keepdim=True) + 1e-5
            return (p - mu) / sd
