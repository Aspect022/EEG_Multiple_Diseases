"""
Signal-level explainability: saliency, Integrated Gradients, channel / band /
time attribution.  Works for every model in the registry (all map raw
(B,C,T) -> logits, and the CWT is differentiable, so gradients reach the raw
signal through both streams - in v1 the CWT ran in NumPy and the quantum
stream was invisible to input attributions).
"""
from __future__ import annotations

import numpy as np
import torch

FREQ_BANDS = {"delta": (0.5, 4.0), "theta": (4.0, 8.0), "alpha": (8.0, 13.0),
              "beta": (13.0, 30.0), "gamma": (30.0, 45.0)}


def _logits(model, x, **kw):
    out = model(x, **kw) if kw else model(x)
    return out[0] if isinstance(out, tuple) else out


def _targets(logits, target):
    if target is None:
        return logits.argmax(-1)
    if isinstance(target, int):
        return torch.full((logits.shape[0],), target, device=logits.device, dtype=torch.long)
    return target.to(logits.device)


def input_saliency(model, x: torch.Tensor, target=None) -> np.ndarray:
    model.eval()
    x = x.clone().detach().requires_grad_(True)
    lg = _logits(model, x)
    t = _targets(lg, target)
    lg.gather(1, t[:, None]).sum().backward()
    return x.grad.detach().abs().cpu().numpy()


def integrated_gradients(model, x: torch.Tensor, target=None, baseline=None, steps: int = 32) -> np.ndarray:
    """Signed IG attributions (B,C,T); |IG| summed gives channel/time importance."""
    model.eval()
    baseline = torch.zeros_like(x) if baseline is None else baseline
    with torch.no_grad():
        t = _targets(_logits(model, x), target)
    total = torch.zeros_like(x)
    for a in torch.linspace(1.0 / steps, 1.0, steps, device=x.device):
        xi = (baseline + a * (x - baseline)).detach().requires_grad_(True)
        lg = _logits(model, xi)
        g, = torch.autograd.grad(lg.gather(1, t[:, None]).sum(), xi)
        total += g
    return ((x - baseline) * total / steps).detach().cpu().numpy()


def scalogram_attribution(model, x: torch.Tensor, target=None) -> np.ndarray | None:
    """Gradient x input on the quantum stream's scalogram -> (B,C,F,time_bins)."""
    qs = getattr(model, "quantum_stream", None)
    if qs is None:
        return None
    model.eval()
    scal = qs.cwt(x).detach().requires_grad_(True)
    out = model.forward_train(x, scalogram=scal)
    t = _targets(out["logits"], target)
    g, = torch.autograd.grad(out["logits"].gather(1, t[:, None]).sum(), scal)
    return (g * scal).detach().abs().cpu().numpy()


def channel_band_summary(attr_cft: np.ndarray, freqs: np.ndarray, channels) -> dict:
    """attr_cft: (B,C,F,T) -> channel, band and time importance (normalised to sum 1)."""
    s = np.abs(attr_cft).mean(0)
    ch = s.mean((1, 2))
    bands = {b: float(s[:, (freqs >= lo) & (freqs < hi), :].mean()) if ((freqs >= lo) & (freqs < hi)).any()
             else 0.0 for b, (lo, hi) in FREQ_BANDS.items()}
    tot = sum(bands.values()) or 1.0
    return {"channel_scores": dict(zip(channels, (ch / (ch.sum() or 1)).round(5).tolist())),
            "band_scores": {k: v / tot for k, v in bands.items()},
            "time_scores": s.mean((0, 1)).tolist()}


def channel_importance(ig: np.ndarray, channels) -> dict:
    c = np.abs(ig).sum(-1).mean(0)
    return dict(zip(channels, (c / (c.sum() or 1)).round(5).tolist()))
