"""
Quantum gate attribution (novel XAI component).

For a trained model the VQC rotation parameters theta (heads x layers x qubits
x 3 [phi, theta, omega] of Rot = RZ(omega) RY(theta) RZ(phi)) are ordinary
nn.Parameters, so d logit_target / d theta is available from autograd.  We
report |gradient x parameter| (first-order Taylor importance; the plain |grad|
is also returned) aggregated by layer, qubit, head and gate type, per class.

Also provided: a gate-knockout test (set one qubit's trainable rotations to
identity and measure the drop in the target logit) - a causal check that the
gradient attribution is meaningful, which reviewers will ask for.
"""
from __future__ import annotations

import numpy as np
import torch

GATE_NAMES = ("RZ_phi", "RY_theta", "RZ_omega")


def _vqc(model):
    qs = getattr(model, "quantum_stream", None)
    vqc = getattr(qs, "vqc", None)
    if vqc is None or not hasattr(vqc, "theta"):
        raise ValueError("model has no quantum circuit (theta)")
    return vqc


def quantum_gate_attribution(model, x: torch.Tensor, target=None) -> dict:
    model.eval()
    vqc = _vqc(model)
    theta = vqc.theta
    model.zero_grad(set_to_none=True)
    lg = model(x)
    lg = lg[0] if isinstance(lg, tuple) else lg
    t = lg.argmax(-1) if target is None else (
        torch.full((lg.shape[0],), int(target), device=lg.device) if isinstance(target, int) else target)
    g, = torch.autograd.grad(lg.gather(1, t[:, None].long()).sum(), theta)
    grad = g.detach().abs().cpu().numpy()
    gxp = (g * theta).detach().abs().cpu().numpy()
    return summarise(gxp, grad)


def summarise(gxp: np.ndarray, grad: np.ndarray | None = None) -> dict:
    # gxp: (H, L, Q, 3)
    out = {"theta_attribution": gxp,
           "head_scores": gxp.mean((1, 2, 3)), "layer_scores": gxp.mean((0, 2, 3)),
           "qubit_scores": gxp.mean((0, 1, 3)),
           "gate_type_scores": {n: float(gxp[..., i].mean()) for i, n in enumerate(GATE_NAMES)}}
    if grad is not None:
        out["theta_grad_abs"] = grad
    return out


def per_class_quantum_profile(model, loader, device, n_classes: int, max_samples: int = 512) -> dict:
    """Average gate attribution per TRUE class over up to max_samples windows."""
    total = {c: None for c in range(n_classes)}
    count = {c: 0 for c in range(n_classes)}
    seen = 0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        for c in range(n_classes):
            m = y == c
            if m.any():
                # attribution of the summed logit = sum of per-sample attributions
                a = quantum_gate_attribution(model, x[m], target=c)["theta_attribution"]
                total[c] = a if total[c] is None else total[c] + a
                count[c] += int(m.sum())
        seen += len(y)
        if seen >= max_samples:
            break
    return {c: summarise(total[c] / count[c]) for c in total if count[c]}


@torch.no_grad()
def qubit_knockout(model, x: torch.Tensor, target=None) -> np.ndarray:
    """Drop in target logit when each qubit's trainable rotations are zeroed."""
    model.eval()
    vqc = _vqc(model)
    base = model(x)
    base = base[0] if isinstance(base, tuple) else base
    t = base.argmax(-1) if target is None else torch.full((x.shape[0],), int(target), device=x.device)
    ref = base.gather(1, t[:, None]).mean().item()
    drops = []
    orig = vqc.theta.data.clone()
    for q in range(vqc.n_qubits):
        vqc.theta.data[:, :, q, :] = 0.0
        lg = model(x)
        lg = lg[0] if isinstance(lg, tuple) else lg
        drops.append(ref - lg.gather(1, t[:, None]).mean().item())
        vqc.theta.data.copy_(orig)
    return np.array(drops)
