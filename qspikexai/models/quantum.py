"""
Batched state-vector simulation of variational quantum circuits (pure PyTorch).

Circuit (per head, per token)          n_qubits wires, n_layers re-uploading layers
    |0..0>  ->  [ RY(a_l,q) . Rot(phi,theta,omega)_{l,q}  for all q ]  ->  ring CNOT
            ->  ... repeated n_layers times (data re-uploading, Perez-Salinas 2020)
    readout:  <Z_q>  and  <Z_q Z_{q+1}>   (2*n_qubits real features)

Why this design (vs. the v1 VQC)
* v1 amplitude-encoded a 16-dim vector and applied a single fixed unitary that
  was the SAME for every input; with |psi|^2 readout that is just a fixed
  quadratic form - the circuit added almost no expressivity.  Here the input
  enters as rotation angles in every layer, which makes the model a learnable
  Fourier series in the inputs (Schuld et al. 2021) - the standard, defensible
  quantum ML construction.
* Fully batched: B*tokens*heads circuits are simulated at once with einsum.
  Entanglement layers are a single precomputed basis permutation (CNOTs are
  permutation matrices), so there are no 2^n x 2^n matmuls.
* Runs in float32/complex64 with autocast disabled (complex half is unsupported
  and was a latent crash in v1 under AMP).
* `theta` is an nn.Parameter of shape (heads, layers, qubits, 3) -> gradient
  w.r.t. it is the quantum-gate attribution used by xai/quantum_xai.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _ring_cnot_perm(n: int) -> torch.Tensor:
    """Basis permutation implementing CNOT(0,1) CNOT(1,2) ... CNOT(n-1,0)."""
    idx = torch.arange(2 ** n)
    bits = ((idx[:, None] >> torch.arange(n - 1, -1, -1)) & 1).clone()   # MSB = qubit 0
    pairs = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
    for c, t in pairs:
        bits[:, t] ^= bits[:, c]
    out = (bits * (2 ** torch.arange(n - 1, -1, -1))).sum(1)
    # new_state[out[i]] = state[i]  ->  new_state = state[:, inv]
    inv = torch.empty_like(out)
    inv[out] = idx
    return inv


def _rot_matrix(phi, theta, omega):
    """Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi); inputs (...,) -> (...,2,2)."""
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    a = (phi + omega) / 2
    b = (phi - omega) / 2
    e_pa, e_ma = torch.polar(torch.ones_like(a), a), torch.polar(torch.ones_like(a), -a)
    e_pb, e_mb = torch.polar(torch.ones_like(b), b), torch.polar(torch.ones_like(b), -b)
    m00 = e_ma * c
    m01 = -e_pb * s
    m10 = e_mb * s
    m11 = e_pa * c
    return torch.stack([torch.stack([m00, m01], -1), torch.stack([m10, m11], -1)], -2)


def _ry_matrix(a):
    c, s = torch.cos(a / 2), torch.sin(a / 2)
    m = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1)], -2)
    return m.to(torch.complex64)


class VQC(nn.Module):
    """Multi-head data re-uploading VQC.

    forward(angles): angles (N, heads, layers, qubits) real -> (N, heads, 2*qubits)
    """

    def __init__(self, n_qubits: int = 8, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.n_qubits, self.n_layers, self.n_heads = n_qubits, n_layers, n_heads
        self.theta = nn.Parameter(torch.randn(n_heads, n_layers, n_qubits, 3) * 0.1)
        self.register_buffer("perm", _ring_cnot_perm(n_qubits), persistent=False)
        idx = torch.arange(2 ** n_qubits)
        z = 1.0 - 2.0 * ((idx[:, None] >> torch.arange(n_qubits - 1, -1, -1)) & 1).float()
        zz = z * torch.roll(z, -1, dims=1)
        self.register_buffer("readout", torch.cat([z, zz], 1), persistent=False)  # (2^n, 2n)

    @property
    def out_features(self) -> int:
        return 2 * self.n_qubits

    def _apply_gate(self, state, gate, q):
        # state (M, 2^n) ; gate (M, 2, 2) acting on qubit q (MSB ordering)
        M = state.shape[0]
        st = state.view(M, 2 ** q, 2, 2 ** (self.n_qubits - q - 1))
        return torch.einsum("mab,mibj->miaj", gate, st).reshape(M, -1)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=angles.device.type, enabled=False):
            N, H, L, Q = angles.shape
            assert (H, L, Q) == (self.n_heads, self.n_layers, self.n_qubits)
            ang = angles.float().reshape(N * H, L, Q)
            th = self.theta.float()                                           # (H,L,Q,3)
            rot = _rot_matrix(th[..., 0], th[..., 1], th[..., 2])            # (H,L,Q,2,2)
            rot = rot.unsqueeze(0).expand(N, -1, -1, -1, -1, -1).reshape(N * H, L, Q, 2, 2)
            enc = _ry_matrix(ang)                                             # (NH,L,Q,2,2)
            gates = rot @ enc                                                 # Rot . RY(a)
            state = torch.zeros(N * H, 2 ** Q, dtype=torch.complex64, device=angles.device)
            state[:, 0] = 1.0
            for l in range(L):
                for q in range(Q):
                    state = self._apply_gate(state, gates[:, l, q], q)
                state = state[:, self.perm]
            probs = state.real ** 2 + state.imag ** 2                          # (NH, 2^n)
            feats = probs @ self.readout                                      # (NH, 2n)
            return feats.view(N, H, -1)


class ClassicalTwin(nn.Module):
    """Same interface/IO as VQC, quantum circuit replaced by an MLP.

    Used for the key ablation: does the quantum layer beat a classical layer
    with the same inputs, outputs and a comparable parameter budget?
    """

    def __init__(self, n_qubits: int = 8, n_layers: int = 4, n_heads: int = 4, hidden: int = 32):
        super().__init__()
        self.n_qubits, self.n_layers, self.n_heads = n_qubits, n_layers, n_heads
        d_in = n_layers * n_qubits
        self.mlp = nn.ModuleList(nn.Sequential(nn.Linear(d_in, hidden), nn.Tanh(),
                                               nn.Linear(hidden, 2 * n_qubits), nn.Tanh())
                                 for _ in range(n_heads))

    @property
    def out_features(self) -> int:
        return 2 * self.n_qubits

    def forward(self, angles):
        N, H, L, Q = angles.shape
        flat = angles.reshape(N, H, L * Q)
        return torch.stack([self.mlp[h](flat[:, h]) for h in range(H)], 1)
