"""
QSpikeXAI-Net v2 - Quantum-enhanced spiking dual-stream network.

    raw (B,C,T) --> SNNStream (spiking temporal) ------------------> f_snn (256)
         |                                                             |
         +--> MorletCWT --> conv tokeniser --> multi-head VQC --> f_qnn (128)
                                                                       |
    aux heads on each stream --> predictive entropies ----------------+
                                                                       v
          confidence-gated router: alpha = softmax(MLP[f_snn, f_qnn, H_snn, H_qnn])
          fused = alpha_snn * P_s(f_snn) + alpha_qnn * P_q(f_qnn)  ->  task head

Training objective (forward_train):
    CE(fused) + aux_w * (CE(snn_aux) + CE(qnn_aux)) + lb_w * load-balance(alpha)
Auxiliary heads keep both streams informative (prevents router collapse onto one
stream) and provide the confidence signal that makes the router "confidence-gated".
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import TaskSpec
from .quantum import VQC, ClassicalTwin
from .snn import AttentionPool, SNNStream
from .spectral import MorletCWT


def mlp_head(d_in: int, n_classes: int, hidden: int = 128, dropout: float = 0.3) -> nn.Module:
    return nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(hidden, n_classes))


class QuantumSpectralStream(nn.Module):
    """(B,C,T) -> CWT -> tokens -> VQC per token -> (B, out_dim)."""

    def __init__(self, spec: TaskSpec, n_qubits: int = 8, n_layers: int = 4, n_heads: int = 4,
                 n_tokens: int = 16, width: int = 128, out_dim: int = 128,
                 quantum: bool = True, time_bins: int = 64):
        super().__init__()
        C = spec.n_channels
        self.cwt = MorletCWT(spec.fs, spec.fmin, spec.fmax, spec.n_freqs, time_bins=time_bins)
        self.encoder = nn.Sequential(
            nn.Conv2d(C, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 96, 3, stride=(2, 1), padding=1, bias=False), nn.BatchNorm2d(96), nn.GELU(),
            nn.Conv2d(96, width, 3, stride=(2, 2), padding=1, bias=False), nn.BatchNorm2d(width), nn.GELU(),
        )
        self.n_tokens = n_tokens
        self.n_qubits, self.n_layers, self.n_heads = n_qubits, n_layers, n_heads
        self.to_angles = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, n_heads * n_layers * n_qubits))
        self.vqc = (VQC if quantum else ClassicalTwin)(n_qubits, n_layers, n_heads)
        self.post = nn.Sequential(nn.Linear(n_heads * self.vqc.out_features, out_dim), nn.GELU())
        self.pool = AttentionPool(out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.out_dim = out_dim

    def tokens(self, scal: torch.Tensor) -> torch.Tensor:
        h = self.encoder(scal).mean(dim=2)                          # (B, width, T')
        h = F.adaptive_avg_pool1d(h, self.n_tokens)                 # (B, width, K)
        return h.transpose(1, 2)                                    # (B, K, width)

    def forward_from_scalogram(self, scal: torch.Tensor) -> torch.Tensor:
        tok = self.tokens(scal)
        B, K, _ = tok.shape
        ang = math.pi * torch.tanh(self.to_angles(tok))             # (B,K,H*L*Q)
        ang = ang.reshape(B * K, self.n_heads, self.n_layers, self.n_qubits)
        q = self.vqc(ang).reshape(B, K, -1)                         # (B,K,H*2Q)
        z, _ = self.pool(self.post(q))
        return self.norm(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_from_scalogram(self.cwt(x))


class ConfidenceGatedRouter(nn.Module):
    def __init__(self, d_snn: int, d_qnn: int, d_fused: int = 256):
        super().__init__()
        self.norm_s, self.norm_q = nn.LayerNorm(d_snn), nn.LayerNorm(d_qnn)
        self.gate = nn.Sequential(nn.Linear(d_snn + d_qnn + 2, 128), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(128, 2))
        self.proj_s, self.proj_q = nn.Linear(d_snn, d_fused), nn.Linear(d_qnn, d_fused)
        self.out_norm = nn.LayerNorm(d_fused)

    @staticmethod
    def norm_entropy(logits):
        p = logits.float().softmax(-1)
        ent = -(p * p.clamp_min(1e-8).log()).sum(-1, keepdim=True)
        return (ent / math.log(logits.shape[-1])).detach()

    def forward(self, f_s, f_q, aux_s, aux_q):
        fs, fq = self.norm_s(f_s), self.norm_q(f_q)
        g = torch.cat([fs, fq, self.norm_entropy(aux_s), self.norm_entropy(aux_q)], -1)
        alpha = self.gate(g).float().softmax(-1).to(fs.dtype)       # (B,2)
        fused = alpha[:, :1] * self.proj_s(fs) + alpha[:, 1:] * self.proj_q(fq)
        return self.out_norm(fused), alpha


class QSpikeXAINet(nn.Module):
    """fusion: 'gated' (proposed) | 'concat' | 'snn' | 'quantum'."""

    def __init__(self, spec: TaskSpec, fusion: str = "gated", quantum: bool = True,
                 n_qubits: int = 8, n_layers: int = 4, n_heads: int = 4,
                 snn_width: int = 128, snn_blocks: int = 3, aux_weight: float = 0.3,
                 lb_weight: float = 0.01, dropout: float = 0.3):
        super().__init__()
        self.spec, self.fusion = spec, fusion
        self.aux_weight, self.lb_weight = aux_weight, lb_weight
        n_cls = spec.n_classes
        self.snn_stream = (SNNStream(spec.n_channels, spec.n_samples, width=snn_width,
                                     n_blocks=snn_blocks) if fusion != "quantum" else None)
        self.quantum_stream = (QuantumSpectralStream(spec, n_qubits, n_layers, n_heads, quantum=quantum)
                               if fusion != "snn" else None)
        d_s = self.snn_stream.out_dim if self.snn_stream else 0
        d_q = self.quantum_stream.out_dim if self.quantum_stream else 0
        if fusion == "gated":
            self.aux_snn = nn.Linear(d_s, n_cls)
            self.aux_qnn = nn.Linear(d_q, n_cls)
            self.router = ConfidenceGatedRouter(d_s, d_q, 256)
            self.head = mlp_head(256, n_cls, dropout=dropout)
        elif fusion == "concat":
            self.head = mlp_head(d_s + d_q, n_cls, dropout=dropout)
        else:
            self.head = mlp_head(d_s or d_q, n_cls, dropout=dropout)

    # ------------------------------------------------------------------ api
    def forward_train(self, x: torch.Tensor, scalogram: torch.Tensor | None = None) -> dict:
        """scalogram: optional precomputed CWT (used by XAI to attribute to bands)."""
        out = {}
        f_s = self.snn_stream(x) if self.snn_stream is not None else None
        f_q = None
        if self.quantum_stream is not None:
            f_q = (self.quantum_stream.forward_from_scalogram(scalogram) if scalogram is not None
                   else self.quantum_stream(x))
        if self.fusion == "gated":
            a_s, a_q = self.aux_snn(f_s), self.aux_qnn(f_q)
            fused, alpha = self.router(f_s, f_q, a_s, a_q)
            out.update(logits=self.head(fused), gate=alpha, aux_logits=[a_s, a_q])
        elif self.fusion == "concat":
            out["logits"] = self.head(torch.cat([f_s, f_q], -1))
        else:
            out["logits"] = self.head(f_s if f_s is not None else f_q)
        return out

    def forward(self, x: torch.Tensor, return_gate: bool = False):
        out = self.forward_train(x)
        if return_gate:
            return out["logits"], out.get("gate")
        return out["logits"]

    def extra_loss(self, out: dict, y: torch.Tensor, criterion) -> torch.Tensor:
        """Auxiliary stream losses + router load balancing (0 for ablations)."""
        if "aux_logits" not in out:
            return out["logits"].new_zeros(()).float()
        ce = sum(criterion(a.float(), y) for a in out["aux_logits"])
        lb = ((out["gate"].float().mean(0) - 0.5) ** 2).sum()
        return self.aux_weight * ce + self.lb_weight * lb

    def monitor(self) -> dict:
        m = {}
        if self.snn_stream is not None:
            m["spike_rate"] = self.snn_stream.spike_rate()
        return m
