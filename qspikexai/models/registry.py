"""Model factory: build_model(name, spec) for every entry in config.ALL_MODELS."""
from __future__ import annotations

from ..config import TaskSpec
from . import baselines as B
from .qspikexai_net import QSpikeXAINet

MODEL_FACTORIES = {
    # proposed
    "qspikexai": lambda s, **k: QSpikeXAINet(s, fusion="gated", quantum=True, **k),
    # ablations
    "classical_twin": lambda s, **k: QSpikeXAINet(s, fusion="gated", quantum=False, **k),
    "concat_fusion": lambda s, **k: QSpikeXAINet(s, fusion="concat", quantum=True, **k),
    "snn_only": lambda s, **k: QSpikeXAINet(s, fusion="snn", **k),
    "quantum_only": lambda s, **k: QSpikeXAINet(s, fusion="quantum", quantum=True, **k),
    # baselines
    "eegnet": B.EEGNet,
    "shallow_convnet": B.ShallowConvNet,
    "eeg_tcnet": B.EEGTCNet,
    "resnet1d": B.ResNet1D,
    "vit1d": B.ViT1D,
    "eeg_conformer": B.EEGConformer,
    "spectral_cnn": B.SpectralCNN,
}

# Per-model optimiser defaults (transformers prefer a lower LR).
MODEL_HPARAMS = {
    "vit1d": {"lr": 3e-4},
    "eeg_conformer": {"lr": 3e-4},
    "qspikexai": {"lr": 5e-4},
    "classical_twin": {"lr": 5e-4},
    "concat_fusion": {"lr": 5e-4},
    "snn_only": {"lr": 5e-4},
    "quantum_only": {"lr": 1e-3},
}


def build_model(name: str, spec: TaskSpec, **kwargs):
    if name not in MODEL_FACTORIES:
        raise KeyError(f"unknown model '{name}'; choose from {sorted(MODEL_FACTORIES)}")
    return MODEL_FACTORIES[name](spec, **kwargs)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
