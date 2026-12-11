"""
Explainability report for the trained proposed model on every task.

    python -m qspikexai.xai_report [--tasks all] [--seed 0] [--max-samples 512]

For each task and each CV fold (test subjects of that fold):
  * Integrated-Gradients channel importance (raw signal)
  * scalogram attribution -> frequency-band and channel importance
  * per-class quantum gate attribution (heads x layers x qubits x gates)
  * qubit knock-out (causal check of the gate attribution)
  * router gate (alpha_snn / alpha_qnn) distribution per class
Results are averaged over folds -> results/xai/<task>/xai_summary.json + PNGs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .config import TASKS, results_root
from .data.dataset import build_fold_datasets
from .data.prepare import task_ready
from .models.registry import build_model
from .models.spectral import log_frequencies
from .training.trainer import free_cuda, is_oom, run_dir
from .xai.quantum_xai import per_class_quantum_profile, qubit_knockout
from .xai.signal_xai import channel_band_summary, channel_importance, integrated_gradients, scalogram_attribution


def _plots(out_dir, task, summ):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    spec = TASKS[task]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    ch = summ["ig_channel_importance"]
    ax[0].bar(list(ch), list(ch.values()))
    ax[0].set_title("IG channel importance")
    ax[0].tick_params(axis="x", rotation=90)
    bands = summ["band_importance"]
    ax[1].bar(list(bands), list(bands.values()), color="tab:orange")
    ax[1].set_title("Scalogram band importance")
    for c, a in summ["router_alpha_snn_by_class"].items():
        ax[2].hist(a, bins=30, alpha=0.5, label=f"{spec.class_names[int(c)]}")
    ax[2].set_title("Router alpha_SNN by class")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "signal_xai.png"), dpi=200)
    plt.close(fig)
    prof = summ["quantum_profile"]
    if prof:
        fig, axes = plt.subplots(1, len(prof), figsize=(5 * len(prof), 4), squeeze=False)
        for ax_, (c, p) in zip(axes[0], prof.items()):
            m = np.array(p["layer_x_qubit"])
            im = ax_.imshow(m, aspect="auto", cmap="viridis")
            ax_.set_title(f"VQC attribution - {spec.class_names[int(c)]}")
            ax_.set_xlabel("qubit")
            ax_.set_ylabel("layer")
            fig.colorbar(im, ax=ax_)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "quantum_gate_attribution.png"), dpi=200)
        plt.close(fig)


def task_report(task: str, seed: int, folds: int, max_samples: int, device) -> dict | None:
    spec = TASKS[task]
    freqs = log_frequencies(spec.fmin, spec.fmax, spec.n_freqs)
    acc = {"ig": [], "band": [], "scal_ch": [], "prof": [], "ko": [], "gates": {}}
    for fold in range(folds):
        ck_path = os.path.join(run_dir(task, "qspikexai", seed, fold), "best.pt")
        if not os.path.exists(ck_path):
            continue
        model = build_model("qspikexai", spec).to(device)
        model.load_state_dict(torch.load(ck_path, map_location=device, weights_only=False)["model"])
        model.eval()
        ds, _, _ = build_fold_datasets(spec, fold, folds, seed)
        test = ds["test"]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(test), size=min(max_samples, len(test)), replace=False)
        dl = DataLoader(Subset(test, idx), batch_size=32, shuffle=False)
        def explain(x, y):
            x = x.to(device)
            ig = integrated_gradients(model, x, steps=16)
            acc["ig"].append(np.abs(ig).sum(-1).sum(0))
            sa = scalogram_attribution(model, x)
            acc["band"].append(sa.sum(0))
            acc["ko"].append(qubit_knockout(model, x))
            with torch.no_grad():
                g = model.forward_train(x)["gate"][:, 0].float().cpu().numpy()
            for c in np.unique(y.numpy()):
                acc["gates"].setdefault(int(c), []).extend(g[y.numpy() == c].tolist())

        for x, y, _ in dl:
            try:
                explain(x, y)
            except Exception as e:  # noqa: BLE001
                if not is_oom(e):
                    raise
                free_cuda()                         # GPU memory fallback: one window at a time
                for i in range(len(y)):
                    explain(x[i:i + 1], y[i:i + 1])
        try:
            acc["prof"].append(per_class_quantum_profile(model, dl, device, spec.n_classes, max_samples))
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                raise
            free_cuda()
            small = DataLoader(Subset(test, idx), batch_size=4, shuffle=False)
            acc["prof"].append(per_class_quantum_profile(model, small, device, spec.n_classes, max_samples))
        print(f"[xai] {task} fold {fold} done", flush=True)
    if not acc["ig"]:
        return None
    ig = np.sum(acc["ig"], 0)
    band_map = np.sum(acc["band"], 0)[None]                  # (1,C,F,T)
    cb = channel_band_summary(band_map, freqs, spec.channels)
    prof = {}
    for c in range(spec.n_classes):
        mats = [p[c]["theta_attribution"] for p in acc["prof"] if c in p]
        if mats:
            m = np.mean(mats, 0)                              # (H,L,Q,3)
            prof[c] = {"layer_x_qubit": m.mean((0, 3)).tolist(), "head_scores": m.mean((1, 2, 3)).tolist(),
                       "layer_scores": m.mean((0, 2, 3)).tolist(), "qubit_scores": m.mean((0, 1, 3)).tolist(),
                       "gate_type_scores": dict(zip(("RZ_phi", "RY_theta", "RZ_omega"),
                                                    m.mean((0, 1, 2)).tolist()))}
    return {"task": task, "ig_channel_importance": channel_importance(ig[None, :, None], spec.channels),
            "scalogram_channel_importance": cb["channel_scores"], "band_importance": cb["band_scores"],
            "quantum_profile": prof, "qubit_knockout_logit_drop": np.mean(acc["ko"], 0).tolist(),
            "router_alpha_snn_by_class": acc["gates"],
            "router_alpha_snn_mean_by_class": {c: float(np.mean(v)) for c, v in acc["gates"].items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--max-samples", type=int, default=512)
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
    for t in tasks:
        if not task_ready(t, a.folds + 2):
            continue
        try:
            summ = task_report(t, a.seed, a.folds, a.max_samples, device)
        except Exception as e:  # noqa: BLE001
            print(f"[xai] {t} failed: {e}", flush=True)
            continue
        if summ is None:
            print(f"[xai] {t}: no trained qspikexai checkpoints", flush=True)
            continue
        out = os.path.join(results_root(), "xai", t)
        os.makedirs(out, exist_ok=True)
        _plots(out, t, summ)
        summ["router_alpha_snn_by_class"] = {c: v[:2000] for c, v in summ["router_alpha_snn_by_class"].items()}
        json.dump(summ, open(os.path.join(out, "xai_summary.json"), "w"), indent=1)
        print(f"[xai] {t}: wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
