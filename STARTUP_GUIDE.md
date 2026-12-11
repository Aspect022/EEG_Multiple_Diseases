# QSpikeXAI-Net v2 — Startup Guide (GPU cluster)

**One command does everything.** It downloads data, preprocesses, tests, trains every model on
every GPU, then writes the summary tables and the XAI report. It detaches from your terminal and
survives logout.

```bash
git clone https://github.com/Aspect022/EEG_Multiple_Diseases.git EEG && cd EEG
cp .env.example .env && nano .env        # paste WANDB_API_KEY (never commit .env)
bash run_everything.sh
tail -f logs/run_everything.log
```

Re-running the same command after a crash or reboot resumes where it stopped. Finished runs are
skipped, and interrupted runs resume from their last epoch.

| Command | Purpose |
|---|---|
| `bash run_everything.sh --quick` | 15-minute smoke run of the full chain (3 epochs, 1 seed), written to `outputs/qspikexai_quick/` |
| `bash run_everything.sh --tasks depression,dementia --models qspikexai,eegnet` | subset |
| `bash run_everything.sh --seeds 5 --jobs-per-gpu 4` | more seeds / denser GPU packing |
| `kill $(cat logs/run_everything.pid); pkill -f qspikexai.train` | stop |
| `grep -c '"done"' outputs/qspikexai/status.json` | count finished runs |

## Requirements
Linux, Python ≥ 3.9 with `venv`, NVIDIA driver, and about 30 GB of free disk for raw data plus
cache. No other setup is needed: CUDA PyTorch and all packages go into `.venv/`.

## The tasks (all datasets are open and downloaded automatically)

| task id | disorder | dataset | subjects | label unit |
|---|---|---|---|---|
| `sleep_apnea` | obstructive sleep apnea | PhysioNet Apnea-ECG (all 70 recordings incl. x-set labels) | 32 people | per minute (+ per-recording apnea index / severity) |
| `sleep_apnea_eeg` | apnea/hypopnea from **EEG** + ECG | PhysioNet UCDDB (St Vincent's / UCD) | 25 | 30-s window |
| `schizophrenia` | schizophrenia | RepOD "EEG in schizophrenia" (Olejarczyk 2017) | 14 SZ + 14 HC | subject |
| `depression` | major depressive disorder | Mumtaz et al., figshare 4244171 (EC + EO) | ~34 MDD + ~30 HC | subject |
| `dementia` | Alzheimer's / frontotemporal dementia | OpenNeuro ds004504 | 36 AD + 23 FTD + 29 HC | subject |

Notes:
* **MCI (CAUEEG)** and **MODMA** need signed data agreements, so they cannot be downloaded
  unattended. The `dementia` task (ds004504) is the open neurodegenerative arm.
* If `repod.icm.edu.pl` is unreachable, schizophrenia is skipped and everything else still runs.
  To recover, put `h01.edf … s14.edf` in `data/eeg-schizophrenia/` (or set `QSX_SCHIZO_URL`) and
  re-run.

## The model matrix (12 models)
* **Proposed:** `qspikexai`. It has two streams: a spiking stream (PLIF + SEW residual + temporal
  attention) and a quantum stream (Morlet CWT, then a multi-head 8-qubit data re-uploading VQC).
  A confidence-gated router combines them.
* **Ablations:**
  * `snn_only`, `quantum_only`: each stream on its own.
  * `concat_fusion`: both streams, with no router.
  * `classical_twin`: identical to the proposed model, but the VQC is replaced by an MLP with the
    same inputs and outputs and about the same parameter count. This is the test of whether the
    quantum layer helps.
* **Baselines:** `eegnet`, `shallow_convnet`, `eeg_tcnet`, `resnet1d`, `vit1d`, `eeg_conformer`,
  and `spectral_cnn` (a classical CNN on the same scalogram).

## Evaluation protocol
* Subject-level 5-fold stratified group CV. Each training split holds out subjects for
  validation, and the test fold is never used for model selection. Repeated Apnea-ECG nights of
  the same person are grouped together.
* 3 seeds. Reported metrics:
  * window-level macro-F1, balanced accuracy and AUC;
  * subject-level metrics pooled over folds;
  * for apnea, the apnea-index correlation and severity agreement;
  * Wilcoxon tests of the proposed model against every other model.

## Outputs
* `results/qspikexai_summary.md` and `.csv`: paper tables.
* `results/qspikexai_runs.csv` and `results/canonical_results.csv`: one row per run.
* `results/xai/<task>/`: IG channel importance, band importance, per-class quantum-gate
  attribution, qubit knock-out and router gate distributions.
* `outputs/qspikexai/runs/<task>/<model>/seed*/fold*/`: config, history, metrics, best checkpoint
  and test predictions.
* W&B project `qspikexai`, grouped by task. Without a key, runs are logged offline. Upload them
  later with `wandb sync outputs/qspikexai/runs/*/*/*/*/wandb/offline-run-*`.

## Code map
```
qspikexai/config.py            task registry (channels, fs, windows, labels)
qspikexai/data/download.py     dataset downloaders (PhysioNet, figshare, OpenNeuro, RepOD)
qspikexai/data/sources.py      per-dataset readers + label parsing
qspikexai/data/prepare.py      filtering, resampling, robust scaling -> cache/
qspikexai/data/dataset.py      windowing + subject-level CV splits
qspikexai/models/              snn.py, quantum.py, spectral.py, qspikexai_net.py, baselines.py
qspikexai/training/            trainer (AMP, resume, W&B) + metrics
qspikexai/run_all.py           multi-GPU scheduler
qspikexai/summarize.py         tables + statistics
qspikexai/xai_report.py        explainability report
tests/test_qspikexai.py        CPU test-suite (run automatically before training)
```
