# QSpikeXAI-Net v2 — Startup Guide (GPU cluster)

**One command does everything.** It pulls the latest code, decrypts the W&B key, downloads all
datasets, preprocesses, tests, trains every model on every GPU, and writes the tables and XAI
report. It runs under `nohup` + `setsid`, so closing the terminal or SSH session does not stop it.

```bash
git clone https://github.com/Aspect022/EEG_Multiple_Diseases.git EEG && cd EEG
bash start.sh --save-pass     # first time only: asks the .env.enc passphrase, saves it (chmod 600)
tail -f logs/run_everything.log
```
After that, `bash start.sh` alone needs no input. Re-running it after a crash or reboot resumes
where it stopped.

| Command | Purpose |
|---|---|
| `bash start.sh` | start or resume (detached) |
| `bash start.sh --status` | count finished / failed runs |
| `bash start.sh --stop` | stop everything |
| `bash start.sh --quick` | smoke run of the whole chain (3 epochs, 1 seed, small datasets only) |
| `bash start.sh --tasks depression,parkinsons --models qspikexai,eegnet` | subset |
| `bash start.sh --seeds 5 --jobs-per-gpu 4` | more seeds / denser GPU packing |

W&B logs to the project **`EEG_new`**. Runs are grouped by task, and the job type is the model.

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
| `parkinsons` | Parkinson's disease (OFF medication) | OpenNeuro ds003490 + ds002778 | 40 PD + 41 HC | subject |
| `depression_bdi` | depression (BDI ≤ 6 vs ≥ 13) | OpenNeuro ds003478 | ~120 screened | subject |
| `sleep_apnea_psg` | apnea/hypopnea from 6-ch EEG + ECG | PhysioNet CinC 2018 (~135 GB) | 994 PSGs | 30-s window |
| `epilepsy` | seizure detection, cross-patient | PhysioNet CHB-MIT (~42 GB) | 23 patients, 198 seizures | 10-s window |

The two large datasets download in the background while the other tasks train. They are skipped
automatically if the disk lacks space (about 250 GB and 80 GB free, respectively).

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

## Resource fallbacks (automatic)
| Limit hit | What happens |
|---|---|
| Little free disk for CinC 2018 / CHB-MIT | `qspikexai/data/stream.py` checks free space before every batch. If raw + cache fits, raw files are kept. If only the cache fits, it downloads a batch, preprocesses it, then deletes the batch's raw files. If even that doesn't fit, it processes what fits and stops cleanly; training uses what is cached. |
| Low host RAM during preprocessing | Channels are filtered one at a time. The worker pool is sized from available RAM (cgroup-aware). If a worker is OOM-killed, the remaining recordings are retried one by one. |
| GPU out of memory in training | The batch is split into micro-batches with gradient accumulation, so the effective batch is unchanged. The smaller micro-batch is kept for the rest of the run. |
| GPU out of memory in evaluation / XAI | Inference is chunked and the chunk size halves until it fits. XAI falls back to one window at a time. |
| Long windows (3-min ECG) | The wavelet transform runs in frequency chunks under `QSX_CWT_BUDGET_GB` (default 1). |
| DataLoader worker killed (host RAM) | The scheduler retries the job with half the loader workers, and halves the batch once workers reach 0. |
| Job concurrency | Jobs per GPU are set from GPU memory (~1 per 20 GB, at most 4). Loader workers per job are set from CPUs and RAM. Override with `--jobs-per-gpu` / `--num-workers`. |
