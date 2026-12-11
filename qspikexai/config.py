"""
Task registry for QSpikeXAI-Net (v2).

Every task is described by one immutable TaskSpec.  Data preparation, splitting,
models and the trainer all read their shapes / label rules from here, so adding
a dataset means adding one entry below plus a source loader in data/sources.py.

Label rules
-----------
subject      every window inherits the recording/subject label (resting-state
             disorder classification: schizophrenia, dementia, depression).
center       window label = per-second label at the window centre (Apnea-ECG:
             3-minute context window, label = annotated centre minute).
min_overlap  window label = 1 if >= `min_overlap_sec` seconds of the window are
             covered by a scored respiratory event (UCDDB EEG apnea detection).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

STANDARD_1020 = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T3", "C3", "Cz", "C4", "T4",
    "T5", "P3", "Pz", "P4", "T6", "O1", "O2",
)

# 10-10 / alternative names that map onto the 19 classic 10-20 positions.
CHANNEL_ALIASES = {
    "T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6",
    "FP1": "Fp1", "FP2": "Fp2", "FZ": "Fz", "CZ": "Cz", "PZ": "Pz",
}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    disease: str
    dataset: str
    data_subdir: str
    channels: tuple
    fs: float                 # sampling rate after preprocessing (Hz)
    window_sec: float         # model input length
    stride_sec: float         # hop between consecutive windows
    class_names: tuple
    label_rule: str           # 'subject' | 'center' | 'min_overlap'
    min_overlap_sec: float = 10.0
    fmin: float = 0.5         # band-pass / CWT range
    fmax: float = 45.0
    n_freqs: int = 40
    notes: str = ""
    extra: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def n_channels(self) -> int:
        return len(self.channels)

    @property
    def n_samples(self) -> int:
        return int(round(self.window_sec * self.fs))

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def subject_level(self) -> bool:
        """True when the clinical label belongs to the person, not the window."""
        return self.label_rule == "subject"


TASKS: dict[str, TaskSpec] = {
    # ---------------------------------------------------------------- sleep
    "sleep_apnea": TaskSpec(
        name="sleep_apnea",
        disease="Obstructive sleep apnea (per-minute detection)",
        dataset="PhysioNet Apnea-ECG v1.0.0 (70 recordings, a/b/c/x, all labelled)",
        data_subdir="apnea-ecg",
        channels=("ECG",),
        fs=100.0,
        window_sec=180.0,      # previous + current + next minute
        stride_sec=60.0,
        class_names=("normal", "apnea"),
        label_rule="center",
        fmin=0.5, fmax=45.0,
        notes="Single-lead ECG. Records from the same person are grouped "
              "(age/sex/height/weight) so CV never leaks a person.",
    ),
    "sleep_apnea_eeg": TaskSpec(
        name="sleep_apnea_eeg",
        disease="Sleep apnea / hypopnea event detection from EEG+ECG",
        dataset="PhysioNet St. Vincent's UCD Sleep Apnea Database (25 PSGs)",
        data_subdir="ucddb",
        channels=("C3", "C4", "ECG"),
        fs=128.0,
        window_sec=30.0,
        stride_sec=15.0,
        class_names=("normal", "apnea_hypopnea"),
        label_rule="min_overlap",
        min_overlap_sec=10.0,
        fmin=0.5, fmax=45.0,
        notes="C3-A2, C4-A1, ECG. Airflow/SpO2 deliberately excluded so the "
              "model must detect events from brain + cardiac activity.",
    ),
    # ----------------------------------------------------------- psychiatry
    "schizophrenia": TaskSpec(
        name="schizophrenia",
        disease="Schizophrenia",
        dataset="RepOD 'EEG in schizophrenia' (Olejarczyk & Jernajczyk 2017; 14 SZ + 14 HC)",
        data_subdir="eeg-schizophrenia",
        channels=STANDARD_1020,
        fs=128.0,
        window_sec=10.0,
        stride_sec=5.0,
        class_names=("HC", "SZ"),
        label_rule="subject",
    ),
    "depression": TaskSpec(
        name="depression",
        disease="Major depressive disorder",
        dataset="Mumtaz et al. 'MDD Patients and Healthy Controls EEG Data (New)' figshare 4244171",
        data_subdir="depression-mumtaz",
        channels=STANDARD_1020,
        fs=128.0,
        window_sec=10.0,
        stride_sec=5.0,
        class_names=("HC", "MDD"),
        label_rule="subject",
        notes="Eyes-closed + eyes-open resting recordings, grouped per subject.",
    ),
    # ------------------------------------------------------ neurodegeneration
    "dementia": TaskSpec(
        name="dementia",
        disease="Alzheimer's disease / frontotemporal dementia",
        dataset="OpenNeuro ds004504 (Miltiadous et al. 2023; 36 AD, 23 FTD, 29 HC)",
        data_subdir="ds004504",
        channels=STANDARD_1020,
        fs=128.0,
        window_sec=10.0,
        stride_sec=5.0,
        class_names=("HC", "AD", "FTD"),
        label_rule="subject",
        notes="Open replacement for CAUEEG (MCI), which requires a signed data "
              "agreement. Neurodegenerative arm of the multi-disorder study.",
    ),
    "parkinsons": TaskSpec(
        name="parkinsons",
        disease="Parkinson's disease",
        dataset="OpenNeuro ds003490 (Cavanagh, 25 PD + 25 CTL) + ds002778 (UCSD, 15 PD + 16 HC); "
                "resting state, PD recorded OFF medication",
        data_subdir="parkinsons",
        channels=STANDARD_1020,
        fs=128.0,
        window_sec=10.0,
        stride_sec=5.0,
        class_names=("HC", "PD"),
        label_rule="subject",
        notes="Two sites pooled; fold stratification is by label and subjects never cross folds.",
    ),
    "depression_bdi": TaskSpec(
        name="depression_bdi",
        disease="Depression (Beck Depression Inventory)",
        dataset="OpenNeuro ds003478 (Cavanagh et al., 122 participants, 64-ch resting EEG)",
        data_subdir="ds003478",
        channels=STANDARD_1020,
        fs=128.0,
        window_sec=10.0,
        stride_sec=5.0,
        class_names=("low_BDI", "high_BDI"),
        label_rule="subject",
        notes="BDI <= 6 -> 0, BDI >= 13 -> 1 (Cavanagh 2019 cut-offs); intermediate scores excluded. "
              "Pre-task resting run (run-01) only.",
        extra={"bdi_low": 6, "bdi_high": 13},
    ),
    # ------------------------------------------------------- large-scale PSG
    "sleep_apnea_psg": TaskSpec(
        name="sleep_apnea_psg",
        disease="Sleep apnea / hypopnea detection from EEG+ECG (large scale)",
        dataset="PhysioNet/CinC Challenge 2018 training set (994 polysomnograms, MGH)",
        data_subdir="cinc2018",
        channels=("F3", "F4", "C3", "C4", "O1", "O2", "ECG"),
        fs=128.0,
        window_sec=30.0,
        stride_sec=15.0,
        class_names=("normal", "apnea_hypopnea"),
        label_rule="min_overlap",
        min_overlap_sec=10.0,
        notes="Obstructive/central/mixed apneas + hypopneas; airflow, effort and SaO2 excluded.",
        extra={"train_windows_per_epoch": 150_000, "val_windows_max": 40_000,
               "raw_gb": 130, "cache_gb": 50, "big": True},
    ),
    # ---------------------------------------------------------------- epilepsy
    "epilepsy": TaskSpec(
        name="epilepsy",
        disease="Epileptic seizure detection (cross-patient)",
        dataset="PhysioNet CHB-MIT Scalp EEG (23 paediatric patients, ~980 h, 198 seizures)",
        data_subdir="chbmit",
        channels=("FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
                  "FP2-F4", "F4-C4", "C4-P4", "P4-O2", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
                  "FZ-CZ", "CZ-PZ"),
        fs=128.0,
        window_sec=10.0,
        stride_sec=5.0,
        class_names=("interictal", "seizure"),
        label_rule="min_overlap",
        min_overlap_sec=5.0,
        notes="Bipolar double-banana montage. chb21 is the same patient as chb01 (grouped).",
        extra={"train_windows_per_epoch": 100_000, "val_windows_max": 60_000,
               "balanced_sampling": True, "raw_gb": 43, "cache_gb": 17, "big": True},
    ),
}

# Model names grouped for the experiment matrix.
BASELINE_MODELS = ("eegnet", "shallow_convnet", "eeg_tcnet", "resnet1d",
                   "vit1d", "eeg_conformer", "spectral_cnn")
ABLATION_MODELS = ("snn_only", "quantum_only", "concat_fusion", "classical_twin")
PROPOSED_MODELS = ("qspikexai",)
ALL_MODELS = PROPOSED_MODELS + ABLATION_MODELS + BASELINE_MODELS


def data_root() -> str:
    return os.environ.get("QSX_DATA_ROOT", os.path.join(_repo_root(), "data"))


def cache_root() -> str:
    return os.environ.get("QSX_CACHE_ROOT", os.path.join(_repo_root(), "cache"))


def output_root() -> str:
    return os.environ.get("QSX_OUTPUT_ROOT", os.path.join(_repo_root(), "outputs", "qspikexai"))


def results_root() -> str:
    return os.environ.get("QSX_RESULTS_ROOT", os.path.join(_repo_root(), "results"))


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_task(name: str) -> TaskSpec:
    if name not in TASKS:
        raise KeyError(f"Unknown task '{name}'. Known: {sorted(TASKS)}")
    return TASKS[name]
