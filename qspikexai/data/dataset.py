"""
Windowed datasets + subject-level cross-validation.

Splitting protocol (per fold, per seed)
  * StratifiedGroupKFold over SUBJECTS -> test fold (never touched for model
    selection).
  * From the remaining subjects a stratified subject-level validation split is
    drawn for early stopping / checkpoint selection.
  * Recordings of one person (e.g. repeated Apnea-ECG nights, EC+EO sessions in
    the depression set) always stay together.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from torch.utils.data import Dataset

from ..config import TaskSpec, cache_root
from .prepare import load_manifest


# ------------------------------------------------------------------- windows
def window_index(entry: dict, spec: TaskSpec, labels: np.ndarray | None):
    """Return (starts, labels) for one recording."""
    win, hop = spec.n_samples, int(round(spec.stride_sec * spec.fs))
    n = entry["n_samples"]
    if n < win:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    starts = np.arange(0, n - win + 1, hop, dtype=np.int64)
    if spec.label_rule == "subject":
        return starts, np.full(len(starts), entry["label"], np.int64)

    fs = spec.fs
    if spec.label_rule == "center":
        centre = ((starts + win // 2) / fs).astype(np.int64)
        centre = np.clip(centre, 0, len(labels) - 1)
        y = labels[centre].astype(np.int64)
    elif spec.label_rule == "min_overlap":
        y = np.empty(len(starts), np.int64)
        csum = np.concatenate([[0], np.cumsum(labels == 1)])
        scored = np.concatenate([[0], np.cumsum(labels >= 0)])
        for i, s in enumerate(starts):
            a = int(s / fs)
            b = min(len(labels), int(np.ceil((s + win) / fs)))
            if scored[b] - scored[a] < (b - a) * 0.5:
                y[i] = -1
            else:
                y[i] = int(csum[b] - csum[a] >= spec.min_overlap_sec)
    else:
        raise ValueError(spec.label_rule)
    keep = y >= 0
    return starts[keep], y[keep]


class WindowDataset(Dataset):
    """Memory-mapped windows. Returns (x[C,T] float32, y, subject_idx)."""

    def __init__(self, spec: TaskSpec, entries: list[dict], subject_to_idx: dict,
                 cache_dir: str | None = None):
        self.spec = spec
        self.cache_dir = cache_dir or os.path.join(cache_root(), spec.name)
        self.entries = entries
        self._signals = [None] * len(entries)
        rec_idx, starts, ys, subj = [], [], [], []
        for i, e in enumerate(entries):
            labels = None
            if e.get("labels_file"):
                labels = np.load(os.path.join(self.cache_dir, e["labels_file"]))
            s, y = window_index(e, spec, labels)
            rec_idx.append(np.full(len(s), i))
            starts.append(s)
            ys.append(y)
            subj.append(np.full(len(s), subject_to_idx[e["subject"]]))
        self.rec_idx = np.concatenate(rec_idx) if rec_idx else np.zeros(0, np.int64)
        self.starts = np.concatenate(starts) if starts else np.zeros(0, np.int64)
        self.labels = np.concatenate(ys) if ys else np.zeros(0, np.int64)
        self.subjects = np.concatenate(subj) if subj else np.zeros(0, np.int64)

    def _sig(self, i):
        if self._signals[i] is None:   # lazy mmap (safe with DataLoader workers)
            self._signals[i] = np.load(os.path.join(self.cache_dir, self.entries[i]["file"]),
                                       mmap_mode="r")
        return self._signals[i]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, k):
        r, s = self.rec_idx[k], self.starts[k]
        x = np.array(self._sig(r)[:, s:s + self.spec.n_samples], dtype=np.float32)
        return torch.from_numpy(x), int(self.labels[k]), int(self.subjects[k])

    def class_counts(self, n_classes):
        return np.bincount(self.labels, minlength=n_classes)


# --------------------------------------------------------------------- splits
@dataclass
class FoldSplit:
    fold: int
    train: list
    val: list
    test: list


def subject_table(entries: list[dict]):
    """One row per subject: (subject, stratification label)."""
    strat = {}
    for e in entries:
        strat.setdefault(e["subject"], []).append(e["strat"])
    subjects = sorted(strat)
    y = np.array([max(set(v), key=v.count) for v in (strat[s] for s in subjects)])
    return subjects, y


def make_folds(entries: list[dict], n_folds: int = 5, seed: int = 0,
               val_frac: float = 0.15) -> list[FoldSplit]:
    subjects, y = subject_table(entries)
    subjects = np.array(subjects)
    # merge strata that are too small to be stratified
    y = _merge_rare(y, n_folds)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = []
    for k, (tr, te) in enumerate(sgkf.split(subjects, y, groups=subjects)):
        tr_s, tr_y = subjects[tr], y[tr]
        n_val = max(2, int(round(val_frac * len(tr_s))))
        try:
            yy = _merge_rare(tr_y, 2)
            sss = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed + k)
            a, b = next(sss.split(tr_s, yy))
        except ValueError:
            rng = np.random.default_rng(seed + k)
            perm = rng.permutation(len(tr_s))
            a, b = perm[n_val:], perm[:n_val]
        folds.append(FoldSplit(k, sorted(tr_s[a]), sorted(tr_s[b]), sorted(subjects[te])))
    return folds


def _merge_rare(y: np.ndarray, min_count: int) -> np.ndarray:
    y = y.copy()
    vals, cnt = np.unique(y, return_counts=True)
    if len(vals) <= 1:
        return y
    major = vals[np.argmax(cnt)]
    for v, c in zip(vals, cnt):
        if c < min_count:
            y[y == v] = major
    return y


def build_fold_datasets(spec: TaskSpec, fold: int, n_folds: int = 5, seed: int = 0,
                        manifest: dict | None = None):
    manifest = manifest or load_manifest(spec.name)
    entries = manifest["recordings"]
    split = make_folds(entries, n_folds, seed)[fold]
    subjects = sorted({e["subject"] for e in entries})
    s2i = {s: i for i, s in enumerate(subjects)}
    by_subject = lambda S: [e for e in entries if e["subject"] in set(S)]  # noqa: E731
    ds = {name: WindowDataset(spec, by_subject(S), s2i)
          for name, S in (("train", split.train), ("val", split.val), ("test", split.test))}
    assert not (set(split.train) & set(split.test)) and not (set(split.val) & set(split.test))
    assert not (set(split.train) & set(split.val))
    return ds, split, subjects
