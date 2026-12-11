"""
One-off preprocessing: raw files -> cache/<task>/{rec}.npy + manifest.json

    python -m qspikexai.data.prepare --tasks all --workers 16

Pipeline per recording (identical for train/val/test, nothing is fitted
across recordings so there is no leakage):
  1. pick the task channels (missing channels -> zeros + channel mask)
  2. zero-phase band-pass [fmin, fmax] (4th order Butterworth, SOS) at the
     original rate, notch 50 Hz and 60 Hz when below Nyquist
  3. polyphase resampling to TaskSpec.fs
  4. robust per-channel scaling (median / IQR) and clipping to +-20 so single
     artefacts cannot dominate (the old code zeroed whole channels whenever any
     sample crossed 150 uV, which silently wiped real EEG)
Signals are stored continuously; windows are cut on the fly by dataset.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction

import numpy as np
from scipy import signal as sps

from ..config import TASKS, cache_root, data_root
from .sources import SOURCES, Recording

MANIFEST = "manifest.json"


def preprocess(sig: np.ndarray, fs_in: float, spec) -> tuple[np.ndarray, np.ndarray]:
    sig = np.asarray(sig, dtype=np.float64)
    mask = np.isfinite(sig).all(axis=1) & (np.nanstd(sig, axis=1) > 0)
    sig = np.where(np.isfinite(sig), sig, 0.0)
    sig[~mask] = 0.0

    nyq = fs_in / 2.0
    hi = min(spec.fmax, 0.95 * nyq)
    sos = sps.butter(4, [spec.fmin / nyq, hi / nyq], btype="band", output="sos")
    sig = sps.sosfiltfilt(sos, sig, axis=-1)
    for line in (50.0, 60.0):
        if line < 0.95 * nyq:
            b, a = sps.iirnotch(line / nyq, Q=30.0)
            sig = sps.filtfilt(b, a, sig, axis=-1)

    if abs(fs_in - spec.fs) > 1e-6:
        frac = Fraction(spec.fs / fs_in).limit_denominator(1000)
        sig = sps.resample_poly(sig, frac.numerator, frac.denominator, axis=-1)

    med = np.median(sig, axis=1, keepdims=True)
    q75, q25 = np.percentile(sig, [75, 25], axis=1, keepdims=True)
    scale = (q75 - q25) / 1.349
    scale[scale < 1e-12] = 1.0
    sig = np.clip((sig - med) / scale, -20.0, 20.0)
    sig[~mask] = 0.0
    return sig.astype(np.float32), mask.astype(np.uint8)


def _process(task: str, rec: Recording, out_dir: str) -> dict:
    spec = TASKS[task]
    sig_path = os.path.join(out_dir, f"{rec.rec_id}.npy")
    lab_path = os.path.join(out_dir, f"{rec.rec_id}_labels.npy")
    meta_path = os.path.join(out_dir, f"{rec.rec_id}.json")
    if os.path.exists(sig_path) and os.path.exists(meta_path):
        return json.load(open(meta_path))

    _, load = SOURCES[task]
    raw, fs_in, sec_labels = load(rec, spec.channels)
    sig, mask = preprocess(raw, fs_in, spec)
    if mask.sum() == 0:
        raise RuntimeError("no usable channel")
    np.save(sig_path, sig.astype(np.float16))      # values are clipped to +-20: fp16 is exact enough
    entry = {
        "rec_id": rec.rec_id, "subject": rec.subject, "label": int(rec.label),
        "strat": int(rec.strat), "n_samples": int(sig.shape[1]),
        "channel_mask": mask.tolist(), "file": os.path.basename(sig_path),
        "labels_file": None, "fs_original": fs_in,
        "info": {k: v for k, v in rec.info.items() if isinstance(v, (int, float, str))},
    }
    if sec_labels is not None:
        np.save(lab_path, sec_labels.astype(np.int8))
        entry["labels_file"] = os.path.basename(lab_path)
        entry["n_scored_sec"] = int((sec_labels >= 0).sum())
        entry["event_fraction"] = float((sec_labels == 1).sum() / max(1, (sec_labels >= 0).sum()))
    with open(meta_path, "w") as f:
        json.dump(entry, f)
    return entry


def prepare_task(task: str, workers: int = 8) -> dict:
    spec = TASKS[task]
    discover, _ = SOURCES[task]
    root = os.path.join(data_root(), spec.data_subdir)
    out_dir = os.path.join(cache_root(), task)
    os.makedirs(out_dir, exist_ok=True)
    recs = discover(root) if os.path.isdir(root) else []
    print(f"[prepare] {task}: {len(recs)} recordings found in {root}", flush=True)
    entries, failed = [], []
    with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {ex.submit(_process, task, r, out_dir): r for r in recs}
        for fut in as_completed(futs):
            r = futs[fut]
            try:
                entries.append(fut.result())
            except Exception as e:  # noqa: BLE001
                failed.append({"rec_id": r.rec_id, "error": str(e)[:300]})
                print(f"[prepare] {task}/{r.rec_id} FAILED: {e}", flush=True)
                traceback.print_exc()
    entries.sort(key=lambda e: e["rec_id"])
    manifest = {
        "task": task, "fs": spec.fs, "channels": list(spec.channels),
        "created": time.strftime("%F %T"), "recordings": entries, "failed": failed,
        "n_subjects": len({e["subject"] for e in entries}),
    }
    with open(os.path.join(out_dir, MANIFEST), "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"[prepare] {task}: {len(entries)} ok, {len(failed)} failed, "
          f"{manifest['n_subjects']} subjects", flush=True)
    return manifest


def load_manifest(task: str) -> dict:
    path = os.path.join(cache_root(), task, MANIFEST)
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run `python -m qspikexai.data.prepare --tasks {task}`")
    return json.load(open(path))


def task_ready(task: str, min_subjects: int = 10) -> bool:
    try:
        m = load_manifest(task)
    except FileNotFoundError:
        return False
    return m["n_subjects"] >= min_subjects


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4))
    a = ap.parse_args(argv)
    tasks = list(TASKS) if a.tasks == "all" else a.tasks.split(",")
    for t in tasks:
        try:
            prepare_task(t.strip(), a.workers)
        except Exception as e:  # noqa: BLE001
            print(f"[prepare] {t} FAILED entirely: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
