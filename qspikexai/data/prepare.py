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
Signals are stored continuously (float16); windows are cut on the fly by dataset.py.

Memory / disk fallbacks
  * filtering + resampling run one channel at a time (peak RAM ~ 3 copies of a
    single channel instead of the whole multi-channel recording);
  * the process pool is sized from AVAILABLE RAM (cgroup aware) and the raw file
    sizes, not just the CPU count;
  * if a worker dies (Linux OOM killer -> BrokenProcessPool) or raises
    MemoryError, the unfinished recordings are retried one at a time;
  * before writing, free disk is checked against the expected cache size;
  * the manifest is rebuilt from every cached recording, so recordings whose raw
    files were deleted after preprocessing (streaming mode, data/stream.py) are
    still used.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from fractions import Fraction

import numpy as np
from scipy import signal as sps

from ..config import TASKS, cache_root, data_root
from ..resources import available_ram_gb, free_disk_gb, workers_for
from .sources import SOURCES, Recording

MANIFEST = "manifest.json"


def _filter_resample_channel(x: np.ndarray, fs_in: float, spec, sos, notches, frac) -> np.ndarray:
    x = sps.sosfiltfilt(sos, x)
    for b, a in notches:
        x = sps.filtfilt(b, a, x)
    if frac is not None:
        x = sps.resample_poly(x, frac.numerator, frac.denominator)
    return x


def preprocess(sig: np.ndarray, fs_in: float, spec) -> tuple[np.ndarray, np.ndarray]:
    """(C, N) raw -> (C, N') float32 band-passed, resampled, robust-scaled; + channel mask."""
    C = sig.shape[0]
    nyq = fs_in / 2.0
    hi = min(spec.fmax, 0.95 * nyq)
    sos = sps.butter(4, [spec.fmin / nyq, hi / nyq], btype="band", output="sos")
    notches = [sps.iirnotch(line / nyq, Q=30.0) for line in (50.0, 60.0) if line < 0.95 * nyq]
    frac = (Fraction(spec.fs / fs_in).limit_denominator(1000) if abs(fs_in - spec.fs) > 1e-6 else None)
    n_out = int(np.ceil(sig.shape[1] * (frac.numerator / frac.denominator))) if frac else sig.shape[1]

    out = np.zeros((C, n_out), dtype=np.float32)
    mask = np.zeros(C, dtype=np.uint8)
    for c in range(C):                       # one channel at a time keeps peak RAM low
        x = np.asarray(sig[c], dtype=np.float64)
        finite = np.isfinite(x)
        if finite.mean() < 0.5 or np.nanstd(x) == 0:
            continue
        x = np.where(finite, x, 0.0)
        x = _filter_resample_channel(x, fs_in, spec, sos, notches, frac)[:n_out]
        med = np.median(x)
        q75, q25 = np.percentile(x, [75, 25])
        scale = (q75 - q25) / 1.349
        if scale < 1e-12:
            continue
        out[c, :len(x)] = np.clip((x - med) / scale, -20.0, 20.0)
        mask[c] = 1
        del x
    return out, mask


def _raw_size_gb(rec: Recording) -> float:
    paths = [rec.path] + [rec.path + ext for ext in (".mat", ".dat", ".fdt")]
    fdt = os.path.splitext(rec.path)[0] + ".fdt"
    paths.append(fdt)
    return sum(os.path.getsize(p) for p in set(paths) if os.path.isfile(p)) / 1e9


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
    del raw
    if mask.sum() == 0:
        raise RuntimeError("no usable channel")
    need_gb = sig.size * 2 / 1e9 + 0.5
    if free_disk_gb(out_dir) < need_gb + 2.0:
        raise OSError(f"not enough disk for cache ({need_gb:.1f} GB needed in {out_dir})")
    tmp = sig_path[:-4] + ".tmp.npy"
    np.save(tmp, sig.astype(np.float16))      # values are clipped to +-20: fp16 is exact enough
    os.replace(tmp, sig_path)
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
    with open(meta_path + ".tmp", "w") as f:
        json.dump(entry, f)
    os.replace(meta_path + ".tmp", meta_path)     # json written last = recording complete
    return entry


def _cached_entries(out_dir: str) -> dict:
    """All fully written recordings in the cache (json written last)."""
    out = {}
    for f in os.listdir(out_dir):
        if f.endswith(".json") and f != MANIFEST and not f.endswith(".tmp"):
            try:
                e = json.load(open(os.path.join(out_dir, f)))
                if os.path.exists(os.path.join(out_dir, e["file"])):
                    out[e["rec_id"]] = e
            except Exception:  # noqa: BLE001
                continue
    return out


def prepare_task(task: str, workers: int = 8) -> dict:
    spec = TASKS[task]
    discover, _ = SOURCES[task]
    root = os.path.join(data_root(), spec.data_subdir)
    out_dir = os.path.join(cache_root(), task)
    os.makedirs(out_dir, exist_ok=True)
    recs = discover(root) if os.path.isdir(root) else []
    done = _cached_entries(out_dir)
    todo = [r for r in recs if r.rec_id not in done]
    print(f"[prepare] {task}: {len(recs)} recordings on disk, {len(done)} already cached, "
          f"{len(todo)} to process", flush=True)

    failed = {}
    if todo:
        # raw int16/24 -> float64 (x4) for the loaded file + the picked channels (x4) + temps
        per = max(0.5, 8.0 * max(_raw_size_gb(r) for r in todo[:50]) + 0.3)
        n = workers_for(per, max_workers=workers)
        print(f"[prepare] {task}: {n} workers (~{per:.1f} GB each, {available_ram_gb():.0f} GB RAM free)",
              flush=True)
        remaining = list(todo)
        if n > 1:
            remaining = []
            try:
                with ProcessPoolExecutor(max_workers=n) as ex:
                    futs = {ex.submit(_process, task, r, out_dir): r for r in todo}
                    for fut in as_completed(futs):
                        r = futs[fut]
                        try:
                            fut.result()
                        except (MemoryError, BrokenProcessPool):
                            remaining.append(r)
                        except Exception as e:  # noqa: BLE001
                            failed[r.rec_id] = str(e)[:300]
                            print(f"[prepare] {task}/{r.rec_id} FAILED: {e}", flush=True)
            except BrokenProcessPool:
                pass
            cached = _cached_entries(out_dir)
            remaining = [r for r in todo if r.rec_id not in cached and r.rec_id not in failed]
            if remaining:
                print(f"[prepare] {task}: worker pool ran out of memory - retrying "
                      f"{len(remaining)} recordings one at a time", flush=True)
        for r in remaining:                       # sequential fallback (lowest memory)
            try:
                _process(task, r, out_dir)
            except Exception as e:  # noqa: BLE001
                failed[r.rec_id] = str(e)[:300]
                print(f"[prepare] {task}/{r.rec_id} FAILED: {e}", flush=True)
                traceback.print_exc()

    entries = sorted(_cached_entries(out_dir).values(), key=lambda e: e["rec_id"])
    manifest = {
        "task": task, "fs": spec.fs, "channels": list(spec.channels),
        "created": time.strftime("%F %T"), "recordings": entries,
        "failed": [{"rec_id": k, "error": v} for k, v in failed.items()],
        "n_subjects": len({e["subject"] for e in entries}),
    }
    tmp = os.path.join(out_dir, MANIFEST + ".tmp")
    with open(tmp, "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp, os.path.join(out_dir, MANIFEST))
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
