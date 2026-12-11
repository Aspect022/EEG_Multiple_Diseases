"""
Disk-aware batched download + preprocessing for the very large PhysioNet sets.

    python -m qspikexai.data.stream --tasks sleep_apnea_psg,epilepsy

Mode is chosen from free disk space (re-checked before every batch):
  keep     free >= remaining raw + remaining cache + margin
           -> download, preprocess, keep the raw files (same as download+prepare)
  stream   free >= remaining cache + margin
           -> per batch: download N recordings, preprocess them, DELETE their raw
              files (only after the cached copy is fully written)
  partial  not even that fits -> process as many recordings as fit, then stop
           cleanly; the manifest lists what is cached and training uses it.
Resumable: recordings already in the cache are never downloaded again.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.parse

from ..config import TASKS, cache_root, data_root
from ..resources import free_disk_gb
from .download import _log, _parallel, fetch_bytes
from .prepare import _cached_entries, prepare_task

MARGIN_GB = 15.0


def _cinc_group(rel: str):
    if rel.startswith("training/") and rel.endswith((".mat", ".hea", ".arousal")) \
            and not rel.endswith("-arousal.mat"):
        return os.path.basename(os.path.dirname(rel))           # record id
    return False                                                # not wanted


def _chb_group(rel: str):
    if not rel.startswith("chb"):
        return False
    if rel.endswith("-summary.txt"):
        return None                                             # always kept
    if rel.endswith(".edf"):
        return os.path.splitext(os.path.basename(rel))[0]
    return False


STREAM_DEFS = {
    "sleep_apnea_psg": ("challenge-2018", "1.0.0", _cinc_group),
    "epilepsy": ("chbmit", "1.0.0", _chb_group),
}


def stream_task(task: str, batch: int = 32, workers: int = 16) -> dict:
    spec = TASKS[task]
    slug, ver, group_fn = STREAM_DEFS[task]
    dest = os.path.join(data_root(), spec.data_subdir)
    cdir = os.path.join(cache_root(), task)
    os.makedirs(dest, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    base = f"https://physionet.org/files/{slug}/{ver}/"

    always, groups = [], {}
    for line in fetch_bytes(base + "SHA256SUMS.txt").decode().splitlines():
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        sha, rel = parts[0], parts[1].strip().lstrip("*")
        g = group_fn(rel)
        if g is False:
            continue
        job = (base + urllib.parse.quote(rel), os.path.join(dest, rel), {"sha256": sha})
        (always.append(job) if g is None else groups.setdefault(g, []).append(job))
    _parallel(always)

    raw_total, cache_total = spec.extra.get("raw_gb", 100.0), spec.extra.get("cache_gb", 40.0)
    n_total = max(1, len(groups))
    per_raw, per_cache = raw_total / n_total, cache_total / n_total
    cached = set(_cached_entries(cdir))
    pending = [g for g in sorted(groups) if g not in cached]
    _log(f"{task}: {len(groups)} recordings listed, {len(groups) - len(pending)} already cached, "
         f"{len(pending)} to go")

    mode = None
    for i in range(0, len(pending), batch):
        chunk = pending[i:i + batch]
        free = free_disk_gb(dest)
        left = len(pending) - i
        if free >= left * (per_raw + per_cache) + MARGIN_GB:
            new_mode = "keep"
        elif free >= len(chunk) * (per_raw + per_cache) + left * per_cache + MARGIN_GB:
            new_mode = "stream"
        elif free >= len(chunk) * (per_raw + per_cache) + MARGIN_GB:
            new_mode = "partial"
        else:
            _log(f"{task}: STOP - only {free:.0f} GB free; {i} of {len(pending)} pending recordings "
                 f"processed this session. Free disk and re-run to continue.")
            break
        if new_mode != mode:
            _log(f"{task}: disk {free:.0f} GB free -> mode '{new_mode}'")
            mode = new_mode
        jobs = [j for g in chunk for j in groups[g]]
        st = _parallel(jobs)
        if st["failed"]:
            _log(f"{task}: {st['failed']} files failed in this batch (will be retried on re-run)")
        prepare_task(task, workers)
        if mode != "keep":
            done = set(_cached_entries(cdir))
            freed = 0
            for g in chunk:
                if g in done:
                    for _, path, _ in groups[g]:
                        if os.path.exists(path):
                            freed += os.path.getsize(path)
                            os.remove(path)
            _log(f"{task}: batch {i // batch + 1}: raw files deleted after caching ({freed / 1e9:.1f} GB freed)")
    return prepare_task(task, workers)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(STREAM_DEFS))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    for t in [x.strip() for x in a.tasks.split(",") if x.strip()]:
        t0 = time.time()
        try:
            if t in STREAM_DEFS:
                stream_task(t, a.batch, a.workers)
            else:                                   # small datasets: plain path
                from .download import main as dl
                dl(["--tasks", t])
                prepare_task(t, a.workers)
        except Exception as e:  # noqa: BLE001
            _log(f"{t}: streaming FAILED: {e}")
        _log(f"{t}: finished in {(time.time() - t0) / 60:.0f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
