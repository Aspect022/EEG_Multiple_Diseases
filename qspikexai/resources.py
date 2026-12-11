"""
Host resource probing used to size worker pools and choose fallback modes.

All functions are best-effort and never raise: on an unknown platform they
return conservative defaults.  cgroup (container / SLURM) limits are respected,
so a job on a shared node does not size itself by the whole machine.
"""
from __future__ import annotations

import os
import shutil


def cpu_count() -> int:
    try:
        n = len(os.sched_getaffinity(0))          # respects taskset / SLURM cpu binding
    except AttributeError:
        n = os.cpu_count() or 4
    try:                                          # cgroup v2 cpu quota
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            n = min(n, max(1, int(int(q) / int(p))))
    except Exception:  # noqa: BLE001
        pass
    return max(1, n)


def available_ram_gb() -> float:
    avail = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) / 1e6
                break
    except Exception:  # noqa: BLE001
        pass
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            lim = open(path).read().strip()
            if lim != "max" and int(lim) < 1 << 60:
                used = 0
                for upath in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
                    if os.path.exists(upath):
                        used = int(open(upath).read().strip())
                        break
                cg = (int(lim) - used) / 1e9
                avail = cg if avail is None else min(avail, cg)
                break
        except Exception:  # noqa: BLE001
            continue
    if avail is None:
        try:
            import psutil  # optional
            avail = psutil.virtual_memory().available / 1e9
        except Exception:  # noqa: BLE001
            avail = 8.0
    return max(0.5, avail)


def free_disk_gb(path: str) -> float:
    p = os.path.abspath(path)
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return shutil.disk_usage(p).free / 1e9
    except Exception:  # noqa: BLE001
        return float("inf")


def workers_for(per_worker_gb: float, max_workers: int | None = None, reserve_gb: float = 4.0) -> int:
    """How many parallel workers fit in RAM (and CPUs)."""
    by_ram = int(max(0.0, available_ram_gb() - reserve_gb) // max(per_worker_gb, 0.1))
    n = min(cpu_count(), by_ram if by_ram > 0 else 1)
    if max_workers:
        n = min(n, max_workers)
    return max(1, n)
