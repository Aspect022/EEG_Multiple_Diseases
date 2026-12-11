"""
Full experiment matrix on all available GPUs.

    python -m qspikexai.run_all                       # everything (5 folds x 3 seeds)
    python -m qspikexai.run_all --tasks depression --models qspikexai,eegnet --seeds 1

* One subprocess per (task, model, seed, fold), scheduled over
  n_gpus x jobs_per_gpu slots (CUDA_VISIBLE_DEVICES pinning).
* Finished runs (result.json) are skipped -> safe to restart at any time.
* OOM -> retried with half the batch size; other failures retried once,
  then recorded in outputs/qspikexai/status.json while the rest continues.
* Ordering: seed 0 of the whole matrix first (complete paper tables early),
  proposed model + ablations before baselines.
* At the end: summary tables + statistics (summarize.py) and XAI (xai_report.py).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time

from .config import ALL_MODELS, TASKS, output_root
from .data.prepare import task_ready
from .training.trainer import run_dir

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def detect_gpus() -> list[tuple[str, float]]:
    """[(gpu_id, total_memory_GB)] honouring CUDA_VISIBLE_DEVICES."""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.total",
                                       "--format=csv,noheader,nounits"], text=True, timeout=30)
        gpus = [(a.strip(), float(b) / 1024) for a, b in (l.split(",") for l in out.splitlines() if l.strip())]
    except Exception:  # noqa: BLE001
        gpus = []
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        keep = [g.strip() for g in env.split(",") if g.strip()]
        mem = dict(gpus)
        gpus = [(g, mem.get(g, 24.0)) for g in keep]
    return gpus


class Status:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.data = json.load(open(path)) if os.path.exists(path) else {}

    def set(self, key, **kw):
        with self.lock:
            self.data[key] = {**self.data.get(key, {}), **kw, "time": time.strftime("%F %T")}
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.data, f, indent=1)
            os.replace(tmp, self.path)


def run_job(job, gpu, args, status: Status, log_dir):
    task, model, seed, fold = job
    key = f"{task}/{model}/s{seed}/f{fold}"
    bs, nw = args.batch_size, args.num_workers
    for attempt in range(4):
        log = os.path.join(log_dir, f"{task}__{model}__s{seed}__f{fold}.log")
        cmd = [sys.executable, "-m", "qspikexai.train", "--task", task, "--model", model,
               "--seed", str(seed), "--fold", str(fold), "--folds", str(args.folds),
               "--epochs", str(args.epochs), "--batch-size", str(bs),
               "--patience", str(args.patience), "--num-workers", str(nw)]
        if args.no_wandb:
            cmd.append("--no-wandb")
        if args.max_steps_per_epoch:
            cmd += ["--max-steps-per-epoch", str(args.max_steps_per_epoch)]
        env = {**os.environ, "PYTHONPATH": REPO + os.pathsep + os.environ.get("PYTHONPATH", "")}
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        status.set(key, state="running", gpu=gpu, attempt=attempt, batch_size=bs)
        t0 = time.time()
        with open(log, "a") as fh:
            fh.write(f"\n===== attempt {attempt} batch_size={bs} gpu={gpu} {time.strftime('%F %T')}\n")
            fh.flush()
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO, env=env)
        mins = (time.time() - t0) / 60
        if rc == 0:
            status.set(key, state="done", minutes=round(mins, 1))
            print(f"[run_all] DONE   {key} on gpu {gpu} in {mins:.1f} min", flush=True)
            return
        tail = open(log, errors="ignore").read()[-4000:]
        low = tail.lower()
        oom = "out of memory" in low
        loader_killed = "dataloader worker" in low or "killed by signal" in low or rc in (-9, 137)
        print(f"[run_all] FAILED {key} (rc={rc}{', OOM' if oom else ''}"
              f"{', host RAM' if loader_killed else ''}) attempt {attempt}", flush=True)
        if loader_killed:                 # host RAM exhausted: fewer loader processes, smaller batch
            nw = nw // 2
            bs = max(8, bs // 2) if nw == 0 else bs
        elif oom:                         # in-process micro-batching already failed: halve batch
            bs = max(8, bs // 2)
        elif attempt >= 1:
            break
    status.set(key, state="failed", log=log)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="all")
    ap.add_argument("--models", default="all")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--jobs-per-gpu", type=int, default=0, help="0 = auto from GPU memory")
    ap.add_argument("--num-workers", type=int, default=-1, help="-1 = auto from CPUs / concurrent jobs")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--skip-summary", action="store_true")
    a = ap.parse_args(argv)

    tasks = list(TASKS) if a.tasks == "all" else [t.strip() for t in a.tasks.split(",")]
    models = list(ALL_MODELS) if a.models == "all" else [m.strip() for m in a.models.split(",")]
    ready = [t for t in tasks if task_ready(t, min_subjects=a.folds + 2)]
    for t in set(tasks) - set(ready):
        print(f"[run_all] SKIP task {t}: dataset not prepared / too few subjects", flush=True)

    jobs = [(t, m, s, f) for s in range(a.seeds) for m in models for t in ready for f in range(a.folds)
            if not os.path.exists(os.path.join(run_dir(t, m, s, f), "result.json"))]
    gpus = detect_gpus()
    # concurrent jobs per GPU: explicit, else ~1 per 20 GB of GPU memory (1..4)
    slots = [g for g, mem in gpus
             for _ in range(a.jobs_per_gpu or max(1, min(4, int(mem // 20))))] or [None]
    if a.num_workers < 0:
        from .resources import available_ram_gb, cpu_count
        by_cpu = max(0, cpu_count() // len(slots) - 1)
        by_ram = int(available_ram_gb() // (len(slots) * 1.5))      # ~1.5 GB per loader process
        a.num_workers = max(0, min(8, by_cpu, by_ram))
    gpus = [g for g, _ in gpus]
    os.makedirs(output_root(), exist_ok=True)
    log_dir = os.path.join(output_root(), "logs")
    os.makedirs(log_dir, exist_ok=True)
    status = Status(os.path.join(output_root(), "status.json"))
    print(f"[run_all] {len(jobs)} jobs pending | tasks={ready} | models={models} | "
          f"gpus={gpus or 'CPU'} | slots={len(slots)} | loader workers/job={a.num_workers}", flush=True)

    q: queue.Queue = queue.Queue()
    for j in jobs:
        q.put(j)

    def worker(gpu):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            try:
                run_job(job, gpu, a, status, log_dir)
            except Exception as e:  # noqa: BLE001
                print(f"[run_all] scheduler error on {job}: {e}", flush=True)

    threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in slots]
    for th in threads:
        th.start()
        time.sleep(2)
    for th in threads:
        th.join()

    failed = [k for k, v in status.data.items() if v.get("state") == "failed"]
    print(f"[run_all] matrix finished. failed runs: {len(failed)}", flush=True)
    for k in failed:
        print(f"   - {k}: {status.data[k].get('log')}", flush=True)
    if not a.skip_summary:
        from .summarize import main as summarize
        summarize([])
    return 0


if __name__ == "__main__":
    sys.exit(main())
