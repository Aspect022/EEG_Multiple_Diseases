"""
Trainer for one (task, model, fold, seed) run.

Protocol
  * subject-level train / val / test split (data/dataset.py) - the test fold is
    only touched once, after model selection on the validation subjects
    (v1 selected the checkpoint on the same fold it reported -> optimistic).
  * AdamW + linear warm-up + cosine decay (per step), class-weighted CE with
    label smoothing, grad clipping, bf16 autocast (fp16 + GradScaler fallback).
  * GPU augmentation: amplitude scaling, Gaussian noise, time shift, channel
    dropout (multi-channel EEG only).
  * Checkpoint selection on validation window macro-F1 (tie-break: val loss).
  * Crash/preemption safe: `last.pt` is written every epoch and resumed;
    `result.json` marks a finished run and makes re-runs a no-op.
  * Test metrics: window level, subject level (soft vote) and, for event
    detection tasks, per-recording event-index agreement.
"""
from __future__ import annotations

import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, RandomSampler, Subset, WeightedRandomSampler

from ..config import TaskSpec, get_task, output_root
from ..data.dataset import build_fold_datasets
from ..models.registry import MODEL_HPARAMS, build_model, count_params
from .metrics import classification_metrics, recording_event_index, softmax, subject_level


@dataclass
class TrainConfig:
    epochs: int = 100
    lr: float | None = None            # None -> per-model default (registry)
    weight_decay: float = 0.02
    batch_size: int = 128
    warmup_epochs: int = 5
    patience: int = 20
    min_epochs: int = 15
    label_smoothing: float = 0.05
    grad_clip: float = 1.0
    num_workers: int = 6
    amp: bool = True
    augment: bool = True
    n_folds: int = 5
    device: str = "cuda"
    wandb: bool = True
    wandb_project: str = "EEG_new"
    max_steps_per_epoch: int = 0       # 0 = full epoch
    smoke: bool = False                # tiny run for CI / CPU tests


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment(x: torch.Tensor) -> torch.Tensor:
    B, C, T = x.shape
    x = x * torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.2)
    x = x + 0.05 * torch.randn_like(x) * (torch.rand(B, 1, 1, device=x.device) < 0.5)
    shift = int(torch.randint(-T // 10, T // 10 + 1, (1,)))
    if shift:
        x = torch.roll(x, shift, dims=-1)
    if C > 2:
        keep = (torch.rand(B, C, 1, device=x.device) > 0.1).to(x.dtype)
        x = x * keep
    return x


def is_oom(e: BaseException) -> bool:
    return isinstance(e, (torch.cuda.OutOfMemoryError, MemoryError)) or "out of memory" in str(e).lower()


def free_cuda():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_dir(task: str, model: str, seed: int, fold: int) -> str:
    return os.path.join(output_root(), "runs", task, model, f"seed{seed}", f"fold{fold}")


class Trainer:
    def __init__(self, task: str, model_name: str, fold: int, seed: int, cfg: TrainConfig,
                 out_dir: str | None = None):
        self.spec: TaskSpec = get_task(task)
        self.model_name, self.fold, self.seed, self.cfg = model_name, fold, seed, cfg
        self.out_dir = out_dir or run_dir(task, model_name, seed, fold)
        os.makedirs(self.out_dir, exist_ok=True)
        self.device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.lr = cfg.lr or MODEL_HPARAMS.get(model_name, {}).get("lr", 1e-3)
        use_cuda = self.device.type == "cuda"
        self.amp_dtype = (torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else torch.float16)
        self.use_amp = cfg.amp and use_cuda
        self.wandb_run = None
        self.micro = None        # micro-batch size after an OOM (None = whole batch)
        self.eval_micro = None

    # ---------------------------------------------------------------- data
    def _loaders(self):
        ds, split, _ = build_fold_datasets(self.spec, self.fold, self.cfg.n_folds, self.seed)
        g = torch.Generator()
        g.manual_seed(self.seed)
        nw = 0 if self.cfg.smoke else self.cfg.num_workers
        kw = dict(batch_size=self.cfg.batch_size, num_workers=nw, pin_memory=self.device.type == "cuda",
                  persistent_workers=nw > 0)
        extra = self.spec.extra
        n_train = len(ds["train"])
        per_epoch = extra.get("train_windows_per_epoch", 0) if not self.cfg.smoke else 0
        if extra.get("balanced_sampling"):
            # rare-event tasks (seizures): every class drawn equally often
            counts = np.bincount(ds["train"].labels, minlength=self.spec.n_classes).astype(float)
            w = 1.0 / np.maximum(counts, 1)[ds["train"].labels]
            sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double),
                                            num_samples=per_epoch or n_train, replacement=True, generator=g)
        elif per_epoch and n_train > per_epoch:
            sampler = RandomSampler(ds["train"], replacement=False, num_samples=per_epoch, generator=g)
        else:
            sampler = RandomSampler(ds["train"], generator=g)
        train = DataLoader(ds["train"], sampler=sampler, drop_last=n_train > self.cfg.batch_size, **kw)
        val_ds = ds["val"]
        cap = extra.get("val_windows_max", 0)
        if cap and len(val_ds) > cap:      # fixed random subset for per-epoch model selection
            idx = np.sort(np.random.default_rng(self.seed + self.fold).choice(len(val_ds), cap, replace=False))
            val_ds = Subset(val_ds, idx)
        val = DataLoader(val_ds, shuffle=False, **kw)
        test = DataLoader(ds["test"], shuffle=False, **kw)
        return ds, split, train, val, test

    # ---------------------------------------------------------------- wandb
    def _wandb_init(self, config: dict):
        if not self.cfg.wandb or os.environ.get("WANDB_MODE") == "disabled":
            return
        try:
            import wandb
            self.wandb_run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", self.cfg.wandb_project),
                entity=os.environ.get("WANDB_ENTITY") or None,
                group=self.spec.name, job_type=self.model_name,
                name=f"{self.spec.name}-{self.model_name}-s{self.seed}-f{self.fold}",
                tags=[self.spec.name, self.model_name], config=config, reinit=True,
                dir=self.out_dir)
        except Exception as e:  # noqa: BLE001
            print(f"[trainer] W&B disabled for this run: {e}", flush=True)
            self.wandb_run = None

    def _wandb_log(self, data: dict, step: int | None = None):
        if self.wandb_run is not None:
            try:
                self.wandb_run.log(data, step=step)
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ evaluate
    @torch.no_grad()
    def predict(self, model, loader):
        model.eval()
        logits, ys, subs, gates = [], [], [], []
        for x, y, s in loader:
            x = x.to(self.device, non_blocking=True)
            out = self._infer(model, x)
            logits.append(out["logits"])
            if out.get("gate") is not None:
                gates.append(out["gate"])
            ys.append(y)
            subs.append(s)
        logits = torch.cat(logits).numpy() if logits else np.zeros((0, self.spec.n_classes))
        res = {"logits": logits, "y": torch.cat(ys).numpy(), "subjects": torch.cat(subs).numpy()}
        if gates:
            res["gate"] = torch.cat(gates).numpy()
        return res

    def _infer(self, model, x) -> dict:
        """Forward in chunks; on CUDA OOM the chunk size is halved and remembered."""
        while True:
            m = self.eval_micro or len(x)
            try:
                lg, gt = [], []
                for i in range(0, len(x), m):
                    with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                        xs = x[i:i + m]
                        out = model.forward_train(xs) if hasattr(model, "forward_train") else {"logits": model(xs)}
                    lg.append(out["logits"].float().cpu())
                    if out.get("gate") is not None:
                        gt.append(out["gate"].float().cpu())
                return {"logits": torch.cat(lg), "gate": torch.cat(gt) if gt else None}
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or m <= 1:
                    raise
                free_cuda()
                self.eval_micro = max(1, m // 2)
                print(f"[trainer] OOM in evaluation -> chunks of {self.eval_micro}", flush=True)

    def _train_step(self, model, x, y, criterion, opt, scaler) -> float | None:
        """Forward/backward with OOM fallback.

        On CUDA OOM the batch is split into micro-batches with gradient
        accumulation (same effective batch size and loss scale); the reduced
        micro-batch size is kept for the rest of the run.
        """
        n = len(y)
        while True:
            m = self.micro or n
            opt.zero_grad(set_to_none=True)
            try:
                total = 0.0
                for i in range(0, n, m):
                    xs, ys = x[i:i + m], y[i:i + m]
                    with torch.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                        if hasattr(model, "forward_train"):
                            out = model.forward_train(xs)
                            loss = criterion(out["logits"].float(), ys) + model.extra_loss(out, ys, criterion)
                        else:
                            loss = criterion(model(xs).float(), ys)
                    if not torch.isfinite(loss):
                        opt.zero_grad(set_to_none=True)
                        return None
                    scaler.scale(loss * (len(ys) / n)).backward()
                    total += loss.detach().item() * len(ys)
                return total / n
            except Exception as e:  # noqa: BLE001
                if not is_oom(e) or m <= 2:
                    raise
                opt.zero_grad(set_to_none=True)
                free_cuda()
                self.micro = max(2, m // 2)
                print(f"[trainer] CUDA OOM at batch {n} -> gradient accumulation with micro-batch "
                      f"{self.micro}", flush=True)

    def evaluate(self, pred: dict, criterion=None) -> dict:
        probs = softmax(pred["logits"])
        m = {"window": classification_metrics(pred["y"], probs, self.spec.n_classes)}
        if self.spec.subject_level:
            m["subject"] = subject_level(pred["y"], probs, pred["subjects"], self.spec.n_classes)
        elif self.spec.n_classes == 2:
            m["recording"] = recording_event_index(pred["y"], probs, pred["subjects"])
        if criterion is not None and len(pred["y"]):
            m["loss"] = float(criterion(torch.from_numpy(pred["logits"]), torch.from_numpy(pred["y"])))
        if "gate" in pred:
            m["alpha_snn"] = float(pred["gate"][:, 0].mean())
            m["alpha_qnn"] = float(pred["gate"][:, 1].mean())
        return m

    # ----------------------------------------------------------------- fit
    def fit(self) -> dict:
        result_path = os.path.join(self.out_dir, "result.json")
        if os.path.exists(result_path):
            print(f"[trainer] already finished: {result_path}", flush=True)
            return json.load(open(result_path))

        set_seed(self.seed * 1000 + self.fold)
        torch.backends.cudnn.benchmark = True
        ds, split, train_dl, val_dl, test_dl = self._loaders()
        counts = ds["train"].class_counts(self.spec.n_classes)
        if (counts == 0).any():
            print(f"[trainer] WARNING: training fold lacks classes: {counts.tolist()}", flush=True)
        w = counts.sum() / np.maximum(counts, 1) / self.spec.n_classes
        if self.spec.extra.get("balanced_sampling"):
            w = np.ones_like(w, dtype=float)     # sampler already balances; avoid double correction
        weights = torch.tensor(w / w.mean(), dtype=torch.float32)
        criterion = nn.CrossEntropyLoss(weight=weights.to(self.device), label_smoothing=self.cfg.label_smoothing)
        eval_crit = nn.CrossEntropyLoss(weight=weights)

        model = build_model(self.model_name, self.spec).to(self.device)
        n_params = count_params(model)
        decay, no_decay = [], []
        for n, p in model.named_parameters():
            (no_decay if p.ndim <= 1 or n.endswith(".theta") or "pos" in n or "cls" in n else decay).append(p)
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": self.cfg.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=self.lr)
        steps_per_epoch = len(train_dl) if not self.cfg.max_steps_per_epoch else \
            min(len(train_dl), self.cfg.max_steps_per_epoch)
        total = max(1, self.cfg.epochs * steps_per_epoch)
        warm = max(1, self.cfg.warmup_epochs * steps_per_epoch)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * (0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
        scaler = torch.amp.GradScaler(enabled=self.use_amp and self.amp_dtype == torch.float16)

        config = {**asdict(self.cfg), "lr": self.lr, "task": self.spec.name, "model": self.model_name,
                  "fold": self.fold, "seed": self.seed, "n_params": n_params,
                  "n_train_windows": len(ds["train"]), "n_val_windows": len(ds["val"]),
                  "n_test_windows": len(ds["test"]), "train_class_counts": counts.tolist(),
                  "train_subjects": split.train, "val_subjects": split.val, "test_subjects": split.test}
        json.dump(config, open(os.path.join(self.out_dir, "config.json"), "w"), indent=1)
        self._wandb_init(config)
        print(f"[trainer] {self.spec.name}/{self.model_name} seed={self.seed} fold={self.fold} "
              f"params={n_params:,} windows train/val/test={len(ds['train'])}/{len(ds['val'])}/"
              f"{len(ds['test'])} subjects={len(split.train)}/{len(split.val)}/{len(split.test)} "
              f"device={self.device} lr={self.lr}", flush=True)

        start_epoch, best_score, best_epoch, bad, history = 1, -1e9, 0, 0, []
        last_path, best_path = os.path.join(self.out_dir, "last.pt"), os.path.join(self.out_dir, "best.pt")
        if os.path.exists(last_path):
            ck = torch.load(last_path, map_location=self.device, weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            start_epoch, best_score, best_epoch, bad, history = (ck["epoch"] + 1, ck["best_score"],
                                                                 ck["best_epoch"], ck["bad"], ck["history"])
            print(f"[trainer] resumed from epoch {ck['epoch']}", flush=True)

        for epoch in range(start_epoch, self.cfg.epochs + 1):
            t0 = time.time()
            model.train()
            tot, n_seen = 0.0, 0
            for step, (x, y, _) in enumerate(train_dl):
                if self.cfg.max_steps_per_epoch and step >= self.cfg.max_steps_per_epoch:
                    break
                x, y = x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)
                if self.cfg.augment:
                    x = augment(x)
                loss_val = self._train_step(model, x, y, criterion, opt, scaler)
                if loss_val is None:
                    print(f"[trainer] non-finite loss at epoch {epoch} step {step}; skipping batch", flush=True)
                    continue
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), self.cfg.grad_clip)
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss_val * len(y)
                n_seen += len(y)

            val = self.evaluate(self.predict(model, val_dl), eval_crit)
            score = val["window"]["macro_f1"] - 1e-3 * val.get("loss", 0.0)
            row = {"epoch": epoch, "train_loss": tot / max(1, n_seen), "val_loss": val.get("loss"),
                   "val_macro_f1": val["window"]["macro_f1"], "val_bal_acc": val["window"]["balanced_accuracy"],
                   "val_auc": val["window"]["auc_roc"], "lr": opt.param_groups[0]["lr"],
                   "epoch_time_s": time.time() - t0}
            if "subject" in val:
                row["val_subject_macro_f1"] = val["subject"]["macro_f1"]
            for k in ("alpha_snn", "alpha_qnn"):
                if k in val:
                    row[k] = val[k]
            if hasattr(model, "monitor"):
                row.update(model.monitor())
            history.append(row)
            self._wandb_log({f"{k}": v for k, v in row.items() if v is not None}, step=epoch)

            if score > best_score:
                best_score, best_epoch, bad = score, epoch, 0
                torch.save({"model": model.state_dict(), "epoch": epoch, "model_name": self.model_name,
                            "task": self.spec.name}, best_path)
            else:
                bad += 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch, "best_score": best_score, "best_epoch": best_epoch, "bad": bad,
                        "history": history}, last_path)
            print(f"[trainer] ep {epoch:3d} loss {row['train_loss']:.4f} val_loss {row['val_loss']:.4f} "
                  f"val_F1 {row['val_macro_f1']:.4f} best@{best_epoch} ({row['epoch_time_s']:.0f}s)", flush=True)
            if epoch >= self.cfg.min_epochs and bad >= self.cfg.patience:
                print(f"[trainer] early stop at epoch {epoch}", flush=True)
                break

        # ------------------------------------------------------------ test
        ck = torch.load(best_path, map_location=self.device, weights_only=False)
        model.load_state_dict(ck["model"])
        val = self.evaluate(self.predict(model, val_dl), eval_crit)
        test_pred = self.predict(model, test_dl)
        test = self.evaluate(test_pred, eval_crit)
        np.savez_compressed(os.path.join(self.out_dir, "test_predictions.npz"), **test_pred)
        with open(os.path.join(self.out_dir, "history.csv"), "w", newline="") as f:
            keys = sorted({k for r in history for k in r})
            wr = csv.DictWriter(f, fieldnames=keys)
            wr.writeheader()
            wr.writerows(history)

        result = {"task": self.spec.name, "model": self.model_name, "fold": self.fold, "seed": self.seed,
                  "n_params": n_params, "best_epoch": best_epoch, "epochs_run": len(history),
                  "lr": self.lr, "val": val, "test": test, "finished": time.strftime("%F %T")}
        with open(result_path + ".tmp", "w") as f:
            json.dump(result, f, indent=1)
        os.replace(result_path + ".tmp", result_path)
        if os.path.exists(last_path):
            os.remove(last_path)          # keep disk usage bounded; best.pt is kept

        summary = {"test/window_macro_f1": test["window"]["macro_f1"],
                   "test/window_bal_acc": test["window"]["balanced_accuracy"],
                   "test/window_auc": test["window"]["auc_roc"], "best_epoch": best_epoch}
        if "subject" in test:
            summary.update({"test/subject_macro_f1": test["subject"]["macro_f1"],
                            "test/subject_accuracy": test["subject"]["accuracy"]})
        if "recording" in test:
            summary.update({"test/index_r": test["recording"]["index_pearson_r"],
                            "test/severity_acc": test["recording"]["severity_accuracy"]})
        if self.wandb_run is not None:
            try:
                self.wandb_run.summary.update(summary)
                self.wandb_run.finish()
            except Exception:  # noqa: BLE001
                pass
        print(f"[trainer] DONE {self.spec.name}/{self.model_name} s{self.seed} f{self.fold}: "
              + " ".join(f"{k}={v:.4f}" for k, v in summary.items() if isinstance(v, float)), flush=True)
        return result
