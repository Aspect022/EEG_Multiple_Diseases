"""Train/evaluate one (task, model, fold, seed).

    python -m qspikexai.train --task depression --model qspikexai --fold 0 --seed 0
"""
from __future__ import annotations

import argparse
import sys

from .training.trainer import TrainConfig, Trainer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-steps-per-epoch", type=int, default=0)
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    cfg = TrainConfig(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, patience=a.patience,
                      num_workers=a.num_workers, device=a.device, n_folds=a.folds,
                      wandb=not a.no_wandb, amp=not a.no_amp,
                      max_steps_per_epoch=a.max_steps_per_epoch,
                      min_epochs=min(15, a.epochs), warmup_epochs=min(5, max(1, a.epochs // 10)))
    Trainer(a.task, a.model, a.fold, a.seed, cfg, out_dir=a.out_dir).fit()
    return 0


if __name__ == "__main__":
    sys.exit(main())
