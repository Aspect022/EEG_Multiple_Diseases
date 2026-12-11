"""
Aggregate every finished run into paper-ready tables.

Outputs (results/):
  qspikexai_runs.csv          one row per (task, model, seed, fold)
  canonical_results.csv       spec schema, one row per run
  qspikexai_summary.csv / .md mean +- std per task x model, plus
                              * pooled subject-level metrics: for each seed the
                                test folds are concatenated (every subject is
                                tested exactly once) -> mean +- std over seeds
                              * Wilcoxon signed-rank test of the proposed model
                                vs. every other model (paired over seed x fold)
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from .config import TASKS, output_root, results_root
from .training.metrics import classification_metrics, recording_event_index, softmax, subject_level

PROPOSED = "qspikexai"


def _ms(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return (float(v.mean()), float(v.std())) if len(v) else (float("nan"), float("nan"))


def collect():
    runs = []
    for p in glob.glob(os.path.join(output_root(), "runs", "*", "*", "seed*", "fold*", "result.json")):
        r = json.load(open(p))
        r["dir"] = os.path.dirname(p)
        runs.append(r)
    return runs


def pooled(runs, spec):
    """Concatenate test predictions over folds per seed."""
    by_seed = defaultdict(list)
    for r in runs:
        f = os.path.join(r["dir"], "test_predictions.npz")
        if os.path.exists(f):
            by_seed[r["seed"]].append(np.load(f))
    out = defaultdict(list)
    for seed, parts in by_seed.items():
        y = np.concatenate([p["y"] for p in parts])
        lg = np.concatenate([p["logits"] for p in parts])
        s = np.concatenate([p["subjects"] for p in parts])
        pr = softmax(lg)
        w = classification_metrics(y, pr, spec.n_classes)
        out["pooled_window_macro_f1"].append(w["macro_f1"])
        if spec.subject_level:
            m = subject_level(y, pr, s, spec.n_classes)
            for k in ("accuracy", "balanced_accuracy", "macro_f1", "auc_roc"):
                out[f"pooled_subject_{k}"].append(m[k])
        elif spec.n_classes == 2:
            m = recording_event_index(y, pr, s)
            out["pooled_index_r"].append(m["index_pearson_r"])
            out["pooled_severity_acc"].append(m["severity_accuracy"])
    return out


def main(argv=None) -> int:
    RESULTS = results_root()
    os.makedirs(RESULTS, exist_ok=True)
    runs = collect()
    if not runs:
        print("[summarize] no finished runs yet")
        return 0

    rows = []
    for r in runs:
        t = r["test"]
        row = {"task": r["task"], "model": r["model"], "seed": r["seed"], "fold": r["fold"],
               "n_params": r["n_params"], "best_epoch": r["best_epoch"],
               **{f"win_{k}": t["window"].get(k) for k in
                  ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "auc_roc", "kappa")},
               "alpha_snn": t.get("alpha_snn"), "alpha_qnn": t.get("alpha_qnn")}
        if "subject" in t:
            row.update({f"subj_{k}": t["subject"].get(k) for k in ("accuracy", "macro_f1", "auc_roc")})
        if "recording" in t:
            row.update({"rec_index_r": t["recording"]["index_pearson_r"],
                        "rec_severity_acc": t["recording"]["severity_accuracy"]})
        rows.append(row)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("task", "model", "seed", "fold"), k))
    with open(os.path.join(RESULTS, "qspikexai_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["task"], r["model"], r["seed"], r["fold"])))

    # canonical schema (spec section 10.3)
    canon = ["run_id", "date", "task", "model", "dataset", "n_subjects", "fold", "epoch_best", "accuracy",
             "balanced_accuracy", "macro_f1", "weighted_f1", "auc_roc", "alpha_snn_mean", "alpha_qnn_mean",
             "command", "seed", "notes"]
    with open(os.path.join(RESULTS, "canonical_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=canon)
        w.writeheader()
        for r in runs:
            t = r["test"]
            w.writerow({"run_id": f"{r['task']}-{r['model']}-s{r['seed']}-f{r['fold']}",
                        "date": r.get("finished"), "task": r["task"], "model": r["model"],
                        "dataset": TASKS[r["task"]].dataset,
                        "n_subjects": t.get("subject", t.get("recording", {})).get("n_subjects"),
                        "fold": r["fold"], "epoch_best": r["best_epoch"],
                        "accuracy": t["window"]["accuracy"], "balanced_accuracy": t["window"]["balanced_accuracy"],
                        "macro_f1": t["window"]["macro_f1"], "weighted_f1": t["window"]["weighted_f1"],
                        "auc_roc": t["window"]["auc_roc"], "alpha_snn_mean": t.get("alpha_snn"),
                        "alpha_qnn_mean": t.get("alpha_qnn"),
                        "command": f"python -m qspikexai.train --task {r['task']} --model {r['model']} "
                                   f"--seed {r['seed']} --fold {r['fold']}",
                        "seed": r["seed"], "notes": "window-level test metrics; subject-level in qspikexai_runs.csv"})

    # summary per task x model
    groups = defaultdict(list)
    for r in runs:
        groups[(r["task"], r["model"])].append(r)
    summary, md = [], ["# QSpikeXAI-Net results (test folds, mean ± std)\n"]
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None
    for task in sorted({t for t, _ in groups}):
        spec = TASKS[task]
        md.append(f"\n## {task} — {spec.disease}\n\nDataset: {spec.dataset}\n")
        head = "| model | runs | params | win macro-F1 | win bal-acc | win AUC |"
        if spec.subject_level:
            head += " pooled subj acc | pooled subj macro-F1 | pooled subj AUC |"
        elif spec.n_classes == 2:
            head += " pooled index r | pooled severity acc |"
        head += " p vs proposed |"
        md += [head, "|" + "---|" * (head.count("|") - 1)]
        prop = {(r["seed"], r["fold"]): r["test"]["window"]["macro_f1"] for r in groups.get((task, PROPOSED), [])}
        models = sorted([m for t, m in groups if t == task], key=lambda m: (m != PROPOSED, m))
        for model in models:
            rs = groups[(task, model)]
            f1 = _ms([r["test"]["window"]["macro_f1"] for r in rs])
            ba = _ms([r["test"]["window"]["balanced_accuracy"] for r in rs])
            auc = _ms([r["test"]["window"]["auc_roc"] for r in rs])
            pl = pooled(rs, spec)
            p = float("nan")
            if wilcoxon and model != PROPOSED:
                pairs = [(prop[(r["seed"], r["fold"])], r["test"]["window"]["macro_f1"]) for r in rs
                         if (r["seed"], r["fold"]) in prop]
                if len(pairs) >= 5 and any(a != b for a, b in pairs):
                    p = float(wilcoxon([a for a, _ in pairs], [b for _, b in pairs]).pvalue)
            entry = {"task": task, "model": model, "runs": len(rs), "params": rs[0]["n_params"],
                     "win_macro_f1_mean": f1[0], "win_macro_f1_std": f1[1], "win_bal_acc_mean": ba[0],
                     "win_bal_acc_std": ba[1], "win_auc_mean": auc[0], "win_auc_std": auc[1],
                     "wilcoxon_p_vs_proposed": p}
            for k, v in pl.items():
                entry[f"{k}_mean"], entry[f"{k}_std"] = _ms(v)
            summary.append(entry)
            cell = lambda m: f"{m[0]:.3f} ± {m[1]:.3f}"  # noqa: E731
            line = f"| {'**'+model+'**' if model == PROPOSED else model} | {len(rs)} | {rs[0]['n_params']:,} | " \
                   f"{cell(f1)} | {cell(ba)} | {cell(auc)} |"
            if spec.subject_level:
                line += " " + " | ".join(cell(_ms(pl.get(f"pooled_subject_{k}", [])))
                                         for k in ("accuracy", "macro_f1", "auc_roc")) + " |"
            elif spec.n_classes == 2:
                line += f" {cell(_ms(pl.get('pooled_index_r', [])))} | {cell(_ms(pl.get('pooled_severity_acc', [])))} |"
            line += f" {'' if model == PROPOSED else ('n/a' if np.isnan(p) else f'{p:.3g}')} |"
            md.append(line)
    keys = sorted({k for s in summary for k in s}, key=lambda k: (k not in ("task", "model"), k))
    with open(os.path.join(RESULTS, "qspikexai_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(summary)
    md.append("\nWindow metrics: mean ± std over seed×fold test splits. Pooled subject metrics: "
              "test folds concatenated per seed (each subject tested once), mean ± std over seeds. "
              "p: two-sided Wilcoxon signed-rank on window macro-F1, paired by seed×fold.\n")
    open(os.path.join(RESULTS, "qspikexai_summary.md"), "w", encoding="utf-8").write("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
