"""Window-level, subject-level and recording-level metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, roc_auc_score)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def classification_metrics(y: np.ndarray, probs: np.ndarray, n_classes: int) -> dict:
    pred = probs.argmax(1)
    labels = list(range(n_classes))
    m = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) > 1 else float("nan"),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "kappa": float(cohen_kappa_score(y, pred)) if len(np.unique(y)) > 1 else float("nan"),
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    try:
        if n_classes == 2:
            m["auc_roc"] = float(roc_auc_score(y, probs[:, 1]))
        else:
            m["auc_roc"] = float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels))
    except ValueError:
        m["auc_roc"] = float("nan")
    if n_classes == 2:
        cm = np.array(m["confusion"])
        tn, fp, fn, tp = cm.ravel()
        m["sensitivity"] = float(tp / max(1, tp + fn))
        m["specificity"] = float(tn / max(1, tn + fp))
    return m


def subject_level(y: np.ndarray, probs: np.ndarray, subjects: np.ndarray, n_classes: int) -> dict:
    """Average window probabilities per subject (soft voting)."""
    subs = np.unique(subjects)
    ys = np.array([np.bincount(y[subjects == s]).argmax() for s in subs])
    ps = np.stack([probs[subjects == s].mean(0) for s in subs])
    out = classification_metrics(ys, ps, n_classes)
    out["n_subjects"] = int(len(subs))
    return out


def recording_event_index(y: np.ndarray, probs: np.ndarray, subjects: np.ndarray) -> dict:
    """For event-detection tasks: per-subject predicted vs true event index.

    index = 60 * fraction of windows labelled 'event' (Apnea-ECG: apnea minutes
    per hour, the quantity the PhysioNet/CinC 2000 challenge scores).
    """
    subs = np.unique(subjects)
    true = np.array([60.0 * y[subjects == s].mean() for s in subs])
    pred = np.array([60.0 * (probs[subjects == s].argmax(1) == 1).mean() for s in subs])
    r = float(np.corrcoef(true, pred)[0, 1]) if len(subs) > 2 and true.std() > 0 and pred.std() > 0 else float("nan")
    # Severity agreement using the same cut-offs as AHI (5 / 15 / 30 per hour)
    grade = lambda v: np.digitize(v, [5, 15, 30])  # noqa: E731
    return {"n_subjects": int(len(subs)), "index_pearson_r": r,
            "index_mae": float(np.abs(true - pred).mean()),
            "severity_accuracy": float((grade(true) == grade(pred)).mean()),
            "per_subject": {"true": true.round(2).tolist(), "pred": pred.round(2).tolist()}}
