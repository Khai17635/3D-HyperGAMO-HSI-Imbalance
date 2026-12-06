from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from .data import CLASS_NAMES


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = probabilities.argmax(axis=1)
    labels = np.arange(len(CLASS_NAMES))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    recall = np.divide(
        np.diag(cm), cm.sum(axis=1), out=np.zeros(len(labels), dtype=np.float64), where=cm.sum(axis=1) != 0
    )
    precision, _, per_class_f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    clipped = np.clip(probabilities[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    one_hot = np.eye(len(CLASS_NAMES), dtype=np.float64)[y_true]
    return {
        "oa": float(accuracy_score(y_true, y_pred)),
        "aa": float(recall.mean()),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "g_mean": float(np.prod(recall) ** (1.0 / len(recall))),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "nll": float(-np.log(clipped).mean()),
        "brier": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "per_class": [
            {
                "id": int(i + 1),
                "name": CLASS_NAMES[i],
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(per_class_f1[i]),
                "support": int(support[i]),
            }
            for i in labels
        ],
        "confusion_matrix": cm.tolist(),
    }

