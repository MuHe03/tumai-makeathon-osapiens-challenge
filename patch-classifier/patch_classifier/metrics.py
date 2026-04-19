"""Metric wrappers around sklearn."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


def _sklearn_metrics():
    try:
        from sklearn.metrics import accuracy_score, f1_score, jaccard_score, precision_score, recall_score, roc_auc_score
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn is required for validation metrics. Install it in the tumai env, "
            "for example: conda install -p /dss/dssmcmlfs01/pn39qo/pn39qo-dss-0000/"
            "di97fer/miniconda3/envs/tumai -c conda-forge scikit-learn"
        ) from exc
    return accuracy_score, f1_score, jaccard_score, precision_score, recall_score, roc_auc_score


def binary_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    accuracy_score, f1_score, jaccard_score, precision_score, recall_score, roc_auc_score = _sklearn_metrics()
    labels = labels.astype(np.int32)
    preds = (scores >= threshold).astype(np.int32)
    tp = float(((preds == 1) & (labels == 1)).sum())
    fp = float(((preds == 1) & (labels == 0)).sum())
    fn = float(((preds == 0) & (labels == 1)).sum())
    tn = float(((preds == 0) & (labels == 0)).sum())
    if len(np.unique(labels)) < 2:
        auroc = float("nan")
    else:
        auroc = float(roc_auc_score(labels, scores))

    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "precision": float(precision_score(labels, preds, zero_division=0)),
        "recall": float(recall_score(labels, preds, zero_division=0)),
        "f1": float(f1_score(labels, preds, zero_division=0)),
        "iou": float(jaccard_score(labels, preds, zero_division=0)),
        "auroc": auroc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


@dataclass
class MetricAccumulator:
    loss_sum: float = 0.0
    count: int = 0
    labels: list[np.ndarray] = field(default_factory=list)
    scores: list[np.ndarray] = field(default_factory=list)

    def update(self, logits: torch.Tensor, labels: torch.Tensor, loss: torch.Tensor | None = None) -> None:
        probs = torch.sigmoid(logits.detach()).float().cpu().numpy()
        target = labels.detach().float().cpu().numpy()
        self.labels.append(target.reshape(-1))
        self.scores.append(probs.reshape(-1))
        batch_size = int(target.size)
        self.count += batch_size
        if loss is not None:
            self.loss_sum += float(loss.detach().cpu()) * batch_size

    def compute(self, threshold: float = 0.5) -> dict[str, float]:
        if self.count == 0:
            return {}
        labels = np.concatenate(self.labels, axis=0)
        scores = np.concatenate(self.scores, axis=0)
        result = binary_metrics(labels, scores, threshold=threshold)
        result["loss"] = self.loss_sum / max(self.count, 1)
        result["count"] = float(self.count)
        return result
