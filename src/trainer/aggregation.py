from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict

import numpy as np
import torch


def classification_summary(
    y_true,
    y_pred,
) -> dict[str, float]:
    # Only local evaluation needs sklearn, not aggregation of client reports.
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    if len(y_true) == 0:
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def build_confusion_matrix(
    y_true,
    y_pred,
    num_classes: int,
) -> np.ndarray:
    """Return a fixed-size confusion matrix, including absent classes."""
    from sklearn.metrics import confusion_matrix

    return confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(num_classes)),
    ).astype(np.int64, copy=False)


def serialize_confusion_matrix(matrix: np.ndarray) -> str:
    """Encode a confusion matrix as a Flower-compatible scalar string."""
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square")
    size = matrix.shape[0]
    values = ",".join(str(int(value)) for value in matrix.ravel())
    return f"{size}|{values}"


def deserialize_confusion_matrix(value: str | bytes) -> np.ndarray:
    """Decode and validate a matrix produced by serialize_confusion_matrix."""
    if isinstance(value, bytes):
        value = value.decode("ascii")

    size_text, separator, values_text = value.partition("|")
    if not separator:
        raise ValueError("Invalid serialized confusion matrix")

    size = int(size_text)
    values = np.fromstring(values_text, sep=",", dtype=np.int64)
    if size <= 0 or values.size != size * size:
        raise ValueError("Invalid serialized confusion matrix dimensions")
    if np.any(values < 0):
        raise ValueError("Confusion matrix counts cannot be negative")
    return values.reshape(size, size)


def classification_summary_from_confusion(
    matrix: np.ndarray,
) -> dict[str, float]:
    """Compute exact global macro metrics from summed client counts."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Confusion matrix must be square")

    total = matrix.sum()
    true_positive = np.diag(matrix)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)

    precision = np.divide(
        true_positive,
        predicted,
        out=np.zeros_like(true_positive),
        where=predicted != 0,
    )
    recall = np.divide(
        true_positive,
        actual,
        out=np.zeros_like(true_positive),
        where=actual != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) != 0,
    )

    return {
        "accuracy": float(true_positive.sum() / total) if total else 0.0,
        "precision": float(precision.mean()),
        "recall": float(recall.mean()),
        "f1": float(f1.mean()),
    }


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


class PatchAggregator(ABC):
    """Aggregates patch predictions into image-level predictions."""

    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.image_probs: dict[int, list[np.ndarray]] = defaultdict(list)
        self.image_labels: dict[int, int] = {}

    def update(self, image_ids, logits, labels):
        if torch.is_tensor(image_ids):
            image_ids = image_ids.cpu().numpy()
        if torch.is_tensor(labels):
            labels = labels.cpu().numpy()
        if torch.is_tensor(logits):
            logits = logits.detach().cpu().numpy()

        probs = _softmax(np.asarray(logits))

        for image_id, prob, label in zip(image_ids, probs, labels):
            self.image_probs[int(image_id)].append(prob)
            self.image_labels[int(image_id)] = int(label)

    @abstractmethod
    def _predict(self, probs: np.ndarray) -> int:
        """Predict image class from an array of patch probabilities."""

    def aggregate(self):
        y_true = []
        y_pred = []

        for image_id in sorted(self.image_labels):
            probs = np.stack(self.image_probs[image_id], axis=0)
            y_true.append(self.image_labels[image_id])
            y_pred.append(self._predict(probs))

        return np.asarray(y_true), np.asarray(y_pred)

    def compute(self) -> dict[str, float]:
        y_true, y_pred = self.aggregate()
        return classification_summary(y_true, y_pred)

    def reset(self):
        self.image_probs.clear()
        self.image_labels.clear()


class MajorityVoteAggregator(PatchAggregator):
    def _predict(self, probs: np.ndarray) -> int:
        votes = np.bincount(
            probs.argmax(axis=1),
            minlength=self.num_classes,
        )
        return int(votes.argmax())


class AverageProbabilityAggregator(PatchAggregator):
    def _predict(self, probs: np.ndarray) -> int:
        return int(probs.mean(axis=0).argmax())


class MaxProbabilityAggregator(PatchAggregator):
    def _predict(self, probs: np.ndarray) -> int:
        most_confident = probs.max(axis=1).argmax()
        return int(probs[most_confident].argmax())


_AGGREGATORS = {
    "majority": MajorityVoteAggregator,
    "majority_vote": MajorityVoteAggregator,
    "vote": MajorityVoteAggregator,
    "average": AverageProbabilityAggregator,
    "average_probability": AverageProbabilityAggregator,
    "mean_probability": AverageProbabilityAggregator,
    "max": MaxProbabilityAggregator,
    "max_probability": MaxProbabilityAggregator,
}


def build_aggregator(method: str, num_classes: int) -> PatchAggregator:
    try:
        return _AGGREGATORS[method.lower()](num_classes)
    except KeyError:
        raise ValueError(f"Unknown aggregation method: {method}") from None
