"""
Evaluation metrics for classification and SVM performance.
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np


def accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate classification accuracy."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_t) == 0:
        return 0.0
    return float(np.mean(y_t == y_p))


def average_precision_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Calculate average precision for binary labels, with 1 as the positive class."""
    y_t = np.asarray(y_true)
    scores = np.asarray(y_score, dtype=float)
    if y_t.ndim != 1 or scores.ndim != 1 or len(y_t) != len(scores):
        raise ValueError("y_true and y_score must be one-dimensional and have the same length.")
    if not np.all(np.isin(y_t, [0, 1])):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score must contain only finite values.")
    n_positive = int(np.sum(y_t == 1))
    if len(y_t) == 0 or n_positive == 0:
        return 0.0

    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = y_t[order] == 1
    sorted_scores = scores[order]
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(scores) - 1]
    cumulative_positives = np.cumsum(sorted_labels)[group_ends]
    precision = cumulative_positives / (group_ends + 1)
    recall_increments = np.diff(np.r_[0, cumulative_positives]) / n_positive
    return float(np.sum(precision * recall_increments))


def binary_precision_recall(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Tuple[float, float]:
    """Calculate precision and recall for binary labels, with 1 as positive."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if y_t.ndim != 1 or y_p.ndim != 1 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must be one-dimensional and have the same length.")
    if not np.all(np.isin(y_t, [0, 1])) or not np.all(np.isin(y_p, [0, 1])):
        raise ValueError("y_true and y_pred must contain only binary labels 0 and 1.")

    true_positives = int(np.sum((y_t == 1) & (y_p == 1)))
    predicted_positives = int(np.sum(y_p == 1))
    actual_positives = int(np.sum(y_t == 1))
    precision = true_positives / predicted_positives if predicted_positives else 0.0
    recall = true_positives / actual_positives if actual_positives else 0.0
    return float(precision), float(recall)


def f1_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate F1 score for binary labels, with 1 as the positive class."""
    precision, recall = binary_precision_recall(y_true, y_pred)
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def balanced_accuracy_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate balanced accuracy for binary labels (+1, -1) or (1, 0)."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must have the same length.")
    if len(y_t) == 0:
        return 0.0
    unique_labels = np.unique(y_t)
    if len(unique_labels) == 1:
        return float(np.mean(y_t == y_p))
    recalls = []
    for label in unique_labels:
        mask = (y_t == label)
        recalls.append(np.mean(y_p[mask] == label))
    return float(np.mean(recalls))


def confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute confusion matrix to evaluate classification accuracy."""
    y_t = np.asarray(y_true)
    y_p = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_t, y_p]))
    n_labels = len(labels)
    label_to_idx = {label: i for i, label in enumerate(labels)}

    cm = np.zeros((n_labels, n_labels), dtype=int)
    for t, p in zip(y_t, y_p):
        if t in label_to_idx and p in label_to_idx:
            cm[label_to_idx[t], label_to_idx[p]] += 1
    return cm


def hinge_loss(y_true: np.ndarray, pred_decision: np.ndarray) -> float:
    """
    Compute the average hinge loss: max(0, 1 - y_true * f(x))
    Assumes y_true in {-1, +1}.
    """
    y_t = np.asarray(y_true, dtype=float)
    df = np.asarray(pred_decision, dtype=float)
    losses = np.maximum(0.0, 1.0 - y_t * df)
    return float(np.mean(losses))
