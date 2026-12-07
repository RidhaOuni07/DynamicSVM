"""Evaluation helpers for one-class anomaly detectors."""

import time
from typing import Any, Dict

import numpy as np

from dynamicsvm.utils.metrics import average_precision_score, binary_precision_recall


class AnomalyBenchmarkEvaluator:
    """Evaluate a one-class model on normal and anomalous test samples."""

    @staticmethod
    def evaluate(
        model: Any,
        X_train_normal: np.ndarray,
        X_test_normal: np.ndarray,
        X_test_anomalies: np.ndarray,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        model.fit(X_train_normal)
        fit_time_ms = (time.perf_counter() - start) * 1000.0

        pred_normal = model.predict(X_test_normal)
        target_detection_rate = float(np.mean(pred_normal == 1))
        pred_anomalies = model.predict(X_test_anomalies)
        anomaly_detection_rate = float(np.mean(pred_anomalies == -1))
        y_true_anomalies = np.concatenate([
            np.zeros(len(X_test_normal), dtype=int),
            np.ones(len(X_test_anomalies), dtype=int),
        ])
        y_pred_anomalies = np.concatenate([
            pred_normal == -1,
            pred_anomalies == -1,
        ]).astype(int)
        anomaly_scores = np.concatenate([
            -model.decision_function(X_test_normal),
            -model.decision_function(X_test_anomalies),
        ])
        anomaly_precision, anomaly_recall = binary_precision_recall(
            y_true_anomalies, y_pred_anomalies
        )
        support_vectors = getattr(model, "support_vectors_", None)
        n_support_vectors = len(support_vectors) if support_vectors is not None else 0

        return {
            "target_detection_rate": target_detection_rate,
            "anomaly_detection_rate": anomaly_detection_rate,
            "balanced_accuracy": 0.5
            * (target_detection_rate + anomaly_detection_rate),
            "anomaly_precision": anomaly_precision,
            "anomaly_recall": anomaly_recall,
            "pr_auc": average_precision_score(y_true_anomalies, anomaly_scores),
            "fit_time_ms": fit_time_ms,
            "n_support_vectors": n_support_vectors,
        }
