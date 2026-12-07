import numpy as np

from dynamicsvm.benchmarks import (
    AnomalyBenchmarkEvaluator,
    make_anisotropic_anomaly_dataset,
    make_benchmark_circles,
    make_benchmark_moons,
)
from dynamicsvm.models.cosvm import COSVM
from dynamicsvm.utils.metrics import average_precision_score, binary_precision_recall


def test_oneclass_dataset_generators_return_expected_shapes():
    train, normal, anomalies = make_anisotropic_anomaly_dataset(
        n_normal=40,
        n_anomalies=8,
        dimension=3,
        random_state=4,
    )
    assert train.shape == (40, 3)
    assert normal.shape == (20, 3)
    assert anomalies.shape == (8, 3)

    moons, moon_labels = make_benchmark_moons(n_samples=30, random_state=4)
    circles, circle_labels = make_benchmark_circles(n_samples=30, random_state=4)
    assert moons.shape == circles.shape == (30, 2)
    assert set(np.unique(moon_labels)) == set(np.unique(circle_labels)) == {-1.0, 1.0}


def test_anomaly_benchmark_evaluator_accepts_cosvm():
    rng = np.random.RandomState(4)
    X_train = rng.normal(size=(40, 2))
    X_test_normal = rng.normal(size=(12, 2))
    X_test_anomalies = rng.normal(loc=5.0, size=(8, 2))

    result = AnomalyBenchmarkEvaluator.evaluate(
        COSVM(nu=0.1, eta=0.5, kernel="rbf", gamma=0.5),
        X_train,
        X_test_normal,
        X_test_anomalies,
    )

    assert 0.0 <= result["balanced_accuracy"] <= 1.0
    assert 0.0 <= result["pr_auc"] <= 1.0
    assert 0.0 <= result["anomaly_precision"] <= 1.0
    assert 0.0 <= result["anomaly_recall"] <= 1.0
    assert result["fit_time_ms"] >= 0.0
    assert result["n_support_vectors"] > 0


def test_anomaly_metrics_use_one_as_the_positive_label():
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0, 1, 1, 0])
    y_score = np.array([0.1, 0.9, 0.8, 0.2])

    precision, recall = binary_precision_recall(y_true, y_pred)
    assert precision == 0.5
    assert recall == 0.5
    assert np.isclose(average_precision_score(y_true, y_score), 5.0 / 6.0)
