"""Dataset generators and evaluation tools for COSVM-family experiments."""

from dynamicsvm.benchmarks.datasets import (
    make_anisotropic_anomaly_dataset,
    make_benchmark_moons,
    make_benchmark_circles,
)
from dynamicsvm.benchmarks.evaluator import AnomalyBenchmarkEvaluator
from dynamicsvm.benchmarks.uci import (
    PreparedUCIDataset,
    UCI_DATASET_IDS,
    enhance_features_by_eda,
    fetch_uci_dataset,
    prepare_uci_dataset,
)

__all__ = [
    "make_anisotropic_anomaly_dataset",
    "make_benchmark_moons",
    "make_benchmark_circles",
    "AnomalyBenchmarkEvaluator",
    "PreparedUCIDataset",
    "UCI_DATASET_IDS",
    "enhance_features_by_eda",
    "fetch_uci_dataset",
    "prepare_uci_dataset",
]
