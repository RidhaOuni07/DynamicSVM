"""
Visualization utilities for SVM decision boundaries, margins, and support vectors.
"""

from dynamicsvm.visualization.plots import plot_decision_boundary
from dynamicsvm.visualization.eda import (
    compute_feature_statistics,
    plot_feature_skewness_bar,
    plot_scaling_comparison,
    plot_inlier_anomaly_separation_boxplots,
    plot_correlation_matrix_heatmap,
)

__all__ = [
    "plot_decision_boundary",
    "compute_feature_statistics",
    "plot_feature_skewness_bar",
    "plot_scaling_comparison",
    "plot_inlier_anomaly_separation_boxplots",
    "plot_correlation_matrix_heatmap",
]
