"""
Unit tests for EDA statistics and diagnostic visualization functions.
"""

import os
import numpy as np
import pytest

from dynamicsvm.visualization.eda import (
    compute_feature_statistics,
    plot_feature_skewness_bar,
    plot_scaling_comparison,
    plot_inlier_anomaly_separation_boxplots,
    plot_correlation_matrix_heatmap,
)


def test_compute_feature_statistics_basic():
    rng = np.random.RandomState(42)
    # Symmetric normal distribution
    x_sym = rng.normal(loc=10.0, scale=2.0, size=1000)
    # Positively skewed exponential distribution
    x_skew = rng.exponential(scale=2.0, size=1000)
    # Constant zero-variance feature
    x_const = np.ones(1000) * 5.0

    X = np.column_stack([x_sym, x_skew, x_const])
    stats = compute_feature_statistics(X, ["Symmetric", "Skewed", "Constant"])

    assert len(stats["mean"]) == 3
    assert abs(stats["skewness"][0]) < 0.25  # Normal is approx symmetric
    assert stats["skewness"][1] > 1.0        # Exponential has positive skewness ~ 2.0
    assert stats["skewness"][2] == 0.0       # Constant guarded to 0.0
    assert stats["kurtosis"][2] == 0.0       # Constant guarded to 0.0


def test_eda_plots_generation(tmp_path):
    rng = np.random.RandomState(42)
    X_raw = rng.exponential(scale=3.0, size=(100, 5))
    X_scaled = (X_raw - np.mean(X_raw, axis=0)) / np.std(X_raw, axis=0)
    feature_names = [f"F_{i}" for i in range(5)]

    stats = compute_feature_statistics(X_scaled, feature_names)

    # 1. Skewness Bar Chart
    skew_path = os.path.join(tmp_path, "skewness.png")
    fig1 = plot_feature_skewness_bar(stats, save_path=skew_path)
    assert os.path.exists(skew_path)
    assert fig1 is not None

    # 2. Scaling Comparison
    scale_path = os.path.join(tmp_path, "scaling.png")
    fig2 = plot_scaling_comparison(X_raw, X_scaled, feature_names, save_path=scale_path)
    assert os.path.exists(scale_path)
    assert fig2 is not None

    # 3. Inlier vs Anomaly Separation Boxplots
    X_inliers = X_scaled[:70]
    X_anomalies = X_scaled[70:] + 2.0
    box_path = os.path.join(tmp_path, "boxplots.png")
    fig3 = plot_inlier_anomaly_separation_boxplots(X_inliers, X_anomalies, feature_names, save_path=box_path)
    assert os.path.exists(box_path)
    assert fig3 is not None

    # 4. Correlation Heatmap
    corr_path = os.path.join(tmp_path, "corr.png")
    fig4 = plot_correlation_matrix_heatmap(X_scaled, feature_names, save_path=corr_path)
    assert os.path.exists(corr_path)
    assert fig4 is not None
