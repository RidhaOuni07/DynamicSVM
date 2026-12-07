"""
Exploratory Data Analysis (EDA) and feature distribution diagnostics for DynamicSVM.
Computes skewness, kurtosis, scaling profiles, and produces diagnostic visualization plots.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import matplotlib.pyplot as plt


def compute_feature_statistics(
    X: np.ndarray,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, np.ndarray]:
    """
    Compute comprehensive univariate statistics per feature:
    mean, std, median, IQR, min, max, skewness (Fisher-Pearson), and excess kurtosis.
    
    Parameters
    ----------
    X : np.ndarray of shape (n_samples, n_features)
        Feature matrix.
    feature_names : list of str, optional
        Names of the features.
        
    Returns
    -------
    dict of str to np.ndarray
        Dictionary containing statistical metrics per feature.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {X_arr.shape}")

    n_samples, n_features = X_arr.shape
    if feature_names is None:
        feature_names = [f"Feature {i+1}" for i in range(n_features)]

    means = np.nanmean(X_arr, axis=0)
    stds = np.nanstd(X_arr, axis=0)
    medians = np.nanmedian(X_arr, axis=0)
    q25 = np.nanpercentile(X_arr, 25, axis=0)
    q75 = np.nanpercentile(X_arr, 75, axis=0)
    iqr = q75 - q25
    mins = np.nanmin(X_arr, axis=0)
    maxs = np.nanmax(X_arr, axis=0)

    # Central moments for Skewness and Kurtosis
    # Centered: X - mean
    centered = X_arr - means
    m2 = np.nanmean(centered ** 2, axis=0)
    m3 = np.nanmean(centered ** 3, axis=0)
    m4 = np.nanmean(centered ** 4, axis=0)

    # Standardized moments (Fisher-Pearson skewness g1 and excess kurtosis g2)
    # Guard against zero variance
    valid_std = np.where(stds > 1e-12, stds, 1.0)
    skewness = np.where(stds > 1e-12, m3 / (valid_std ** 3), 0.0)
    kurtosis = np.where(stds > 1e-12, (m4 / (valid_std ** 4)) - 3.0, 0.0)

    return {
        "feature_names": np.array(feature_names),
        "mean": means,
        "std": stds,
        "median": medians,
        "iqr": iqr,
        "min": mins,
        "max": maxs,
        "skewness": skewness,
        "kurtosis": kurtosis,
    }


def plot_feature_skewness_bar(
    stats: Dict[str, np.ndarray],
    title: str = "Feature Skewness Distribution",
    top_k: int = 20,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot horizontal bar chart of feature skewness sorted by absolute magnitude.
    Highlights symmetric (|skew| < 0.5), moderate (0.5 <= |skew| <= 1.0), and severe (|skew| > 1.0) skewness.
    """
    names = stats["feature_names"]
    skews = stats["skewness"]

    # Sort by absolute skewness
    abs_skews = np.abs(skews)
    sorted_idx = np.argsort(abs_skews)[::-1][:top_k]
    
    # Reverse so top feature is at the top of bar chart
    sorted_idx = sorted_idx[::-1]
    plot_names = [names[i] for i in sorted_idx]
    plot_skews = skews[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(5, int(0.28 * len(plot_names)))))

    # Color code by severity
    colors = []
    for s in plot_skews:
        if abs(s) > 1.0:
            colors.append("#d9534f")  # Red for highly skewed
        elif abs(s) >= 0.5:
            colors.append("#f0ad4e")  # Orange for moderately skewed
        else:
            colors.append("#5cb85c")  # Green for approximate symmetry

    bars = ax.barh(range(len(plot_names)), plot_skews, color=colors, alpha=0.85, edgecolor="black", linewidth=0.8)
    ax.set_yticks(range(len(plot_names)))
    ax.set_yticklabels(plot_names, fontsize=9)
    ax.axvline(0, color="black", linestyle="-", linewidth=1.0)
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(-0.5, color="gray", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axvline(1.0, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axvline(-1.0, color="red", linestyle=":", linewidth=1.0, alpha=0.7)

    # Annotate bars with values
    for bar in bars:
        val = bar.get_width()
        offset = 0.05 if val >= 0 else -0.05
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, bar.get_y() + bar.get_height() / 2, f"{val:+.2f}", va="center", ha=ha, fontsize=8, fontweight="bold")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Fisher-Pearson Skewness ($g_1$)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6, axis="x")

    # Legend for skewness categories
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#5cb85c", edgecolor="black", label="Symmetric (|g1| < 0.5)"),
        Patch(facecolor="#f0ad4e", edgecolor="black", label="Moderate (0.5 ≤ |g1| ≤ 1.0)"),
        Patch(facecolor="#d9534f", edgecolor="black", label="Severe (|g1| > 1.0)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right", fontsize=8, framealpha=0.9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_scaling_comparison(
    X_raw: np.ndarray,
    X_scaled: np.ndarray,
    feature_names: List[str],
    selected_indices: Optional[List[int]] = None,
    dataset_name: str = "Dataset",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot side-by-side distribution overlays (histograms + KDE approximation)
    for raw features versus standardized (z-score) features.
    """
    if selected_indices is None:
        # Select up to 4 features (first 4 or diverse variance)
        selected_indices = list(range(min(4, X_raw.shape[1])))

    n_feats = len(selected_indices)
    fig, axes = plt.subplots(n_feats, 2, figsize=(11, 2.5 * n_feats))
    if n_feats == 1:
        axes = np.array([axes])

    for row_idx, f_idx in enumerate(selected_indices):
        f_name = feature_names[f_idx]
        raw_vals = X_raw[:, f_idx]
        scaled_vals = X_scaled[:, f_idx]

        # Raw plot
        ax_raw = axes[row_idx, 0]
        ax_raw.hist(raw_vals, bins=25, density=True, color="#337ab7", alpha=0.6, edgecolor="black")
        ax_raw.set_title(f"Raw: {f_name} (μ={np.mean(raw_vals):.1f}, σ={np.std(raw_vals):.1f})", fontsize=10, fontweight="bold")
        ax_raw.set_ylabel("Density", fontsize=9)
        ax_raw.grid(True, linestyle=":", alpha=0.5)

        # Standardized plot
        ax_scaled = axes[row_idx, 1]
        ax_scaled.hist(scaled_vals, bins=25, density=True, color="#5cb85c", alpha=0.6, edgecolor="black")
        ax_scaled.set_title(f"Z-Score Standardized: {f_name} (μ={np.mean(scaled_vals):.1e}, σ={np.std(scaled_vals):.2f})", fontsize=10, fontweight="bold")
        ax_scaled.grid(True, linestyle=":", alpha=0.5)

    fig.suptitle(f"{dataset_name} — Pre vs. Post Scaling Distributions", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_inlier_anomaly_separation_boxplots(
    X_inliers: np.ndarray,
    X_anomalies: np.ndarray,
    feature_names: List[str],
    top_k: int = 8,
    dataset_name: str = "Dataset",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot boxplots comparing feature value distributions between inliers and anomalies
    for the most discriminative or highest-variance features.
    """
    # Select features with highest mean difference between inliers and anomalies
    mean_inliers = np.mean(X_inliers, axis=0)
    mean_anomalies = np.mean(X_anomalies, axis=0)
    diffs = np.abs(mean_inliers - mean_anomalies)

    selected_idx = np.argsort(diffs)[::-1][:top_k]
    selected_names = [feature_names[i] for i in selected_idx]

    fig, ax = plt.subplots(figsize=(12, 5))
    positions = np.arange(len(selected_names))
    width = 0.35

    inlier_data = [X_inliers[:, i] for i in selected_idx]
    anomaly_data = [X_anomalies[:, i] for i in selected_idx]

    bp1 = ax.boxplot(
        inlier_data,
        positions=positions - width / 2,
        widths=width * 0.85,
        patch_artist=True,
        boxprops=dict(facecolor="#337ab7", alpha=0.7),
        medianprops=dict(color="black", linewidth=1.5),
        showfliers=False,
    )

    bp2 = ax.boxplot(
        anomaly_data,
        positions=positions + width / 2,
        widths=width * 0.85,
        patch_artist=True,
        boxprops=dict(facecolor="#d9534f", alpha=0.7),
        medianprops=dict(color="black", linewidth=1.5),
        showfliers=False,
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(selected_names, rotation=25, ha="right", fontsize=9)
    ax.set_title(f"{dataset_name} — Inlier vs. Anomaly Feature Separability (Standardized Space)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Standardized Value (Z-Score)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6, axis="y")

    from matplotlib.patches import Patch
    ax.legend(
        [Patch(facecolor="#337ab7", alpha=0.7), Patch(facecolor="#d9534f", alpha=0.7)],
        ["Inliers (Normal y=+1)", "Anomalies (Outlier y=-1)"],
        loc="upper right",
        fontsize=9,
        framealpha=0.9,
    )

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig


def plot_correlation_matrix_heatmap(
    X: np.ndarray,
    feature_names: List[str],
    top_k: int = 15,
    title: str = "Feature Correlation Matrix Heatmap",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot correlation matrix heatmap for top features to show collinearity and anisotropic covariance.
    """
    X_arr = np.asarray(X, dtype=float)
    if X_arr.shape[1] > top_k:
        # Pick top_k features with highest variance
        variances = np.nanvar(X_arr, axis=0)
        top_idx = np.argsort(variances)[::-1][:top_k]
        X_sub = X_arr[:, top_idx]
        names_sub = [feature_names[i] for i in top_idx]
    else:
        X_sub = X_arr
        names_sub = feature_names

    corr = np.corrcoef(X_sub, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)

    fig, ax = plt.subplots(figsize=(8, 7))
    cax = ax.matshow(corr, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04, label="Pearson Correlation ($r$)")

    ax.set_xticks(range(len(names_sub)))
    ax.set_yticks(range(len(names_sub)))
    ax.set_xticklabels(names_sub, rotation=45, ha="left", fontsize=8)
    ax.set_yticklabels(names_sub, fontsize=8)

    # Annotate numbers if small matrix
    if len(names_sub) <= 10:
        for i in range(len(names_sub)):
            for j in range(len(names_sub)):
                text = f"{corr[i, j]:.2f}"
                ax.text(j, i, text, ha="center", va="center", color="black" if abs(corr[i, j]) < 0.6 else "white", fontsize=8)

    ax.set_title(title, fontsize=11, fontweight="bold", pad=25)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
