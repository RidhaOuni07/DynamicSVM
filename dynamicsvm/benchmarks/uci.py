"""UCI dataset loading and preparation for one-class benchmarks."""

from dataclasses import dataclass
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


UCI_DATASET_IDS = (53, 45, 17, 320, 109, 52, 42)

_PREFERRED_TARGETS = {
    45: ("num",),
    17: ("diagnosis", "class",),
    53: ("class",),
    320: ("g3",),
    109: ("class",),
    52: ("class",),
    42: ("type", "class",),
}


@dataclass
class PreparedUCIDataset:
    """Leakage-safe one-class train, validation, and test splits."""

    dataset_id: int
    dataset_name: str
    target_column: str
    inlier_label: str
    feature_names: List[str]
    X_train: np.ndarray
    X_validation: np.ndarray
    y_validation: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    X_raw: Optional[np.ndarray] = None
    X_train_enhanced: Optional[np.ndarray] = None
    X_validation_enhanced: Optional[np.ndarray] = None
    X_test_enhanced: Optional[np.ndarray] = None


def enhance_features_by_eda(
    X_train: np.ndarray,
    X_validation: np.ndarray,
    X_test: np.ndarray,
    skewness_threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply EDA-informed feature transformations to mitigate skewness and heavy tails.

    Fits Yeo-Johnson power transformations strictly on the training inliers,
    reducing distribution skewness towards symmetry, and applies the fitted
    parameters to validation and test data to enhance kernel separation and
    covariance conditioning.
    """
    from scipy.stats import yeojohnson

    X_train_arr = np.asarray(X_train, dtype=float)
    X_val_arr = np.asarray(X_validation, dtype=float)
    X_test_arr = np.asarray(X_test, dtype=float)

    X_tr_out = X_train_arr.copy()
    X_val_out = X_val_arr.copy()
    X_test_out = X_test_arr.copy()

    n_features = X_train_arr.shape[1]
    for j in range(n_features):
        col_tr = X_train_arr[:, j]
        n_unique = len(np.unique(col_tr[np.isfinite(col_tr)]))
        std_val = np.nanstd(col_tr)

        # Only transform continuous / non-binary features with variance
        if n_unique > 2 and std_val > 1e-6:
            mean_val = np.nanmean(col_tr)
            centered = col_tr - mean_val
            m2 = np.nanmean(centered ** 2)
            m3 = np.nanmean(centered ** 3)
            skew = m3 / (m2 ** 1.5) if m2 > 1e-12 else 0.0

            if abs(skew) >= skewness_threshold:
                try:
                    clean_col_tr = np.where(np.isfinite(col_tr), col_tr, mean_val)
                    _, lmbda = yeojohnson(clean_col_tr)

                    clean_val = np.where(np.isfinite(X_val_arr[:, j]), X_val_arr[:, j], mean_val)
                    clean_test = np.where(np.isfinite(X_test_arr[:, j]), X_test_arr[:, j], mean_val)

                    X_tr_out[:, j] = yeojohnson(clean_col_tr, lmbda=lmbda)
                    X_val_out[:, j] = yeojohnson(clean_val, lmbda=lmbda)
                    X_test_out[:, j] = yeojohnson(clean_test, lmbda=lmbda)
                except Exception:
                    pass

    # Standardize based on transformed train stats
    means = np.nanmean(X_tr_out, axis=0)
    stds = np.nanstd(X_tr_out, axis=0)
    stds[stds == 0.0] = 1.0

    X_tr_out = (X_tr_out - means) / stds
    X_val_out = (X_val_out - means) / stds
    X_test_out = (X_test_out - means) / stds

    return X_tr_out, X_val_out, X_test_out


def fetch_uci_dataset(dataset_id: int) -> Any:
    """Fetch one UCI repository using the optional ``ucimlrepo`` dependency."""
    try:
        import certifi
        from ucimlrepo import fetch_ucirepo
    except ImportError as exc:
        raise ImportError(
            "UCI benchmarks require the optional dependencies; install with "
            '`pip install -e ".[benchmark]"`.'
        ) from exc

    # ucimlrepo uses certifi for its metadata request, but pandas' subsequent
    # CSV download uses urllib's default CA paths. Point that request at the
    # same verified CA bundle unless the caller configured one explicitly.
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    return fetch_ucirepo(id=dataset_id)


def _target_column(dataset_id: int, targets: Any) -> str:
    columns = list(targets.columns)
    if not columns:
        raise ValueError(f"UCI dataset {dataset_id} has no target columns.")

    column_lookup = {str(column).casefold(): column for column in columns}
    for preferred in _PREFERRED_TARGETS.get(dataset_id, ()):
        if preferred in column_lookup:
            return column_lookup[preferred]
    if dataset_id == 320:
        raise ValueError("UCI dataset 320 must provide its final-grade target G3.")
    return columns[0]


def _stratified_indices(
    labels: np.ndarray,
    inlier_label: str,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.RandomState(random_state)
    inlier_indices = np.flatnonzero(labels == inlier_label)
    anomaly_indices = np.flatnonzero(labels != inlier_label)
    if len(inlier_indices) < 3 or len(anomaly_indices) < 2:
        raise ValueError(
            "One-class benchmarking requires at least three inliers and "
            "two anomalies after label preparation."
        )

    rng.shuffle(inlier_indices)
    n_train = max(1, int(0.6 * len(inlier_indices)))
    n_validation = max(1, int(0.2 * len(inlier_indices)))
    if n_train + n_validation >= len(inlier_indices):
        n_train = len(inlier_indices) - 2
        n_validation = 1
    train_indices = inlier_indices[:n_train]
    validation_inliers = inlier_indices[n_train:n_train + n_validation]
    test_inliers = inlier_indices[n_train + n_validation:]

    rng.shuffle(anomaly_indices)
    n_validation_anomalies = max(1, len(anomaly_indices) // 2)
    validation_anomalies = anomaly_indices[:n_validation_anomalies]
    test_anomalies = anomaly_indices[n_validation_anomalies:]
    return (
        train_indices,
        validation_inliers,
        validation_anomalies,
        test_inliers,
        test_anomalies,
    )


def _impute_and_scale(
    features: np.ndarray,
    train_indices: np.ndarray,
) -> np.ndarray:
    train_values = features[train_indices]
    with np.errstate(all="ignore"):
        medians = np.nanmedian(
            np.where(np.isfinite(train_values), train_values, np.nan),
            axis=0,
        )
    medians[~np.isfinite(medians)] = 0.0
    clean = np.where(np.isfinite(features), features, medians)
    means = np.mean(clean[train_indices], axis=0)
    scales = np.std(clean[train_indices], axis=0)
    scales[scales == 0.0] = 1.0
    return (clean - means) / scales


def prepare_uci_dataset(
    dataset: Any,
    dataset_id: int,
    random_state: int = 42,
) -> PreparedUCIDataset:
    """Prepare a UCI dataset as an inlier-only training problem.

    The majority target class is treated as normal by default. For the heart
    disease dataset, target 0 is healthy; for Student Performance, G3 >= 10 is
    passing and is treated as normal. Features are one-hot encoded, imputed,
    and scaled using the training inliers only.
    """
    import pandas as pd

    features = getattr(getattr(dataset, "data", None), "features", None)
    targets = getattr(getattr(dataset, "data", None), "targets", None)
    if features is None or targets is None:
        raise ValueError(f"UCI dataset {dataset_id} is missing features or targets.")

    target_column = _target_column(dataset_id, targets)
    target_values = targets[target_column]
    valid_target = target_values.notna().to_numpy()
    feature_frame = features.loc[valid_target].copy()
    target_values = target_values.loc[valid_target]

    if dataset_id == 45:
        numeric_targets = pd.to_numeric(target_values, errors="coerce")
        valid = numeric_targets.notna().to_numpy()
        feature_frame = feature_frame.loc[valid]
        target_values = numeric_targets.loc[valid]
        labels = np.where(target_values.to_numpy() == 0, "healthy", "disease")
    elif dataset_id == 320:
        numeric_targets = pd.to_numeric(target_values, errors="coerce")
        valid = numeric_targets.notna().to_numpy()
        feature_frame = feature_frame.loc[valid]
        target_values = numeric_targets.loc[valid]
        labels = np.where(target_values.to_numpy() >= 10, "pass", "fail")
    else:
        labels = target_values.astype(str).to_numpy()

    if len(labels) != len(feature_frame):
        raise ValueError(f"UCI dataset {dataset_id} has inconsistent feature and target rows.")

    if dataset_id in (45, 320):
        inlier_label = "healthy" if dataset_id == 45 else "pass"
    else:
        label_counts: Dict[str, int] = {}
        for label in labels:
            label_counts[str(label)] = label_counts.get(str(label), 0) + 1
        inlier_label = min(
            label_counts,
            key=lambda label: (-label_counts[label], label),
        )

    encoded = pd.get_dummies(feature_frame, dummy_na=True, dtype=float)
    encoded = encoded.apply(pd.to_numeric, errors="coerce").astype(float)
    feature_values = encoded.to_numpy(dtype=float)

    (
        train_indices,
        validation_inliers,
        validation_anomalies,
        test_inliers,
        test_anomalies,
    ) = _stratified_indices(labels, inlier_label, random_state)
    feature_values_raw = feature_values.copy()
    feature_values = _impute_and_scale(feature_values, train_indices)

    validation_indices = np.concatenate(
        (validation_inliers, validation_anomalies)
    )
    test_indices = np.concatenate((test_inliers, test_anomalies))
    y_validation = np.concatenate(
        (
            np.ones(len(validation_inliers), dtype=int),
            -np.ones(len(validation_anomalies), dtype=int),
        )
    )
    y_test = np.concatenate(
        (
            np.ones(len(test_inliers), dtype=int),
            -np.ones(len(test_anomalies), dtype=int),
        )
    )
    rng = np.random.RandomState(random_state)
    validation_order = rng.permutation(len(validation_indices))
    test_order = rng.permutation(len(test_indices))
    validation_indices = validation_indices[validation_order]
    test_indices = test_indices[test_order]
    y_validation = y_validation[validation_order]
    y_test = y_test[test_order]

    metadata = getattr(dataset, "metadata", None)
    if isinstance(metadata, dict):
        dataset_name = str(metadata.get("name") or f"UCI dataset {dataset_id}")
    else:
        dataset_name = str(
            getattr(metadata, "name", None) or f"UCI dataset {dataset_id}"
        )

    X_train_base = feature_values[train_indices]
    X_val_base = feature_values[validation_indices]
    X_test_base = feature_values[test_indices]

    X_train_enh, X_val_enh, X_test_enh = enhance_features_by_eda(
        X_train_base,
        X_val_base,
        X_test_base,
        skewness_threshold=0.5,
    )

    return PreparedUCIDataset(
        dataset_id=dataset_id,
        dataset_name=dataset_name,
        target_column=str(target_column),
        inlier_label=inlier_label,
        feature_names=[str(column) for column in encoded.columns],
        X_train=X_train_base,
        X_validation=X_val_base,
        y_validation=y_validation,
        X_test=X_test_base,
        y_test=y_test,
        X_raw=feature_values_raw[train_indices],
        X_train_enhanced=X_train_enh,
        X_validation_enhanced=X_val_enh,
        X_test_enhanced=X_test_enh,
    )
