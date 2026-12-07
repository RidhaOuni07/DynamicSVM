import os
import tempfile
import numpy as np
import pandas as pd
import certifi

from dynamicsvm.benchmarks.uci import (
    enhance_features_by_eda,
    fetch_uci_dataset,
    prepare_uci_dataset,
)
from run_uci_benchmarks import (
    MODEL_NAMES,
    REPRESENTATIONS,
    STREAMING_MODEL_NAMES,
    benchmark_dataset,
    _plot_results,
    _generate_markdown_summary,
)


class _UCIDataset:
    def __init__(self, features, targets, name):
        self.data = type(
            "DatasetData",
            (),
            {"features": features, "targets": targets},
        )()
        self.metadata = {"name": name}


def test_uci_fetch_uses_certifi_without_overriding_user_ca(monkeypatch):
    import ucimlrepo

    calls = []

    def fake_fetch(**kwargs):
        import os

        calls.append((kwargs, os.environ.get("SSL_CERT_FILE")))
        return "dataset"

    monkeypatch.setattr(ucimlrepo, "fetch_ucirepo", fake_fetch)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    assert fetch_uci_dataset(53) == "dataset"
    assert calls[-1] == ({"id": 53}, certifi.where())

    monkeypatch.setenv("SSL_CERT_FILE", "custom-ca-bundle.pem")
    assert fetch_uci_dataset(17) == "dataset"
    assert calls[-1] == ({"id": 17}, "custom-ca-bundle.pem")


def test_uci_preparation_encodes_features_and_keeps_training_inliers_only():
    dataset = _UCIDataset(
        pd.DataFrame(
            {
                "measurement": [1.0, 1.2, np.nan, 0.9, 1.1, 5.0, 5.2, 4.8, 5.1, 5.3],
                "kind": ["a", "a", "b", "a", "b", "c", "c", "d", "c", "d"],
            }
        ),
        pd.DataFrame({"Class": [2] * 5 + [4] * 5}),
        "Breast Cancer Test",
    )

    prepared = prepare_uci_dataset(dataset, dataset_id=17, random_state=4)

    assert prepared.dataset_name == "Breast Cancer Test"
    assert prepared.target_column == "Class"
    assert prepared.inlier_label == "2"
    assert prepared.X_train.shape[0] == 3
    assert prepared.X_train.shape[1] > 1
    assert np.isfinite(prepared.X_train).all()
    assert set(np.unique(prepared.y_validation)) == {-1, 1}
    assert set(np.unique(prepared.y_test)) == {-1, 1}


def test_student_performance_uses_passing_grade_as_the_inlier():
    dataset = _UCIDataset(
        pd.DataFrame({"study_time": np.arange(10, dtype=float)}),
        pd.DataFrame({"G1": [8] * 10, "G2": [9] * 10, "G3": [8, 9, 9, 9, 10, 10, 11, 12, 13, 14]}),
        "Student Performance Test",
    )

    prepared = prepare_uci_dataset(dataset, dataset_id=320, random_state=2)

    assert prepared.target_column == "G3"
    assert prepared.inlier_label == "pass"
    assert len(prepared.X_train) == 3


def test_wine_dataset_preparation():
    dataset = _UCIDataset(
        pd.DataFrame({
            "alcohol": [13.2, 13.1, 13.5, 13.8, 12.0, 12.2, 12.5, 12.1, 11.5, 11.8],
            "ash": [2.4, 2.3, 2.5, 2.6, 2.1, 2.2, 2.0, 2.2, 2.0, 2.1],
        }),
        pd.DataFrame({"class": [1] * 6 + [2] * 4}),
        "Wine",
    )
    prepared = prepare_uci_dataset(dataset, dataset_id=109, random_state=42)
    assert prepared.target_column == "class"
    assert prepared.inlier_label == "1"
    assert len(prepared.X_train) == 3


def test_uci_benchmark_runs_all_variants_with_and_without_the_encoder():
    rng = np.random.RandomState(7)
    normal = rng.normal(size=(20, 2))
    anomaly = rng.normal(loc=4.0, size=(10, 2))
    dataset = _UCIDataset(
        pd.DataFrame(np.vstack((normal, anomaly)), columns=["x", "y"]),
        pd.DataFrame({"Class": [2] * len(normal) + [4] * len(anomaly)}),
        "Small benchmark fixture",
    )
    prepared = prepare_uci_dataset(dataset, dataset_id=17, random_state=5)

    result = benchmark_dataset(prepared, random_state=5, include_streaming=True)

    assert set(result["results"]) == set(REPRESENTATIONS)
    for representation in REPRESENTATIONS:
        assert set(result["results"][representation]) == set(MODEL_NAMES)
        for model_name, metrics in result["results"][representation].items():
            assert 0.0 <= metrics["roc_auc"] <= 1.0
            assert 0.0 <= metrics["pr_auc"] <= 1.0
            assert 0.0 <= metrics["f1_score"] <= 1.0
            assert metrics["total_fit_time_ms"] >= metrics["fit_time_ms"]
            assert metrics["predict_time_us_per_sample"] >= 0.0
            assert 0.0 <= metrics["support_vector_ratio"] <= 1.0
            if model_name in STREAMING_MODEL_NAMES:
                assert "mean_update_us" in metrics
                assert metrics["mean_update_us"] >= 0.0
                assert "streaming_roc_auc" in metrics

    for encoder, representations in (
        ("pca", {"with_pca", "with_eda_pca"}),
        ("autoencoder", {"with_autoencoder", "with_eda_autoencoder"}),
    ):
        encoder_result = benchmark_dataset(
            prepared,
            random_state=5,
            include_streaming=False,
            encoder=encoder,
        )
        assert set(encoder_result["results"]) == {
            "without_pca",
            "with_eda_enhanced_features",
            *representations,
        }
        for representation in representations:
            assert (
                encoder_result["results"][representation]["OCSVM"][
                    "encoder_fit_time_ms"
                ]
                >= 0.0
            )


def test_enhance_features_by_eda_reduces_skewness():
    rng = np.random.RandomState(42)
    # Exponential distribution (highly right-skewed)
    X_train_skewed = rng.exponential(scale=2.0, size=(50, 4))
    X_val_skewed = rng.exponential(scale=2.0, size=(20, 4))
    X_test_skewed = rng.exponential(scale=2.0, size=(20, 4))

    X_tr_enh, X_val_enh, X_test_enh = enhance_features_by_eda(
        X_train_skewed,
        X_val_skewed,
        X_test_skewed,
        skewness_threshold=0.5,
    )

    assert X_tr_enh.shape == X_train_skewed.shape
    assert X_val_enh.shape == X_val_skewed.shape
    assert X_test_enh.shape == X_test_skewed.shape

    # Training skewness should be significantly reduced towards symmetry
    m2 = np.mean((X_tr_enh - np.mean(X_tr_enh, axis=0)) ** 2, axis=0)
    m3 = np.mean((X_tr_enh - np.mean(X_tr_enh, axis=0)) ** 3, axis=0)
    skew_after = np.abs(m3 / (m2 ** 1.5))

    m2_orig = np.mean((X_train_skewed - np.mean(X_train_skewed, axis=0)) ** 2, axis=0)
    m3_orig = np.mean((X_train_skewed - np.mean(X_train_skewed, axis=0)) ** 3, axis=0)
    skew_orig = np.abs(m3_orig / (m2_orig ** 1.5))

    assert np.mean(skew_after) < np.mean(skew_orig)
    assert np.allclose(np.mean(X_tr_enh, axis=0), 0.0, atol=1e-10)
    assert np.allclose(np.std(X_tr_enh, axis=0), 1.0, atol=1e-10)


def test_plot_and_markdown_summary_generation():
    rng = np.random.RandomState(42)
    normal = rng.normal(size=(20, 2))
    anomaly = rng.normal(loc=4.0, size=(10, 2))
    dataset = _UCIDataset(
        pd.DataFrame(np.vstack((normal, anomaly)), columns=["x", "y"]),
        pd.DataFrame({"Class": [2] * len(normal) + [4] * len(anomaly)}),
        "Small Plot Fixture",
    )
    prepared = prepare_uci_dataset(dataset, dataset_id=17, random_state=42)
    benchmark_res = {
        "datasets": {
            "17": benchmark_dataset(prepared, random_state=42, include_streaming=True)
        }
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        figures_dir = os.path.join(tmp_dir, "figures")
        _plot_results(benchmark_res, figures_dir)
        assert os.path.exists(os.path.join(figures_dir, "roc_auc_pca_eda.png"))
        assert os.path.exists(os.path.join(figures_dir, "pr_auc_autoencoder_eda.png"))
        assert os.path.exists(os.path.join(figures_dir, "balanced_accuracy_eda.png"))
        assert os.path.exists(os.path.join(figures_dir, "f1_score_pca_raw.png"))
        assert os.path.exists(os.path.join(figures_dir, "sv_sparsity_autoencoder_eda.png"))
        assert os.path.exists(os.path.join(figures_dir, "latency_vs_performance_pca_eda.png"))
        assert os.path.exists(os.path.join(figures_dir, "streaming_latency_distribution.png"))
        assert os.path.exists(
            os.path.join(figures_dir, "patch_streaming_progression_raw.png")
        )
        assert os.path.exists(
            os.path.join(
                figures_dir,
                "patch_streaming_progression_eda.png",
            )
        )

        summary_path = os.path.join(tmp_dir, "summary.md")
        _generate_markdown_summary(benchmark_res, summary_path)
        assert os.path.exists(summary_path)
        with open(summary_path, "r", encoding="utf-8") as f:
            content = f.read()
            assert "Small Plot Fixture" in content
            assert "3-Patch Streaming Ingestion Comparison" in content
            assert "PCA (EDA)" in content
            assert "Autoencoder (EDA)" in content
