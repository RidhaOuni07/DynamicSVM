# Benchmark Report: Standard OCSVM vs. COSVM vs. ICOSVM vs. IDCOSVM

### Performance, Matrix Dynamics, Multi-Distribution Evaluation, and Streaming Analysis

This report benchmarks four one-class Support Vector Machine paradigms in `DynamicSVM`:
- **Standard OCSVM (`COSVM`, $\eta=1.0$)**: Baseline one-class anomaly detector in standard kernel space ($G=K$).
- **COSVM (`Covariance-guided One-Class SVM`)**: Batch model weighting anisotropic variance via primal metric $M = \eta I + (1-\eta)\Sigma$ ($\eta \in (0, 1]$).
- **ICOSVM (`Incremental COSVM`)**: Streaming model with warm-started exact dual updates and sample buffer management.
- **IDCOSVM (`Incremental-Decremental COSVM`)**: Streaming model supporting online addition (`learn_one`), decremental unlearning (`unlearn_one`), and active buffer pruning policies.

---

### Executive Summary & High-Level Comparison

| Metric / Dimension | Standard OCSVM (`COSVM`, `eta=1.0`) | Batch COSVM (`eta<1`) | Incremental COSVM (`ICOSVM`) | Incremental/Decremental COSVM (`IDCOSVM`) |
| :--- | :--- | :--- | :--- | :--- |
| **Learning Paradigm** | Unsupervised / One-Class Anomaly Detection | Unsupervised / One-Class Anomaly Detection | Streaming One-Class with Online Updates | Streaming One-Class with Online Updates & Unlearning |
| **Geometry Metric** | Standard kernel space ($K$, equivalent to $\eta=1$) | Covariance Metric ($M = \eta I + (1-\eta)\Sigma$) | Covariance Metric over Sliding Window | Covariance Metric over Sliding/Bounded Memory |
| **Dual Gram Matrix** | $G=K$ | $G = K B^{-1} = K (\eta I + \frac{1-\eta}{N}HK)^{-1}$ | $G = K (\eta I + \frac{1-\eta}{N}HK)^{-1}$ | $G = K (\eta I + \frac{1-\eta}{N}HK)^{-1}$ updated iteratively |
| **Complexity per Batch Fit** | $O(N^3)$ worst case (dual QP) | $O(N^3)$ (geometry solve + dual QP) | $O(N^3)$ initial batch fit | $O(N^3)$ initial batch fit |
| **Incremental Update Step** | Full re-fit ($O(N^3)$ worst case) | Full re-fit from scratch ($O(N^3)$) | Warm-started re-solve / sensitivity step | Warm-started constrained re-solve ($O(N^3)$ worst case, fast in practice) |
| **Decremental Unlearning** | Re-train without sample | Re-train without sample | Full buffer re-solve after removal | Warm-started exact dual re-solve ($O(N^3)$ worst case, fast active-set recovery) |
| **Low-Variance Anomaly Detection**| Isotropic baseline; no covariance guidance | Covariance guidance can emphasize low-variance directions | Real-time adaptive boundary along principal axes | Real-time adaptive boundary with memory retention |
| **KKT Optimality Guarantee** | Relative KKT gap checked by one-class solver | Relative KKT gap $< 10^{-5}$ guaranteed | Relative KKT gap $< 10^{-5}$ maintained | Relative KKT gap $< 10^{-5}$ maintained per update |

---

### 1. Batch Execution Time & Computational Scaling

We benchmarked the batch fitting latency across increasing training set sizes $N \in [50, 500]$ in a 10-dimensional space ($D=10$).

![Batch Scaling Time](benchmark_figures/fig1_batch_scaling_time.png)

#### Benchmark Data: Batch Fit Time (ms)
| Sample Size ($N$) | Standard OCSVM (`eta=1.0`) | COSVM (`eta=0.4`) | ICOSVM (`eta=0.4`) | IDCOSVM (`eta=0.4`) |
| :---: | :---: | :---: | :---: | :---: |
| **50** | 23.88 ms | 22.80 ms | 24.42 ms | 26.07 ms |
| **100** | 84.08 ms | 81.45 ms | 79.54 ms | 77.19 ms |
| **175** | 358.38 ms | 326.63 ms | 342.30 ms | 329.14 ms |
| **250** | 595.30 ms | 617.91 ms | 616.99 ms | 635.92 ms |
| **350** | 1,571.80 ms | 1,453.32 ms | 1,470.13 ms | 1,409.53 ms |
| **500** | 3,803.51 ms | 3,841.35 ms | 3,798.57 ms | 3,807.76 ms |

#### Key Takeaways:
- All four one-class models use the same dual optimization family; measured fit times are similar at larger sample sizes. Timing varies between runs and is not a complexity guarantee.
- **COSVM**, **ICOSVM**, and **IDCOSVM** with $\eta<1$ additionally form the covariance geometry $B = \eta I + \frac{1-\eta}{N}HK$; at $\eta=1$, the standard baseline reduces to the ordinary kernel geometry $G=K$.

---

### 2. Matrix Decomposition and Condition Dynamics

The covariance adjustment in COSVM, ICOSVM, and IDCOSVM requires forming the centered Mahalanobis Gram structure:
$$B = \eta I + \frac{1-\eta}{N} H K, \quad A = K B = \eta K + \frac{1-\eta}{N} K H K$$
where $H = I - \frac{1}{N}\mathbf{1}\mathbf{1}^T$.

![Matrix Decomposition](benchmark_figures/fig2_matrix_decomposition.png)

![Matrix Condition Numbers](benchmark_figures/fig3_matrix_condition_numbers.png)

#### Benchmark Data: Matrix Operations Breakdown & Condition Numbers
| Sample Size ($N$) | Kernel Gram $K$ (ms) | Geometry $G = K B^{-1}$ (ms) | Condition $\kappa(K)$ | Condition $\kappa(G)$ ($\eta=0.4$) |
| :---: | :---: | :---: | :---: | :---: |
| **50** | 0.08 ms | 0.56 ms | $5.31 \times 10^3$ | $4.89 \times 10^3$ |
| **100** | 0.31 ms | 1.42 ms | $2.00 \times 10^4$ | $1.85 \times 10^4$ |
| **175** | 0.57 ms | 2.47 ms | $1.43 \times 10^5$ | $1.32 \times 10^5$ |
| **250** | 1.02 ms | 3.56 ms | $3.98 \times 10^5$ | $3.68 \times 10^5$ |
| **350** | 1.86 ms | 6.82 ms | $1.22 \times 10^6$ | $1.14 \times 10^6$ |
| **500** | 3.05 ms | 14.40 ms | $4.25 \times 10^6$ | $3.97 \times 10^6$ |

#### Key Takeaways:
- Computing the covariance-guided dual Gram matrix $G$ adds minimal overhead compared to the raw kernel Gram computation.
- For this dataset and $\eta=0.4$, $\kappa(G)$ is roughly **7–10% lower** than $\kappa(K)$ across the tested sizes.

---

### 3. Incremental Learning & Decremental Unlearning Dynamics

In continuous streaming scenarios, both ICOSVM and IDCOSVM utilize warm-started dual re-solves starting from the preceding feasible $\boldsymbol{\alpha}_{t-1}$.

![Incremental Latency](benchmark_figures/fig4_incremental_latency.png)

![Decremental Unlearning Latency](benchmark_figures/fig5_decremental_unlearning.png)

#### Incremental Step Performance ($N_{init} = 20 \to N = 100$):
- **ICOSVM & IDCOSVM (`learn_one`)**: Reuses previous dual solutions and matrix structures, achieving warm-start convergence significantly faster than cold-started batch optimization.
- **COSVM (Cold Batch Re-fit)**: Re-runs the full quadratic solver from a default uniform point, incurring higher latency at each step.
- **Standard OCSVM re-fit (`eta=1.0`)**: Requires full retraining on the accumulated sliding window.

#### Decremental Unlearning Performance (`forget_one` / `unlearn_one`):
- When a sample is removed (e.g., data privacy compliance, concept drift purge), IDCOSVM and ICOSVM update the active buffer and recover dual optimality from the warm-started sub-vector $\boldsymbol{\alpha}_{\setminus i}$.

---

### 4. Anomaly Detection & Anisotropy Ratio Sensitivity

For each anisotropy ratio, eta is selected by ROC-AUC on a validation split of held-out normal and anomaly samples, using candidates $\{1.0, 0.8, 0.6, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01\}$. The selected eta is shared by COSVM, ICOSVM, and IDCOSVM; final metrics below are measured on a separate held-out test split. Ties select the larger eta. The standard OCSVM remains fixed at $\eta=1.0$.

![ROC-AUC vs Anisotropy](benchmark_figures/fig6_anisotropy_roc_auc.png)

![Balanced Accuracy vs Anisotropy](benchmark_figures/fig7_balanced_accuracy.png)

#### Benchmark Data: Performance vs Anisotropy Ratio ($\sigma_1 / \sigma_2$)
| Variance Ratio ($\sigma_1/\sigma_2$) | Selected eta | Standard OCSVM ROC-AUC | COSVM ROC-AUC | ICOSVM ROC-AUC | IDCOSVM ROC-AUC | Standard OCSVM Bal. Acc | COSVM Bal. Acc | ICOSVM Bal. Acc | IDCOSVM Bal. Acc |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1.0** (Isotropic) | 1.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 94.74% | 94.74% | 94.74% | 94.74% |
| **2.0** | 1.00 | 0.9987 | 0.9987 | 0.9987 | 0.9987 | 90.79% | 90.79% | 90.79% | 90.79% |
| **4.0** | 1.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 92.11% | 92.11% | 92.11% | 92.11% |
| **8.0** | 1.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 92.11% | 92.11% | 92.11% | 92.11% |
| **16.0** | 0.01 | 0.9947 | 1.0000 | 1.0000 | 1.0000 | 96.05% | 96.05% | 96.05% | 96.05% |
| **32.0** | 0.01 | 0.9697 | 1.0000 | 1.0000 | 1.0000 | 94.74% | 93.42% | 93.42% | 93.42% |

---

### 5. Multi-Distribution Evaluation across 7 Geometrical Distributions

We evaluated the standard one-class SVM baseline (`COSVM` with `eta=1.0`), COSVM, ICOSVM, and IDCOSVM across seven geometrical distributions exhibiting non-linear manifolds, multimodal clustering, multi-axial anisotropy, and wave dynamics. For each distribution, eta is selected from the same positive candidate grid by validation ROC-AUC and shared across COSVM, ICOSVM, and IDCOSVM; reported metrics use a separate test split. Ties select the larger eta.
1. **Two Moons (Inlier Envelope)**: Non-linear manifold where both moons form the target distribution with uniformly scattered background anomalies.
2. **Moons Per Class (Upper vs Lower Moon)**: The upper moon is the target class; the lower moon is held out as an out-of-distribution anomaly.
3. **Concentric Circles Distribution**: Non-linear radial structure with outer and inner rings surrounded by outlier points.
4. **Anisotropic Normal Distribution**: Elongated Gaussian distribution with high variance along the principal axis and anomalies placed along the orthogonal minor axis.
5. **Gaussian Mixture Distribution**: Multimodal distribution consisting of 3 distinct bivariate Gaussian clusters with anomalies in between-cluster voids and exterior space.
6. **Two-Arm Spiral Distribution**: Intertwined non-linear Archimedean spiral arms with outliers in inter-spiral gaps.
7. **Sinusoidal Wave Ribbon Distribution**: Non-linear periodic sinusoidal ribbon with outliers scattered above and below the wave envelope.

![Decision Boundaries Grid](benchmark_figures/fig8_decision_boundaries_comparison.png)

![Distribution Performance Bar Chart](benchmark_figures/fig10_distribution_performance_bars.png)

#### Standalone Distribution Demonstration Gallery:
For detailed visualization with the one-class acceptance boundary $f(x)=0$, accepted-region shading, and highlighted support vectors:

| Distribution | Standard OCSVM (`eta=1.0`) | COSVM | ICOSVM | IDCOSVM |
| :--- | :---: | :---: | :---: | :---: |
| **Two Moons (Inliers)** | ![Standard OCSVM Moon](benchmark_figures/demo_moon_svm.png) | ![Demo Moon COSVM](benchmark_figures/demo_moon_cosvm.png) | ![Demo Moon ICOSVM](benchmark_figures/demo_moon_icosvm.png) | ![Demo Moon IDCOSVM](benchmark_figures/demo_moon_idcosvm.png) |
| **Moons Per Class** | ![Standard OCSVM Moon Classes](benchmark_figures/demo_moon_classes_svm.png) | ![Demo Moon Classes COSVM](benchmark_figures/demo_moon_classes_cosvm.png) | ![Demo Moon Classes ICOSVM](benchmark_figures/demo_moon_classes_icosvm.png) | ![Demo Moon Classes IDCOSVM](benchmark_figures/demo_moon_classes_idcosvm.png) |
| **Concentric Circles** | ![Standard OCSVM Circle](benchmark_figures/demo_circle_svm.png) | ![Demo Circle COSVM](benchmark_figures/demo_circle_cosvm.png) | ![Demo Circle ICOSVM](benchmark_figures/demo_circle_icosvm.png) | ![Demo Circle IDCOSVM](benchmark_figures/demo_circle_idcosvm.png) |
| **Anisotropic Normal** | ![Standard OCSVM Normal](benchmark_figures/demo_normal_svm.png) | ![Demo Normal COSVM](benchmark_figures/demo_normal_cosvm.png) | ![Demo Normal ICOSVM](benchmark_figures/demo_normal_icosvm.png) | ![Demo Normal IDCOSVM](benchmark_figures/demo_normal_idcosvm.png) |
| **Gaussian Mixture (3-Cluster)** | ![Standard OCSVM GMM](benchmark_figures/demo_gaussian_mixture_svm.png) | ![Demo GMM COSVM](benchmark_figures/demo_gaussian_mixture_cosvm.png) | ![Demo GMM ICOSVM](benchmark_figures/demo_gaussian_mixture_icosvm.png) | ![Demo GMM IDCOSVM](benchmark_figures/demo_gaussian_mixture_idcosvm.png) |
| **Two-Arm Spiral Manifold** | ![Standard OCSVM Spiral](benchmark_figures/demo_spiral_svm.png) | ![Demo Spiral COSVM](benchmark_figures/demo_spiral_cosvm.png) | ![Demo Spiral ICOSVM](benchmark_figures/demo_spiral_icosvm.png) | ![Demo Spiral IDCOSVM](benchmark_figures/demo_spiral_idcosvm.png) |
| **Sinusoidal Wave Ribbon** | ![Standard OCSVM Wave](benchmark_figures/demo_sinusoidal_svm.png) | ![Demo Wave COSVM](benchmark_figures/demo_sinusoidal_cosvm.png) | ![Demo Wave ICOSVM](benchmark_figures/demo_sinusoidal_icosvm.png) | ![Demo Wave IDCOSVM](benchmark_figures/demo_sinusoidal_idcosvm.png) |

#### Benchmark Data: Multi-Distribution Comparison Table
| Dataset / Distribution | Model | Eta | ROC-AUC | Balanced Accuracy | Support Vectors | Support Vector Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Two Moons (Inliers)** | **Standard OCSVM** | 1.00 | 0.8463 | 85.56% | 20 | 13.3% |
| | COSVM | 0.01 | 0.8500 | 87.22% | 19 | 12.7% |
| | ICOSVM | 0.01 | 0.8500 | 87.22% | 19 | 12.7% |
| | IDCOSVM | 0.01 | 0.8500 | 87.22% | 19 | 12.7% |
| **Moons Per Class** | **Standard OCSVM** | 1.00 | 0.8926 | 50.00% | 17 | 11.3% |
| | COSVM | 0.01 | 0.9204 | 50.00% | 18 | 12.0% |
| | ICOSVM | 0.01 | 0.9204 | 50.00% | 18 | 12.0% |
| | IDCOSVM | 0.01 | 0.9204 | 50.00% | 18 | 12.0% |
| **Concentric Circles** | **Standard OCSVM** | 1.00 | 0.8333 | 86.67% | 23 | 15.3% |
| | COSVM | 1.00 | 0.8333 | 86.67% | 23 | 15.3% |
| | ICOSVM | 1.00 | 0.8333 | 86.67% | 23 | 15.3% |
| | IDCOSVM | 1.00 | 0.8333 | 86.67% | 23 | 15.3% |
| **Anisotropic Normal** | **Standard OCSVM** | 1.00 | 0.9985 | 92.11% | 19 | 12.7% |
| | COSVM | 1.00 | 0.9985 | 92.11% | 19 | 12.7% |
| | ICOSVM | 1.00 | 0.9985 | 92.11% | 19 | 12.7% |
| | IDCOSVM | 1.00 | 0.9985 | 92.11% | 19 | 12.7% |
| **Gaussian Mixture (3-Cluster)** | **Standard OCSVM** | 1.00 | 0.9926 | 88.33% | 20 | 13.3% |
| | COSVM | 0.05 | 0.9926 | 88.33% | 21 | 14.0% |
| | ICOSVM | 0.05 | 0.9926 | 88.33% | 21 | 14.0% |
| | IDCOSVM | 0.05 | 0.9926 | 88.33% | 21 | 14.0% |
| **Two-Arm Spiral Manifold** | **Standard OCSVM** | 1.00 | 0.8481 | 75.00% | 53 | 35.3% |
| | COSVM | 0.01 | 0.8500 | 75.00% | 51 | 34.0% |
| | ICOSVM | 0.01 | 0.8500 | 75.00% | 51 | 34.0% |
| | IDCOSVM | 0.01 | 0.8500 | 75.00% | 51 | 34.0% |
| **Sinusoidal Wave Ribbon** | **Standard OCSVM** | 1.00 | 1.0000 | 93.33% | 23 | 15.3% |
| | COSVM | 1.00 | 1.0000 | 93.33% | 23 | 15.3% |
| | ICOSVM | 1.00 | 1.0000 | 93.33% | 23 | 15.3% |
| | IDCOSVM | 1.00 | 1.0000 | 93.33% | 23 | 15.3% |

#### Observations across Distributions:
- **Selected eta varies by data**: Validation selected eta values of 0.01 (Two Moons, Moons Per Class, Spiral), 1.00 (Circles, Anisotropic Normal, Sinusoidal), and 0.05 (Gaussian Mixture). Several datasets prefer the standard geometry at eta=1.
- **Moons Per Class**: With the upper moon as target, eta=0.01 improves held-out ROC-AUC from 0.8926 to 0.9204; balanced accuracy remains 50.00%, so ranking improves but the default threshold does not separate the two groups.
- **Two Moons (Inliers)**: Eta=0.01 yields 87.22% held-out balanced accuracy, compared with 85.56% for the standard eta=1 baseline.
- **Concentric Circles, Anisotropic Normal, Sinusoidal Wave**: Validation selects eta=1.00, so these comparisons reduce to the standard one-class kernel geometry.
- **Gaussian Mixture and Spiral**: Eta selection produces only small held-out changes versus the eta=1 baseline (same ROC-AUC for Gaussian Mixture; 0.8500 vs. 0.8481 for Spiral).
- **Batch vs Online Equivalence**: With the same selected eta and training data, batch COSVM, ICOSVM, and IDCOSVM produce matching metrics and support-vector counts in these runs.

---
### Summary & Recommendations

1. **For a Standard One-Class Baseline**: Use **`COSVM` with `eta=1.0`**, which is the ordinary one-class SVM.
2. **For Static Anisotropic Anomaly Detection**: **`COSVM` with `eta<1.0`** adds covariance guidance for low-variance directions.
3. **For Incremental Stream Processing**: **`ICOSVM`** provides warm-started updates and sensitivity-based dual tracking.
4. **For Streaming & Unlearning with Memory Pruning**: **`IDCOSVM`** offers exact warm-started updates (`learn_one`), decremental unlearning (`forget_one`), active set tracking, and flexible buffer pruning policies (`fifo`, `non_sv_first`, `error_first`, `mahalanobis`).
