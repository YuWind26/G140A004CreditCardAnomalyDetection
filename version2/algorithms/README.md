# Credit Card Anomaly Detection — Algorithm Documentation & Code Index

This directory contains the mathematical foundations, domain-specific design rationale, and runnable Python implementations for all **30 basic algorithm variations** and the **advanced dimensionality-reduction pipelines (PCA, t-SNE, UMAP)** evaluated on `creditcard.csv`.

## 1. Dataset Profile (`creditcard.csv`)

| Property | Value |
| :--- | :--- |
| Total Transactions | 284,807 |
| Features | 30 numerical (`Time`, `V1`–`V28`, `Amount`) |
| Target (`Class`) | Binary (`0` = Legitimate: 284,315; `1` = Fraud: 492) |
| Fraud Prevalence | **0.1727%** (Imbalance ratio ≈ **577.9 : 1**) |
| Missing Values | 0 |
| Exact Duplicate Rows | 1,081 (deduplicated prior to splitting to prevent train/test leakage) |
| Time Span | 172,792 seconds (~48 hours across two days) |

> **Key Domain Observation:** Features `V1`–`V28` are already the output of an anonymized Principal Component Analysis (PCA) transformation performed by the dataset publisher (ULB Machine Learning Group). Only `Time` and `Amount` remain in raw units and exhibit heavy skew/outliers, requiring `RobustScaler` rather than standard z-score scaling.

---

## 2. Experimental Matrix

### Part A — 30 Basic Algorithm Variations (`10 Models × 3 Sampling Regimes`)

Each of the 10 base algorithms is trained and evaluated under three regimes:
1. **Original (Imbalanced)** — Unmodified training distribution (0.17% fraud).
2. **SMOTE** — Synthetic Minority Over-sampling Technique applied strictly to `X_train`.
3. **ADASYN** — Adaptive Synthetic Sampling applied strictly to `X_train`.

| # | Algorithm | Paradigm | Documentation File |
| :-: | :--- | :--- | :--- |
| 1 | Logistic Regression | Linear Probabilistic | [02_linear_and_probabilistic.md](02_linear_and_probabilistic.md) |
| 2 | Gaussian Naive Bayes | Generative Probabilistic | [02_linear_and_probabilistic.md](02_linear_and_probabilistic.md) |
| 3 | Decision Tree (CART) | Non-linear Single Tree | [03_tree_and_bagging_ensembles.md](03_tree_and_bagging_ensembles.md) |
| 4 | Random Forest | Bagging Ensemble | [03_tree_and_bagging_ensembles.md](03_tree_and_bagging_ensembles.md) |
| 5 | Extra Trees | Randomized Bagging Ensemble | [03_tree_and_bagging_ensembles.md](03_tree_and_bagging_ensembles.md) |
| 6 | AdaBoost | Classical Adaptive Boosting | [04_boosting_ensembles.md](04_boosting_ensembles.md) |
| 7 | XGBoost | Regularized Histogram GBDT | [04_boosting_ensembles.md](04_boosting_ensembles.md) |
| 8 | LightGBM | Leaf-wise Histogram GBDT | [04_boosting_ensembles.md](04_boosting_ensembles.md) |
| 9 | CatBoost | Symmetric-Tree GBDT | [04_boosting_ensembles.md](04_boosting_ensembles.md) |
| 10 | Multi-Layer Perceptron (MLP) | Feedforward Neural Network | [05_neural_network_mlp.md](05_neural_network_mlp.md) |

### Part B — Advanced Dimensionality Reduction Pipelines

Three dimensionality reduction methods (**PCA**, **t-SNE**, and **UMAP**) are paired with the **top-performing algorithms** selected from Part A based on PR-AUC and F1-Score:

- **PCA** (Linear projection: 10 components + 2D visualization)
- **t-SNE** (Non-linear local neighborhood embedding: 2D manifold with parametric out-of-sample projection via MLP regressor to preserve strict train/test separation)
- **UMAP** (Riemannian manifold approximation: 10 components + 2D visualization with native out-of-sample `.transform()`)

See [06_dimensionality_reduction_advanced.md](06_dimensionality_reduction_advanced.md).

---

## 3. Leakage-Free Evaluation Protocol

A common failure mode in fraud detection benchmarks is applying SMOTE/ADASYN or feature scaling *before* splitting into train and test sets, which leaks synthetic neighbors of test-set frauds into training and artificially inflates F1/Recall to ~0.99+.

Our protocol strictly enforces:
1. **Deduplication** (`drop_duplicates()`) prior to splitting so identical transactions never straddle train and test.
2. **Stratified 80 / 20 Train-Test Split** (`random_state=42`) preserving exact fraud prevalence in the unseen holdout set.
3. **Fit-on-Train Preprocessing**: `RobustScaler` is fitted exclusively on `X_train` (`Time` and `Amount`) and applied to `X_test`.
4. **Train-Only Resampling**: `SMOTE` and `ADASYN` operate exclusively on `(X_train, y_train)`. The holdout test set `(X_test, y_test)` is **never** resampled.

---

## 4. Evaluation Metrics for Extreme Imbalance

Accuracy is meaningless at 0.17% fraud (a trivial all-zero classifier achieves **99.83% accuracy**). We evaluate every variation on:

- **PR-AUC (Average Precision)**: Primary ranking metric under severe class imbalance; sensitive to false positives among high-scoring alerts.
- **ROC-AUC**: Overall separability across all decision thresholds.
- **F1-Score**: Harmonic mean of Precision and Recall at default threshold ($0.50$).
- **Precision**: Fraction of flagged alerts that are true fraud (controls customer friction & analyst fatigue).
- **Recall (Sensitivity)**: Fraction of actual fraud caught (controls direct financial loss).
- **Matthews Correlation Coefficient (MCC)**: Balanced correlation coefficient invariant to class-ratio skew.
- **Training & Inference Latency**: Practical feasibility for real-time payment scoring.
