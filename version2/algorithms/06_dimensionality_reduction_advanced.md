# Advanced Pipelines: Dimensionality Reduction (PCA, t-SNE, UMAP) + Top Classifiers

This document explains the three required dimensionality reduction techniques (**PCA**, **t-SNE**, and **UMAP**), their theoretical properties on `creditcard.csv`, how to prevent train/test leakage (especially for non-parametric t-SNE), and how they are paired with the top-performing classifiers identified in the 30-model benchmark.

---

## 1. Principal Component Analysis (PCA)

### Mathematical Formulation
PCA projects centered, standardized data $X \in \mathbb{R}^{N \times 30}$ onto the top $k$ orthogonal eigenvectors $W_k \in \mathbb{R}^{30 \times k}$ of the empirical covariance matrix $\Sigma = \frac{1}{N} X^\top X$:

$$Z_{\text{PCA}} = X W_k$$

### Critical Dataset-Specific Insight
In `creditcard.csv`, features `V1`–`V28` are **already** principal components of the underlying bank features. Applying PCA again across all 30 standardized features (`Time`, `V1`–`V28`, `Amount`) tests whether **low-rank linear compression** ($k = 10$ components vs. 30 features) preserves fraud signal. Because fraud often manifests in specific mid- or lower-variance directions (e.g., `V14`, `V17`, `V12`, `V10`), discarding lower-variance linear components via PCA can degrade PR-AUC unless enough components are retained—a crucial empirical finding contrasting textbook intuition.

---

## 2. t-SNE (t-Distributed Stochastic Neighbor Embedding)

### Mathematical Formulation
Introduced by van der Maaten & Hinton (2008), t-SNE converts pairwise Euclidean distances in high-dimensional space into symmetric conditional probabilities $p_{ij}$ (Gaussian kernel with perplexity-calibrated bandwidth $\sigma_i$) and maps points to low-dimensional coordinates $z_i \in \mathbb{R}^2$ using a heavy-tailed Student-$t$ distribution ($df=1$):

$$q_{ij} = \frac{(1 + \|z_i - z_j\|^2)^{-1}}{\sum_{k \neq l} (1 + \|z_k - z_l\|^2)^{-1}}, \qquad \mathcal{L}_{\text{t-SNE}} = \text{KL}(P \| Q) = \sum_{i \neq j} p_{ij} \log \frac{p_{ij}}{q_{ij}}$$

### Handling t-SNE Without Train/Test Leakage (Parametric Out-of-Sample Projection)
Standard Barnes-Hut t-SNE is **transductive**: it optimizes coordinates jointly for a fixed sample and lacks a `.transform(X_test)` method. Embedding train and test together leaks test distribution geometry into training!

To maintain strict scientific rigor:
1. Draw a stratified **anchor subset** exclusively from `X_train` (including **100% of training fraud transactions** + a representative sample of legitimate training transactions, e.g., 12,000 total).
2. Run `TSNE(n_components=2, perplexity=30, init="pca")` on the training anchor subset to obtain $Z_{\text{anchor}}$.
3. Train a **parametric out-of-sample encoder** (`MLPRegressor` neural projection network) exclusively on $(X_{\text{anchor}} \rightarrow Z_{\text{anchor}})$, following the *Parametric t-SNE* principle.
4. Project the entire `X_train` and unseen `X_test` through the frozen parametric encoder before training and evaluating downstream classifiers.

---

## 3. UMAP (Uniform Manifold Approximation and Projection)

### Mathematical Formulation
Introduced by McInnes et al. (2018), UMAP models the data manifold as a fuzzy simplicial set (weighted $k$-NN graph) and minimizes fuzzy set cross-entropy between high-dimensional edge weights $v_{ij}$ and low-dimensional edge weights $w_{ij} = (1 + a\|z_i - z_j\|_2^{2b})^{-1}$:

$$\mathcal{L}_{\text{UMAP}} = \sum_{e \in E} \left[ v_e \log\frac{v_e}{w_e} + (1 - v_e)\log\frac{1 - v_e}{1 - w_e} \right]$$

### Advantages Over t-SNE for Anomaly Detection
- Preserves both **local cluster structure** and **global topological geometry** better than t-SNE.
- Supports **native out-of-sample projection** (`.transform(X_test)`) onto arbitrary target dimensions (e.g., $k=10$ for downstream classification and $k=2$ for visualization).
- Scales to larger sample sizes substantially faster than Barnes-Hut t-SNE.

---

## 4. Runnable Python Implementation

```python
import time
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
import umap


def build_stratified_anchor(X_train, y_train, n_legit=10000, random_state=42):
    """Keep ALL training fraud points plus a stratified random sample of legitimate points."""
    rng = np.random.default_rng(random_state)
    fraud_idx = np.where(y_train == 1)[0]
    legit_idx = np.where(y_train == 0)[0]
    sampled_legit = rng.choice(legit_idx, size=min(n_legit, len(legit_idx)), replace=False)
    anchor_idx = np.concatenate([fraud_idx, sampled_legit])
    rng.shuffle(anchor_idx)
    return X_train[anchor_idx], y_train[anchor_idx]


def fit_transform_pca(X_train, X_test, n_components=10, random_state=42):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)
    pca = PCA(n_components=n_components, random_state=random_state)
    return pca.fit_transform(X_tr_s), pca.transform(X_te_s), pca


def fit_transform_parametric_tsne(X_train, y_train, X_test, n_components=2, n_legit_anchor=10000, random_state=42):
    """Leakage-free Parametric t-SNE: fit t-SNE on train anchor, learn MLP encoder, transform full train/test."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    X_anchor, _ = build_stratified_anchor(X_tr_s, y_train, n_legit=n_legit_anchor, random_state=random_state)
    tsne = TSNE(
        n_components=n_components,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )
    Z_anchor = tsne.fit_transform(X_anchor)

    # Out-of-sample parametric encoder trained solely on training anchor pairs
    encoder = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        max_iter=60,
        early_stopping=True,
        random_state=random_state,
    )
    encoder.fit(X_anchor, Z_anchor)
    return encoder.predict(X_tr_s), encoder.predict(X_te_s), encoder


def fit_transform_umap(X_train, y_train, X_test, n_components=10, n_legit_anchor=15000, random_state=42):
    """Fit UMAP manifold on stratified training anchor (all train frauds + legit sample), then transform full splits."""
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_train)
    X_te_s = scaler.transform(X_test)

    X_anchor, _ = build_stratified_anchor(X_tr_s, y_train, n_legit=n_legit_anchor, random_state=random_state)
    reducer = umap.UMAP(
        n_components=n_components,
        n_neighbors=15,
        min_dist=0.1,
        metric="euclidean",
        random_state=random_state,
    )
    reducer.fit(X_anchor)
    return reducer.transform(X_tr_s), reducer.transform(X_te_s), reducer
```
