# 03. Gaussian Mixture Model (GMM)

**Category:** Semi-Supervised Probabilistic Density Anomaly Detection

## Core Concept
A Gaussian Mixture Model represents legitimate transactions as a weighted mixture of $K$ multivariate Gaussian distributions fit via Expectation–Maximization (EM). Each new transaction is scored by its **negative log-likelihood** $-\log p(x)$: observations far from the learned covariance structure of normal traffic receive high anomaly scores.

On `creditcard.csv`, GMM directly exploits the massive variance and covariance shift between normal and fraudulent transactions (`V17` std `0.75` vs. `6.97`, `V14` std `0.90` vs. `4.28`). Because raw features are heavily leptokurtic, a normal-score transform (`QuantileTransformer`) makes GMM far more accurate.

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Directly models joint covariance & multi-modal normal clusters | Assumes Gaussian components; sensitive to heavy tails without preprocessing |
| Provides calibrated probabilistic log-density scores | Full covariance estimation can overfit if `n_components` is too large |
| Fast inference and easy to use as a meta-feature for supervised models | Does not use fraud labels to sharpen decision boundaries |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `n_components` | Number of Gaussian clusters | `3`–`8` (select via BIC or validation PR-AUC) |
| `covariance_type` | Covariance matrix structure | `"full"` (captures cross-feature correlations) |
| `reg_covar` | Diagonal regularization for stability | `1e-5` |
| `max_iter` | Maximum EM iterations | `200` |
| `random_state` | Reproducibility seed | `42` |

## Executable Python Code

```python
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

# 1. Load & deduplicate
df = pd.read_csv("data/creditcard.csv").drop_duplicates().reset_index(drop=True)
df["LogAmount"] = np.log1p(df["Amount"])
df["HourSin"] = np.sin(2 * np.pi * (df["Time"] % 86400) / 86400)
df["HourCos"] = np.cos(2 * np.pi * (df["Time"] % 86400) / 86400)
feature_cols = [f"V{i}" for i in range(1, 29)] + ["LogAmount", "HourSin", "HourCos"]

X_train, X_temp, y_train, y_temp = train_test_split(
    df[feature_cols], df["Class"], test_size=0.4, stratify=df["Class"], random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 2. Transform heavy-tailed features to approximately Gaussian (fit on normal train only)
qt = QuantileTransformer(output_distribution="normal", subsample=50_000, random_state=42)
X_train_norm = qt.fit_transform(X_train[y_train == 0])
X_val_t = qt.transform(X_val)
X_test_t = qt.transform(X_test)

# 3. Fit GMM on normal transactions
gmm = GaussianMixture(
    n_components=5,
    covariance_type="full",
    reg_covar=1e-5,
    max_iter=200,
    random_state=42,
)
gmm.fit(X_train_norm)

# 4. Anomaly score = negative log-likelihood
val_scores = -gmm.score_samples(X_val_t)
test_scores = -gmm.score_samples(X_test_t)

prec, rec, thr = precision_recall_curve(y_val, val_scores)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_scores >= thr[np.argmax(f1)]).astype(int)

print(f"Test PR-AUC : {average_precision_score(y_test, test_scores):.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_scores):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `QuantileTransformer(normal)` + 5-component full-covariance GMM trained strictly on normal `Class == 0` rows; Val-tuned F1 threshold evaluated on `56,746` test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **6 / 10 (Best Semi-Sup)** | `0.6943` | `0.9640` | `0.8242` | `0.8621` | `0.7895` | `75 / 12 / 20` | `25.42` |

![Gaussian Mixture Model Evaluation](../assets/charts/algorithms/03_GaussianMixtureModel.png)

- **Runaway Semi-Supervised Winner:** Achieves `0.6943` PR-AUC and **`0.8242` F1**—outperforming Balanced RF (`0.8132`) and Focal-Loss MLP (`0.8182`) on F1 while using **zero fraud labels** during training.
- **Clean Alert Purity:** Panel A shows `75/95` frauds caught (`78.95%` recall) with only `12` false positives (`86.21%` precision) across `56,651` legitimate test transactions.
- **Why It Excels Here:** `QuantileTransformer(normal)` tames heavy tails (`V28`, `V23`, `Amount`) so full-covariance Gaussian clusters sharply penalize fraud's broken PCA orthogonality.

