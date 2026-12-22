# 04. Local Outlier Factor (LOF)

**Category:** Semi-Supervised Density-Based Anomaly Detection

## Core Concept
Local Outlier Factor compares the **local reachability density** of a transaction to the local densities of its $k$ nearest neighbors. A point with substantially lower density than its neighbors receives a high LOF score. Unlike global distance thresholds, LOF detects **local anomalies** situated near dense clusters of varying sizes (such as daytime vs. overnight transaction regimes or distinct `Amount` tiers).

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Handles clusters of varying densities without global parametric assumptions | $O(N^2)$ neighbor search is slow on all 285k rows; requires subsampling or ANN |
| Strong at finding subtle anomalies near dense legitimate pockets | Sensitive to distance metric, feature scaling, and curse of dimensionality (30+ dims) |
| Requires no fraud labels (`novelty=True` trains on `Class == 0`) | High memory footprint storing the reference neighbor index |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `n_neighbors` | Neighborhood size $k$ | `35`–`50` (balances local sensitivity vs. noise) |
| `novelty` | Enables `.decision_function()` on unseen test data | `True` (fit strictly on `Class == 0`) |
| `metric` | Distance metric | `"manhattan"` or `"euclidean"` (after scaling) |
| `contamination` | Expected anomaly proportion | `0.0017` |
| `n_jobs` | Parallel neighbor queries | `-1` |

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
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler

# 1. Load & deduplicate
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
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

# 2. Scale features (fit on normal train only)
scaler = RobustScaler()
X_train_norm = scaler.fit_transform(X_train[y_train == 0])
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# 3. Subsample normal reference set for practical runtime on 285k rows
rng = np.random.default_rng(42)
ref_idx = rng.choice(len(X_train_norm), size=min(30_000, len(X_train_norm)), replace=False)

lof = LocalOutlierFactor(
    n_neighbors=35,
    novelty=True,
    metric="manhattan",
    contamination=0.0017,
    n_jobs=-1,
)
lof.fit(X_train_norm[ref_idx])

# 4. Higher score = more anomalous
val_scores = -lof.decision_function(X_val_s)
test_scores = -lof.decision_function(X_test_s)

prec, rec, thr = precision_recall_curve(y_val, val_scores)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_scores >= thr[np.argmax(f1)]).astype(int)

print(f"Test PR-AUC : {average_precision_score(y_test, test_scores):.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_scores):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```
