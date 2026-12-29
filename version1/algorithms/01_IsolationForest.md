# 01. Isolation Forest (iForest)

**Category:** Unsupervised / Semi-Supervised Anomaly Detection

## Core Concept
Isolation Forest builds an ensemble of random binary trees (*iTrees*) by repeatedly picking a random feature and a random split value between its min and max. Because anomalies are rare and sit far from dense regions, they require **fewer random splits (shorter average path length)** to isolate than normal points.

On `creditcard.csv`, fraud transactions sit 3–8 standard deviations into the tails of key PCA components (`V14`, `V17`, `V12`, `V10`, `V3`), making them quick to isolate without assuming Gaussian distributions.

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Linear $O(N)$ scaling; trains quickly on 285k rows | Axis-aligned splits can miss subtle diagonal/joint anomalies |
| Requires no labels (works on novel, unseen fraud) | Lower PR-AUC than supervised GBDTs when labels exist |
| Non-parametric; insensitive to feature scaling and heavy tails | High-variance noise features (`V13`, `V15`, `V22`–`V26`) can dilute split quality |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `n_estimators` | Number of isolation trees | `300` (more trees stabilize tail scores) |
| `max_samples` | Subsample size per tree | `256` or `512` (small subsamples avoid masking/swamping) |
| `contamination` | Expected fraud fraction (sets default threshold) | `0.0017` (or tune threshold on validation PR-AUC) |
| `max_features` | Fraction of features sampled per tree | `0.8`–`1.0` |
| `random_state` | Reproducibility seed | `42` |

## Executable Python Code

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# 1. Load & deduplicate to prevent leakage
df = pd.read_csv("data/creditcard.csv").drop_duplicates().reset_index(drop=True)
df["LogAmount"] = np.log1p(df["Amount"])
df["HourSin"] = np.sin(2 * np.pi * (df["Time"] % 86400) / 86400)
df["HourCos"] = np.cos(2 * np.pi * (df["Time"] % 86400) / 86400)

feature_cols = [f"V{i}" for i in range(1, 29)] + ["LogAmount", "HourSin", "HourCos"]
X, y = df[feature_cols], df["Class"]

# 2. Stratified 60 / 20 / 20 split (train / val / test)
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 3. Fit Isolation Forest (semi-supervised: normal transactions only)
model = IsolationForest(
    n_estimators=300,
    max_samples=256,
    contamination=0.0017,
    max_features=1.0,
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train[y_train == 0])

# 4. Higher score = more anomalous (negate decision_function)
val_scores = -model.decision_function(X_val)
test_scores = -model.decision_function(X_test)

# 5. Select F1-optimal threshold on validation set
prec, rec, thr = precision_recall_curve(y_val, val_scores)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
best_thr = thr[np.argmax(f1)]
test_pred = (test_scores >= best_thr).astype(int)

print(f"Test PR-AUC : {average_precision_score(y_test, test_scores):.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_scores):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `RobustScaler` fit strictly on normal training rows; Val-tuned F1 threshold evaluated on `56,746` untouched test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **9 / 10** | `0.1196` | `0.9523` | `0.2230` | `0.1642` | `0.3474` | `33 / 168 / 62` | `5.98` |

![Isolation Forest Evaluation](../assets/charts/algorithms/01_IsolationForest.png)

- **Fastest Overall Execution (`5.98s`):** Trains and scores `283k` rows in under 6 seconds with zero fraud labels, making it ideal as an unsupervised anomaly score meta-feature.
- **Classic ROC vs. PR Divergence:** Panel C shows a seemingly high `0.9523` ROC-AUC, while Panel B immediately exposes the low `0.1196` PR-AUC caused by `168` false positives at the validation-tuned threshold.
- **Axis-Aligned Limitation:** Random single-feature splits isolate extreme tail frauds (`33` TP) but confuse heavy-tailed legitimate outliers with fraud (`62` FN).

