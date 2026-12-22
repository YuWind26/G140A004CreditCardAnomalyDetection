# 09. Balanced Random Forest

**Category:** Supervised Bagged Tree Ensemble (Imbalanced Classification)

## Core Concept
A Balanced Random Forest (`imbalanced-learn`) builds an ensemble of decision trees where **each bootstrap sample randomly undersamples the majority (`Class == 0`) class to match the minority (`Class == 1`) count** before growing the tree. Unlike a single undersampled dataset that discards most normal transactions, bagging across hundreds of trees exposes the ensemble to a wide portion of normal behavior while keeping every tree balanced.

*(If you want zero extra dependencies beyond `scikit-learn`, `RandomForestClassifier(class_weight="balanced_subsample")` is a strong built-in alternative.)*

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| High recall on minority fraud cases; resistant to extreme feature outliers | Raw predicted probabilities are strongly upward-biased (require threshold tuning/calibration) |
| Very low variance and harder to overfit than deep boosting trees | Slightly lower peak PR-AUC than tuned LightGBM/XGBoost/CatBoost |
| Fast training per tree because each balanced bootstrap is small | Large ensembles consume more RAM and have slower inference than GBDTs |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `n_estimators` | Number of balanced trees | `300`–`500` (more trees cover more majority samples) |
| `max_depth` | Caps tree depth to reduce noise | `12`–`16` (or `None` with `min_samples_leaf`) |
| `min_samples_leaf` | Minimum samples per leaf | `3`–`5` |
| `max_features` | Features tested per split | `"sqrt"` |
| `sampling_strategy` | Target minority-to-majority ratio per tree | `"all"` (1:1 balanced) or `0.1` (1:10 for better precision) |

## Executable Python Code

```python
# Requires: pip install imbalanced-learn
# (Built-in fallback: sklearn.ensemble.RandomForestClassifier(class_weight="balanced_subsample"))
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# 1. Load & deduplicate
df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
df["LogAmount"] = np.log1p(df["Amount"])
df["IsMicroAmt"] = (df["Amount"] <= 1.0).astype(int)
df["HourSin"] = np.sin(2 * np.pi * (df["Time"] % 86400) / 86400)
df["HourCos"] = np.cos(2 * np.pi * (df["Time"] % 86400) / 86400)

feature_cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "LogAmount", "IsMicroAmt", "HourSin", "HourCos"]
X, y = df[feature_cols], df["Class"]

# 2. Stratified 60 / 20 / 20 split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 3. Train Balanced Random Forest
model = BalancedRandomForestClassifier(
    n_estimators=400,
    max_depth=14,
    min_samples_leaf=3,
    max_features="sqrt",
    sampling_strategy=0.1,  # 1:10 fraud:normal per tree preserves higher precision than 1:1
    replacement=True,
    bootstrap=False,
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train)

# 4. Tune threshold on validation set, evaluate on test set
val_probs = model.predict_proba(X_val)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

prec, rec, thr = precision_recall_curve(y_val, val_probs)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_probs >= thr[np.argmax(f1)]).astype(int)

print(f"Test PR-AUC : {average_precision_score(y_test, test_probs):.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_probs):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```
