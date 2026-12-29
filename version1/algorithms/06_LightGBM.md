# 06. LightGBM

**Category:** Supervised Gradient Boosted Decision Trees (Imbalanced Classification)

## Core Concept
LightGBM builds decision trees sequentially using **histogram-based splitting** and **leaf-wise tree growth** (expanding the leaf with the highest loss reduction first). Each tree corrects the residual errors of the previous ensemble.

On `creditcard.csv`, LightGBM excels at learning non-linear multi-feature splits across the strongly discriminative PCA components (`V14`, `V17`, `V12`, `V10`, `V4`, `V11`) and the U-shaped `Amount` distribution while training in seconds on 285k rows.

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Top-tier PR-AUC and fastest training speed on tabular datasets | Leaf-wise growth can overfit the `473` unique frauds without regularization |
| Handles heavy-tailed features and non-linearities without scaling | Extreme `scale_pos_weight` (~578) can miscalibrate probabilities |
| Native support for class weighting and PR-AUC early stopping | Requires labeled training data; weaker on completely unseen fraud modes |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `scale_pos_weight` | Upweights positive (fraud) gradients | `10`–`50` (often yields better PR-AUC than raw `578`) |
| `num_leaves` | Maximum leaves per tree (model complexity) | `15`–`31` (smaller values curb overfitting) |
| `min_child_samples` | Minimum rows per leaf | `50`–`100` |
| `learning_rate` | Boosting step size | `0.03`–`0.05` (paired with early stopping) |
| `colsample_bytree` / `subsample` | Feature & row subsampling | `0.8` / `0.8` |
| `reg_alpha` / `reg_lambda` | L1 / L2 leaf weight regularization | `1.0` / `5.0` |

## Executable Python Code

```python
# Requires: pip install lightgbm
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# 1. Load & deduplicate
df = pd.read_csv("data/creditcard.csv").drop_duplicates().reset_index(drop=True)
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

# 3. Train LightGBM with PR-AUC early stopping
model = lgb.LGBMClassifier(
    n_estimators=1500,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    scale_pos_weight=20.0,
    reg_alpha=1.0,
    reg_lambda=5.0,
    random_state=42,
    n_jobs=-1,
    verbose=-1,
)
model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    eval_metric="average_precision",
    callbacks=[lgb.early_stopping(50, verbose=False)],
)

# 4. Tune probability threshold on validation set, evaluate on test set
val_probs = model.predict_proba(X_val)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

prec, rec, thr = precision_recall_curve(y_val, val_probs)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_probs >= thr[np.argmax(f1)]).astype(int)

print(f"Best iteration: {model.best_iteration_}")
print(f"Test PR-AUC   : {average_precision_score(y_test, test_probs):.4f}")
print(f"Test ROC-AUC  : {roc_auc_score(y_test, test_probs):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `RobustScaler` on `Time` & `Amount` fit strictly on Train; early stopping & F1 cutoff tuned on Val; scored on `56,746` untouched test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **1 / 10 (Overall Winner)** | **`0.8578`** | **`0.9848`** | **`0.8636`** | `0.9383` | `0.8000` | `76 / 5 / 19` | `9.75` |

![LightGBM Evaluation](../assets/charts/algorithms/06_LightGBM.png)

- **#1 Across Primary Metrics:** Leads all 10 algorithms in PR-AUC (`0.8578`), ROC-AUC (`0.9848`), and F1-Score (`0.8636`) while completing training and scoring in just **`9.75s`**.
- **Sharp High-Precision Plateau:** Panel B maintains near-`1.0` precision up to ~`78%` recall, catching `76/95` frauds (`80.0%` recall) with only `5` false positives across `56,651` legitimate test transactions (`93.83%` precision).
- **Production Default:** Sits directly at the apex of the PR-AUC vs. speed efficiency frontier—nearly `10×` faster than `#2 Focal-Loss MLP` (`94.00s`).

