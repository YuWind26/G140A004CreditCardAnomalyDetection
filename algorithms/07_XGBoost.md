# 07. XGBoost

**Category:** Supervised Gradient Boosted Decision Trees (Imbalanced Classification)

## Core Concept
XGBoost builds depth-wise regularized decision trees using second-order gradient (Hessian) approximations of the logistic loss. It includes explicit L1/L2 regularization on leaf weights and a `max_delta_step` safeguard specifically designed to stabilize weight updates when classes are severely imbalanced.

On `creditcard.csv`, XGBoost is consistently a top-performing benchmark, capturing high-order interactions among `V14`, `V17`, `V12`, `V10`, `V4`, `V11`, `Amount`, and time-of-day.

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Consistently achieves state-of-the-art PR-AUC on `creditcard.csv` | Sensitive to hyperparameter choices (`max_depth`, `scale_pos_weight`) |
| `max_delta_step` prevents unstable updates under 578:1 imbalance | Slightly slower than LightGBM on very wide datasets |
| `tree_method="hist"` scales cleanly to 285k rows (CPU or GPU) | Requires threshold tuning when using `scale_pos_weight > 1` |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `tree_method` | Histogram split builder | `"hist"` |
| `eval_metric` | Validation metric for early stopping | `"aucpr"` (PR-AUC) |
| `scale_pos_weight` | Fraud class loss multiplier | `10`–`50` (or `neg/pos` with probability calibration) |
| `max_delta_step` | Caps per-leaf step size for extreme imbalance | `1`–`5` |
| `max_depth` | Tree depth | `4`–`6` |
| `min_child_weight` | Minimum Hessian sum per leaf | `5`–`10` |
| `learning_rate` | Shrinkage rate | `0.03`–`0.05` |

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
from xgboost import XGBClassifier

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

# 3. Train XGBoost (XGBoost 2.x/3.x API)
model = XGBClassifier(
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=20.0,
    max_delta_step=2,
    reg_alpha=1.0,
    reg_lambda=5.0,
    tree_method="hist",
    eval_metric="aucpr",
    early_stopping_rounds=50,
    n_jobs=-1,
    random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

# 4. Tune decision threshold on validation set, evaluate on test set
val_probs = model.predict_proba(X_val)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

prec, rec, thr = precision_recall_curve(y_val, val_probs)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_probs >= thr[np.argmax(f1)]).astype(int)

print(f"Best iteration: {model.best_iteration}")
print(f"Test PR-AUC   : {average_precision_score(y_test, test_probs):.4f}")
print(f"Test ROC-AUC  : {roc_auc_score(y_test, test_probs):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `RobustScaler` on `Time` & `Amount` fit strictly on Train; `hist` + `max_delta_step=2`; Val-tuned F1 cutoff evaluated on `56,746` untouched test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **3 / 10** | `0.8514` | `0.9805` | `0.8588` | **`0.9733`** | `0.7684` | `73 / 2 / 22` | `10.48` |

![XGBoost Evaluation](../assets/charts/algorithms/07_XGBoost.png)

- **Highest Precision of All 10 Models (`97.33%`):** Panel A shows only **`2` false positives** across `56,651` normal test transactions while still catching `73/95` frauds (`76.84%` recall).
- **Nearly Tied for #1 on PR-AUC & F1:** Trails LightGBM by just `0.0064` PR-AUC (`0.8514` vs. `0.8578`) and `0.0048` F1 (`0.8588` vs. `0.8636`) in a comparable `10.48s`.
- **Ideal Low-Friction Choice:** Best deployment pick when minimizing false declines on legitimate cardholders is the top operational priority.

