# 08. CatBoost

**Category:** Supervised Symmetric Gradient Boosted Decision Trees (Imbalanced Classification)

## Core Concept
CatBoost builds **oblivious (symmetric) decision trees**, meaning every node at the same depth uses the exact same feature and split threshold. This turns each tree into a regularized lookup table over global feature interactions, drastically reducing variance when positive examples are scarce (`473` unique frauds in `creditcard.csv`).

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Symmetric trees provide strong built-in regularization against overfitting | Slower CPU training than LightGBM (though GPU mode is fast) |
| Minimal tuning needed; strong out-of-the-box PR-AUC and calibration | Less flexible for localized asymmetric splits than leaf-wise trees |
| Native `PRAUC` metric and `auto_class_weights` support | External dependency (`catboost`) must be installed |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `iterations` | Maximum boosting rounds | `1500` (with `early_stopping_rounds=50`) |
| `depth` | Symmetric tree depth | `6` (up to `8`) |
| `learning_rate` | Boosting step size | `0.04` |
| `auto_class_weights` | Automatic inverse class weighting | `"Balanced"` (or `class_weights=[1, 20]`) |
| `eval_metric` | Validation objective | `"PRAUC"` |
| `l2_leaf_reg` | L2 regularization strength | `5.0`–`10.0` |

## Executable Python Code

```python
# Requires: pip install catboost
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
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

# 3. Train CatBoost
model = CatBoostClassifier(
    iterations=1500,
    learning_rate=0.04,
    depth=6,
    l2_leaf_reg=5.0,
    class_weights=[1.0, 20.0],
    eval_metric="PRAUC",
    early_stopping_rounds=50,
    random_seed=42,
    thread_count=-1,
    verbose=False,
)
model.fit(X_train, y_train, eval_set=(X_val, y_val), use_best_model=True)

# 4. Tune threshold on validation set, evaluate on test set
val_probs = model.predict_proba(X_val)[:, 1]
test_probs = model.predict_proba(X_test)[:, 1]

prec, rec, thr = precision_recall_curve(y_val, val_probs)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_probs >= thr[np.argmax(f1)]).astype(int)

print(f"Best iteration: {model.get_best_iteration()}")
print(f"Test PR-AUC   : {average_precision_score(y_test, test_probs):.4f}")
print(f"Test ROC-AUC  : {roc_auc_score(y_test, test_probs):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `RobustScaler` on `Time` & `Amount` fit strictly on Train; symmetric depth-6 trees with `PRAUC` early stopping; Val-tuned F1 cutoff evaluated on `56,746` test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **4 / 10** | `0.8240` | `0.9786` | `0.8387` | `0.8571` | **`0.8211`** | `78 / 13 / 17` | `9.40` |

![CatBoost Evaluation](../assets/charts/algorithms/08_CatBoost.png)

- **Highest Recall of All 10 Models (`82.11%`):** Panel A shows `78/95` frauds caught—more than any other algorithm—leaving only `17` false negatives.
- **Fastest Supervised Classifier (`9.40s`):** Sits directly on the Pareto efficiency frontier alongside LightGBM (`9.75s`).
- **Balanced Trade-Off:** Symmetric oblivious trees generalize strongly to boundary frauds at the cost of a slightly higher false-alarm count (`13` FP vs. `5` for LightGBM and `2` for XGBoost).

