# 05. Scalable One-Class SVM (`Nystroem` + `SGDOneClassSVM`)

**Category:** Semi-Supervised Boundary-Based Anomaly Detection

## Core Concept
A One-Class SVM learns a tight non-linear boundary that separates normal (`Class == 0`) transactions from the origin in a high-dimensional RBF kernel space. Because standard kernel `OneClassSVM` scales at $O(N^2\text{–}N^3)$ (prohibitive on 285k rows), pairing a **Nyström RBF kernel approximation** with **`SGDOneClassSVM`** achieves linear $O(N)$ training while retaining non-linear boundary flexibility.

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Learns flexible non-linear enclosing boundaries around legitimate data | Highly sensitive to feature scaling and kernel bandwidth `gamma` |
| Linear-time scaling via `Nystroem` + `SGDOneClassSVM` on all 285k rows | Extreme legitimate outliers can expand the boundary and lower recall |
| Requires only `Class == 0` samples during fitting | Generally lower PR-AUC than supervised GBDTs when labels are available |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `Nystroem.n_components` | Dimensionality of approximate RBF feature map | `300`–`500` |
| `Nystroem.gamma` | RBF kernel width | `1 / n_features` (or tune `0.01`–`0.1`) |
| `SGDOneClassSVM.nu` | Upper bound on training outlier fraction | `0.005`–`0.02` |
| `SGDOneClassSVM.max_iter` | Maximum SGD passes | `1000` |
| `random_state` | Reproducibility seed | `42` |

## Executable Python Code

```python
import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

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

# 2. Pipeline: RobustScaler -> RBF Nystroem approximation -> Linear SGD OC-SVM
ocsvm = make_pipeline(
    RobustScaler(),
    Nystroem(kernel="rbf", gamma=0.03, n_components=400, random_state=42),
    SGDOneClassSVM(nu=0.01, max_iter=1000, tol=1e-4, random_state=42),
)

# Fit strictly on legitimate transactions
ocsvm.fit(X_train[y_train == 0])

# 3. Higher score = further outside normal boundary
val_scores = -ocsvm.decision_function(X_val)
test_scores = -ocsvm.decision_function(X_test)

prec, rec, thr = precision_recall_curve(y_val, val_scores)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_scores >= thr[np.argmax(f1)]).astype(int)

print(f"Test PR-AUC : {average_precision_score(y_test, test_scores):.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_scores):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `RobustScaler → Nystroem(400) → SGDOneClassSVM` trained strictly on normal `Class == 0` rows; Val-tuned F1 threshold evaluated on `56,746` test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **10 / 10** | `0.0990` | `0.9453` | `0.1800` | `0.1171` | `0.3895` | `37 / 279 / 58` | `6.69` |

![Scalable One-Class SVM Evaluation](../assets/charts/algorithms/05_SGDOneClassSVM.png)

- **Fast Linear-Time Execution (`6.69s`):** Nyström RBF approximation makes OC-SVM tractable across `170k` normal training rows (second-fastest model overall).
- **Severe False-Alarm Rate:** Panel A shows `279` false positives (`11.71%` precision) for `37` caught frauds (`38.95%` recall), yielding the lowest PR-AUC (`0.0990`) despite a deceptive `0.9453` ROC-AUC in Panel C.
- **Boundary Sensitivity:** A single global RBF enclosing hypersphere struggles with heavy-tailed normal outliers in 30D PCA space compared to multi-modal density estimation (GMM).

