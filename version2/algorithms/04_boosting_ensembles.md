# Boosting Ensembles: AdaBoost, XGBoost, LightGBM & CatBoost (Algorithms 6–9)

Covers **12 of the 30 basic algorithm variations**:
- **AdaBoost** (Original, SMOTE, ADASYN)
- **XGBoost** (Original, SMOTE, ADASYN)
- **LightGBM** (Original, SMOTE, ADASYN)
- **CatBoost** (Original, SMOTE, ADASYN)

---

## 1. AdaBoost (Adaptive Boosting)

### Mathematical Formulation
AdaBoost sequentially trains weak learners $h_t(x)$ (decision stumps of depth 1–2) while reweighting misclassified examples exponentially:

$$\alpha_t = \frac{1}{2}\ln\left(\frac{1 - \epsilon_t}{\epsilon_t}\right), \qquad w_i^{(t+1)} \propto w_i^{(t)} \exp\left(-\alpha_t y'_i h_t(x_i)\right)$$

### Trade-offs in Fraud Detection
- Exponential loss is sensitive to noisy boundary samples. When combined with ADASYN (which concentrates synthetic points near noisy boundaries), AdaBoost often suffers false-positive inflation compared to second-order gradient boosting.

---

## 2. Second-Order Gradient Boosted Decision Trees (XGBoost, LightGBM, CatBoost)

Modern GBDT libraries fit an additive ensemble $F_T(x) = \sum_{t=1}^{T} \eta f_t(x)$ by minimizing a regularized second-order Taylor expansion of the binary log-loss at iteration $t$:

$$\mathcal{L}^{(t)} \approx \sum_{i=1}^{N}\left[g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2\right] + \gamma L + \frac{1}{2}\lambda \sum_{j=1}^{L} w_j^2$$

where $g_i = \hat{p}_i - y_i$ and $h_i = \hat{p}_i(1 - \hat{p}_i)$ are the gradient and Hessian of logistic loss.

### Architectural Differences Between the Three GBDT Engines

| Engine | Tree Growth Strategy | Regularization & Speed Innovations | Fraud-Specific Advantage |
| :--- | :--- | :--- | :--- |
| **XGBoost** | Depth-wise (`tree_method="hist"`) | L1/L2 leaf weights ($\alpha, \lambda$), `min_child_weight` | Stable split finding; strong precision/recall balance on extreme skew |
| **LightGBM** | Leaf-wise (best-first split) | Histogram subtraction, GOSS / EFB | Fastest training on 450k+ resampled rows; captures deep minority interactions |
| **CatBoost** | Oblivious (symmetric) trees | Same feature+threshold across entire depth level | Implicit structural regularization; strong resistance to overfitting SMOTE noise |

---

## 3. Runnable Python Implementation

```python
import time
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE, ADASYN
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


def get_boosting_models(random_state: int = 42):
    return {
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=random_state),
            n_estimators=60,
            learning_rate=0.5,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=random_state,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=300,
            depth=6,
            learning_rate=0.08,
            loss_function="Logloss",
            eval_metric="PRAUC",
            random_seed=random_state,
            thread_count=-1,
            verbose=0,
        ),
    }


if __name__ == "__main__":
    df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = RobustScaler()
    X_tr[["Time", "Amount"]] = scaler.fit_transform(X_tr[["Time", "Amount"]])
    X_te[["Time", "Amount"]] = scaler.transform(X_te[["Time", "Amount"]])

    for s_name, sampler in [("Original", None), ("SMOTE", SMOTE(random_state=42)), ("ADASYN", ADASYN(random_state=42))]:
        Xr, yr = (X_tr.values, y_tr) if sampler is None else sampler.fit_resample(X_tr.values, y_tr)
        for m_name, model in get_boosting_models().items():
            t0 = time.perf_counter()
            model.fit(Xr, yr)
            probs = model.predict_proba(X_te.values)[:, 1]
            preds = (probs >= 0.5).astype(int)
            print(
                f"{m_name:10s} | {s_name:8s} | PR-AUC={average_precision_score(y_te, probs):.4f} "
                f"| F1={f1_score(y_te, preds):.4f} | Time={time.perf_counter()-t0:.1f}s"
            )
```
