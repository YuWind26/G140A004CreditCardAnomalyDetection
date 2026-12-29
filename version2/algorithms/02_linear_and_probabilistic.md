# Linear & Probabilistic Classifiers (Algorithms 1–2)

Covers **6 of the 30 basic algorithm variations**:
- **Logistic Regression** (Original, SMOTE, ADASYN)
- **Gaussian Naive Bayes** (Original, SMOTE, ADASYN)

---

## 1. Logistic Regression

### Mathematical Formulation
Logistic Regression models the log-odds of fraud as a linear function of the feature vector $x \in \mathbb{R}^{30}$:

$$P(y = 1 \mid x) = \sigma(w^\top x + b) = \frac{1}{1 + \exp(-(w^\top x + b))}$$

Parameters $(w, b)$ are estimated by minimizing the L2-regularized binary cross-entropy objective using L-BFGS:

$$\min_{w, b} \frac{1}{2}\|w\|_2^2 + C \sum_{i=1}^{N} \log\left(1 + \exp(-y'_i (w^\top x_i + b))\right), \quad y'_i \in \{-1, +1\}$$

### Behavior on Credit Card Fraud
- **Original:** Produces well-calibrated probabilities and high Precision, because the intercept $b$ reflects the true $0.17\%$ prior. However, linear separability limits Recall on non-linear fraud clusters.
- **SMOTE / ADASYN:** Shifts the intercept $b$ upward toward a $50\%$ prior, dramatically boosting Recall (typically $>85\%$) at the cost of a sharp drop in Precision unless the probability threshold is recalibrated.

---

## 2. Gaussian Naive Bayes

### Mathematical Formulation
Gaussian Naive Bayes applies Bayes' theorem under the conditional independence assumption across features $x_1, \dots, x_d$:

$$P(y \mid x) \propto P(y) \prod_{j=1}^{d} \frac{1}{\sqrt{2\pi\sigma_{y,j}^2}} \exp\left(-\frac{(x_j - \mu_{y,j})^2}{2\sigma_{y,j}^2}\right)$$

### Behavior on Credit Card Fraud
- Because `V1`–`V28` are orthogonal PCA components (uncorrelated globally), Naive Bayes is an unusually informative baseline here.
- However, orthogonality does **not** imply class-conditional independence or Gaussianity—fraudulent transactions exhibit heavy kurtosis and skewed tails in `V4`, `V10`, `V12`, `V14`, and `V17`. As a result, GaussianNB achieves high Recall (~82–88%) but suffers very low Precision (<10%) due to overconfident likelihood ratios in the tails.

---

## 3. Runnable Python Implementation

```python
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    f1_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
)
from imblearn.over_sampling import SMOTE, ADASYN
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import pandas as pd


def get_linear_probabilistic_models(random_state: int = 42):
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=random_state
        ),
        "Gaussian Naive Bayes": GaussianNB(var_smoothing=1e-9),
    }


def evaluate_model(model, X_train, y_train, X_test, y_test):
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "PR_AUC": average_precision_score(y_test, probs),
        "ROC_AUC": roc_auc_score(y_test, probs),
        "F1": f1_score(y_test, preds, zero_division=0),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall": recall_score(y_test, preds, zero_division=0),
        "MCC": matthews_corrcoef(y_test, preds),
        "Train_Sec": train_time,
    }


if __name__ == "__main__":
    df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    scaler = RobustScaler()
    X_tr[["Time", "Amount"]] = scaler.fit_transform(X_tr[["Time", "Amount"]])
    X_te[["Time", "Amount"]] = scaler.transform(X_te[["Time", "Amount"]])

    samplers = {
        "Original": None,
        "SMOTE": SMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42),
    }

    for s_name, sampler in samplers.items():
        Xr, yr = (X_tr.values, y_tr) if sampler is None else sampler.fit_resample(X_tr.values, y_tr)
        for m_name, model in get_linear_probabilistic_models().items():
            metrics = evaluate_model(model, Xr, yr, X_te.values, y_te)
            print(f"{m_name:22s} | {s_name:8s} | PR-AUC={metrics['PR_AUC']:.4f} | F1={metrics['F1']:.4f}")
```
