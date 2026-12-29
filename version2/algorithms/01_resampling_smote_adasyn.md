# Imbalanced Data Resampling: SMOTE & ADASYN

## 1. Why Class Imbalance Breaks Standard Classifiers

In `creditcard.csv`, legitimate transactions outnumber fraudulent transactions by **578 to 1**. Standard empirical risk minimization minimizes total classification error:

$$\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N} \ell(y_i, f_\theta(x_i))$$

Because minority-class examples contribute less than $0.2\%$ of the gradient magnitude, decision boundaries are pushed deep into the minority region, causing high false-negative rates (missed fraud) unless the training distribution or loss weights are adjusted.

---

## 2. SMOTE (Synthetic Minority Over-sampling Technique)

Introduced by Chawla et al. (2002), SMOTE generates synthetic minority samples along line segments connecting each minority instance $x_i$ to its $k$ nearest minority-class neighbors ($k=5$ by default):

$$x_{\text{syn}} = x_i + \lambda \cdot (x_{\text{nn}} - x_i), \quad \lambda \sim \mathcal{U}(0, 1)$$

### Strengths & Failure Modes in Credit Card Fraud
- **Strength:** Expands the minority decision region smoothly without exact duplication, reducing tree overfitting compared to naive random oversampling.
- **Failure Mode:** Linear interpolation across disconnected fraud clusters (e.g., card-not-present vs. POS skimming fraud) can place synthetic points inside dense legitimate regions, lowering **Precision** on test data—a trade-off directly observable in our benchmark.

---

## 3. ADASYN (Adaptive Synthetic Sampling)

Introduced by He et al. (2008), ADASYN shifts synthetic sample generation toward **harder-to-learn** minority instances located near the decision boundary.

1. For each minority point $x_i$, find its $K$ nearest neighbors across the **entire** dataset (majority + minority).
2. Compute the local majority-class density ratio:
   $$r_i = \frac{\Delta_i}{K}, \quad \hat{r}_i = \frac{r_i}{\sum_{j=1}^{m_s} r_j}$$
   where $\Delta_i$ is the count of majority neighbors around $x_i$.
3. Allocate $g_i = \hat{r}_i \cdot G$ synthetic samples around $x_i$, where $G = (m_l - m_s)\beta$ is the total synthetic budget.

### Strengths & Failure Modes in Credit Card Fraud
- **Strength:** Concentrates model capacity along ambiguous borderline fraud patterns, often boosting **Recall**.
- **Failure Mode:** Because anomalous outliers have high $r_i \approx 1$, ADASYN can amplify noise near legitimate clusters, creating more false positives than SMOTE when paired with high-variance or unregularized learners.

---

## 4. Leakage-Free Implementation

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE, ADASYN


def load_and_split_data(csv_path: str = "creditcard.csv", test_size: float = 0.2, random_state: int = 42):
    """Load creditcard.csv, remove exact duplicates, split stratified, and scale Time/Amount."""
    df = pd.read_csv(csv_path).drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=["Class"]).copy()
    y = df["Class"].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Fit RobustScaler ONLY on training set to prevent data leakage
    scaler = RobustScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[["Time", "Amount"]] = scaler.fit_transform(X_train[["Time", "Amount"]])
    X_test[["Time", "Amount"]] = scaler.transform(X_test[["Time", "Amount"]])

    return X_train.values, X_test.values, y_train, y_test, list(X.columns), scaler


def apply_resampling(X_train: np.ndarray, y_train: np.ndarray, strategy: str = "original", random_state: int = 42):
    """Return resampled training arrays using 'original', 'smote', or 'adasyn'."""
    strategy = strategy.lower()
    if strategy == "original":
        return X_train, y_train
    if strategy == "smote":
        sampler = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=random_state)
        return sampler.fit_resample(X_train, y_train)
    if strategy == "adasyn":
        sampler = ADASYN(sampling_strategy=1.0, n_neighbors=5, random_state=random_state)
        return sampler.fit_resample(X_train, y_train)
    raise ValueError(f"Unsupported resampling strategy: {strategy}")


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te, cols, _ = load_and_split_data()
    for method in ["original", "smote", "adasyn"]:
        Xr, yr = apply_resampling(X_tr, y_tr, strategy=method)
        print(f"[{method.upper():8s}] X_train={Xr.shape}, Fraud={yr.sum()}, Legit={(yr == 0).sum()}")
```
