# Neural Network Classifier: Multi-Layer Perceptron (Algorithm 10)

Covers **3 of the 30 basic algorithm variations**:
- **Multi-Layer Perceptron (MLP)** (Original, SMOTE, ADASYN)

---

## 1. Mathematical Formulation

A Multi-Layer Perceptron (MLP) learns hierarchical non-linear representations of transaction embeddings through $L$ fully connected layers:

$$h^{(0)} = x \in \mathbb{R}^{30}, \qquad h^{(\ell)} = \text{ReLU}\left(W^{(\ell)} h^{(\ell-1)} + b^{(\ell)}\right), \qquad \hat{p} = \sigma\left(w_{\text{out}}^\top h^{(L)} + b_{\text{out}}\right)$$

Weights are optimized via mini-batch Adam with L2 weight decay ($\alpha = 10^{-3}$) and validation-monitored early stopping (`n_iter_no_change=8`) to prevent overfitting.

### Why Include a Neural Baseline?
- Unlike axis-aligned decision trees, an MLP forms smooth diagonal hyperplanes across `V1`–`V28`, which can model oblique correlations between PCA components and scaled `Amount`.
- **Scaling Sensitivity:** Because `Amount` can exceed $25,000$ while `V1`–`V28` have unit-order variance, `RobustScaler` on `Time` and `Amount` (plus `StandardScaler` inside a pipeline for uniform variance) is essential for stable gradient flow.
- **Imbalance Dynamics:** On original data, mini-batches of size 256 contain on average $<0.5$ fraud cases; Adam's adaptive second-moment scaling still allows convergence, while SMOTE/ADASYN ensures every mini-batch receives balanced positive and negative gradients.

---

## 2. Runnable Python Implementation

```python
import time
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE, ADASYN


def get_mlp_model(random_state: int = 42):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-3,
            batch_size=512,
            learning_rate_init=1e-3,
            max_iter=40,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=6,
            random_state=random_state,
        )),
    ])


if __name__ == "__main__":
    df = pd.read_csv("creditcard.csv").drop_duplicates().reset_index(drop=True)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int).values
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    r_scaler = RobustScaler()
    X_tr[["Time", "Amount"]] = r_scaler.fit_transform(X_tr[["Time", "Amount"]])
    X_te[["Time", "Amount"]] = r_scaler.transform(X_te[["Time", "Amount"]])

    for s_name, sampler in [("Original", None), ("SMOTE", SMOTE(random_state=42)), ("ADASYN", ADASYN(random_state=42))]:
        Xr, yr = (X_tr.values, y_tr) if sampler is None else sampler.fit_resample(X_tr.values, y_tr)
        model = get_mlp_model()
        t0 = time.perf_counter()
        model.fit(Xr, yr)
        probs = model.predict_proba(X_te.values)[:, 1]
        preds = (probs >= 0.5).astype(int)
        print(
            f"MLP Neural Net | {s_name:8s} | PR-AUC={average_precision_score(y_te, probs):.4f} "
            f"| ROC-AUC={roc_auc_score(y_te, probs):.4f} | F1={f1_score(y_te, preds):.4f} "
            f"| Time={time.perf_counter()-t0:.1f}s"
        )
```
