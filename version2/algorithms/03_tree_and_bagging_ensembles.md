# Decision Trees & Bagging Ensembles (Algorithms 3–5)

Covers **9 of the 30 basic algorithm variations**:
- **Decision Tree (CART)** (Original, SMOTE, ADASYN)
- **Random Forest** (Original, SMOTE, ADASYN)
- **Extra Trees** (Original, SMOTE, ADASYN)

---

## 1. Decision Tree (CART)

### Mathematical Formulation
Classification and Regression Trees partition $\mathbb{R}^{30}$ via recursive axis-aligned splits $(j, t)$ that maximize Gini impurity reduction:

$$G(S) = 1 - \sum_{c \in \{0, 1\}} p_c^2, \qquad \Delta G = G(S) - \frac{|S_L|}{|S|}G(S_L) - \frac{|S_R|}{|S|}G(S_R)$$

### Behavior on Credit Card Fraud
- Single trees capture crisp threshold interactions (e.g., `V17 < -2.7 AND V14 < -4.1`), making them interpretable for fraud rules engines.
- Without ensemble averaging, a single tree has high variance and produces coarse leaf probabilities, causing lower PR-AUC than forest ensembles. Constraining `max_depth=12` prevents memorization of synthetic SMOTE/ADASYN artifacts.

---

## 2. Random Forest (Bagging Ensemble)

### Mathematical Formulation
Introduced by Breiman (2001), Random Forest trains $B$ independent decision trees on bootstrap replicates $D_b$ of the training set, sampling a random subset of $m = \lfloor\sqrt{d}\rfloor$ features at every split:

$$\hat{P}_{\text{RF}}(y=1 \mid x) = \frac{1}{B}\sum_{b=1}^{B} \hat{P}_{T_b}(y=1 \mid x)$$

### Why Random Forest Excels on Credit Card Fraud
- Variance decreases as $\rho \sigma^2 + \frac{1-\rho}{B}\sigma^2$, where feature subsampling lowers inter-tree correlation $\rho$.
- Produces smooth probability rankings (strong **PR-AUC**) and remarkably high **Precision** on the original imbalanced data because majority-class leaves rarely vote unanimously for fraud unless multiple anomalous PCA components align simultaneously.

---

## 3. Extra Trees (Extremely Randomized Trees)

### Mathematical Formulation
Introduced by Geurts et al. (2006), Extra Trees differs from Random Forest in two ways:
1. Uses the full training set (no bootstrap sampling by default).
2. Draws split thresholds **uniformly at random** within each candidate feature's range rather than searching for the globally optimal threshold.

### Behavior on Credit Card Fraud
- Faster training than Random Forest on large resampled datasets (450k+ rows).
- Higher bias per tree but lower correlation $\rho$ across trees, frequently rivaling or surpassing Random Forest in PR-AUC on continuous PCA features (`V1`–`V28`).

---

## 4. Runnable Python Implementation

```python
import time
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from imblearn.over_sampling import SMOTE, ADASYN


def get_tree_bagging_models(random_state: int = 42):
    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, min_samples_leaf=4, random_state=random_state
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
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
        for m_name, model in get_tree_bagging_models().items():
            t0 = time.perf_counter()
            model.fit(Xr, yr)
            probs = model.predict_proba(X_te.values)[:, 1]
            preds = (probs >= 0.5).astype(int)
            print(
                f"{m_name:15s} | {s_name:8s} | PR-AUC={average_precision_score(y_te, probs):.4f} "
                f"| F1={f1_score(y_te, preds):.4f} | Time={time.perf_counter()-t0:.1f}s"
            )
```
