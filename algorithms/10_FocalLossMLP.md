# 10. Focal-Loss MLP (Neural Network Classifier)

**Category:** Supervised Deep Learning (Imbalanced Classification)

## Core Concept
A Multi-Layer Perceptron (MLP) trained with **Binary Focal Loss** modifies standard cross-entropy by multiplying each example's loss by $(1 - p_t)^\gamma$:
$$\text{FL}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
Easy legitimate transactions ($p_t \to 1$) are down-weighted by orders of magnitude, preventing the `99.83%` majority class from overwhelming gradients while focusing capacity on hard, ambiguous fraud boundary cases. It also provides a strong, diverse stacking partner for tree ensembles (alongside a fast `LogisticRegression(class_weight="balanced")` baseline).

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Directly suppresses easy majority-class gradients without synthetic SMOTE noise | Requires careful scaling (`RobustScaler`) and feature engineering (`log1p(Amount)`) |
| Captures smooth, non-axis-aligned decision boundaries & joint PCA manifolds | More sensitive to hyperparameters (LR, weight decay, $\alpha$, $\gamma$) than GBDTs |
| Adds strong model diversity when ensembled/stacked with LightGBM or XGBoost | Less interpretable than linear models or tree feature importances |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `alpha` | Positive-class weighting factor | `0.75`–`0.90` |
| `gamma` | Focusing parameter down-weighting easy samples | `2.0` |
| `hidden_dims` | MLP layer widths | `[64, 32]` with `BatchNorm1d` + `Dropout(0.25)` |
| `lr` / `weight_decay` | `AdamW` learning rate & L2 penalty | `1e-3` / `1e-3` |
| `batch_size` | Large enough to contain positive samples per batch | `1024`–`2048` |

## Executable Python Code

```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42)
np.random.seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Load, deduplicate & engineer features
df = pd.read_csv("data/creditcard.csv").drop_duplicates().reset_index(drop=True)
df["LogAmount"] = np.log1p(df["Amount"])
df["IsMicroAmt"] = (df["Amount"] <= 1.0).astype(float)
df["HourSin"] = np.sin(2 * np.pi * (df["Time"] % 86400) / 86400)
df["HourCos"] = np.cos(2 * np.pi * (df["Time"] % 86400) / 86400)
feature_cols = [f"V{i}" for i in range(1, 29)] + ["LogAmount", "IsMicroAmt", "HourSin", "HourCos"]

X_train, X_temp, y_train, y_temp = train_test_split(
    df[feature_cols].values, df["Class"].values, test_size=0.4, stratify=df["Class"], random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 2. Scale strictly on training split
scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# 3. Focal Loss & MLP definition
class FocalLoss(nn.Module):
    def __init__(self, alpha: float = 0.85, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1.0 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1.0 - self.alpha)
        return (alpha_t * (1.0 - pt).pow(self.gamma) * bce).mean()

class FraudMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

model = FraudMLP(X_train_s.shape[1]).to(device)
criterion = FocalLoss(alpha=0.85, gamma=2.0)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)

train_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_train_s, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    ),
    batch_size=1024,
    shuffle=True,
)

# 4. Train with validation PR-AUC checkpointing
best_ap, best_state = -1.0, None
X_val_t = torch.tensor(X_val_s, dtype=torch.float32, device=device)

for epoch in range(25):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        loss = criterion(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
    val_ap = average_precision_score(y_val, val_probs)
    if val_ap > best_ap:
        best_ap = val_ap
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    val_probs = torch.sigmoid(model(X_val_t)).cpu().numpy()
    test_probs = torch.sigmoid(
        model(torch.tensor(X_test_s, dtype=torch.float32, device=device))
    ).cpu().numpy()

prec, rec, thr = precision_recall_curve(y_val, val_probs)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_probs >= thr[np.argmax(f1)]).astype(int)

print(f"Best Val PR-AUC: {best_ap:.4f}")
print(f"Test PR-AUC    : {average_precision_score(y_test, test_probs):.4f}")
print(f"Test ROC-AUC   : {roc_auc_score(y_test, test_probs):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; `RobustScaler` fit strictly on Train; PyTorch CUDA with `FocalLoss(alpha=0.85, gamma=2.0)` and Val PR-AUC checkpointing; evaluated on `56,746` test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **2 / 10** | `0.8561` | `0.9586` | `0.8182` | `0.8889` | `0.7579` | `72 / 9 / 23` | `94.00` |

![Focal-Loss MLP Evaluation](../assets/charts/algorithms/10_FocalLossMLP.png)

- **#2 Overall PR-AUC (`0.8561`):** Virtually ties `#1 LightGBM` (`0.8578`, within `0.0017`), proving Focal Loss (`(1 − p_t)^2`) suppresses `99.83%` easy legitimate gradients without needing SMOTE.
- **Precision-Focused Operating Point:** Catches `72/95` frauds (`75.79%` recall) with only `9` false positives (`88.89%` precision); note Panel C's lower ROC-AUC (`0.9586`) occurs in the far-right low-confidence tail, whereas Panel B stays strong in the high-precision regime.
- **Speed vs. Diversity Trade-Off:** Runs ~`9.6×` slower (`94.00s`) than LightGBM (`9.75s`), making it most valuable as a smooth, non-tree stacking partner alongside GBDTs.

