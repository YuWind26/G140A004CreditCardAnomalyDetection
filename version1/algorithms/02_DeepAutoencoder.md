# 02. Deep Autoencoder (Reconstruction Error)

**Category:** Semi-Supervised Deep Anomaly Detection

## Core Concept
A Deep Autoencoder is a bottleneck neural network (encoder → compressed latent vector → decoder) trained **exclusively on legitimate (`Class == 0`) transactions** to reconstruct its own input. Because it only learns the manifold of normal behavior, fraudulent transactions—which violate the normal orthogonality of `V1`–`V28` and exhibit strong collinear shifts (`V16`–`V17`–`V18`)—produce high **reconstruction error** (anomaly score).

## Pros & Cons for Imbalanced Fraud Data

| Pros | Cons |
| :--- | :--- |
| Captures complex non-linear feature interactions & covariance shifts | Sensitive to feature scaling and heavy-tailed legitimate outliers |
| Needs only normal data for training; detects unseen fraud patterns | Requires tuning architecture, bottleneck size, and training epochs |
| Scales smoothly to large datasets with mini-batch GPU training | Less interpretable than tree-based models |

## Key Parameters

| Parameter | Role | Recommended Starting Value (`creditcard.csv`) |
| :--- | :--- | :--- |
| `hidden_dims` | Encoder/decoder layer widths | `[31 -> 16 -> 8 -> 16 -> 31]` |
| `loss` | Reconstruction objective | `SmoothL1Loss` (Huber) or `L1Loss` (resists extreme normal tails) |
| `lr` | Optimizer learning rate | `1e-3` with `AdamW` |
| `batch_size` | Mini-batch size | `512` or `1024` |
| `epochs` | Training passes on `Class == 0` | `20`–`40` with early stopping on validation normal loss |
| `dropout` | Prevents identity memorization | `0.1` |

## Executable Python Code

```python
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
df["HourSin"] = np.sin(2 * np.pi * (df["Time"] % 86400) / 86400)
df["HourCos"] = np.cos(2 * np.pi * (df["Time"] % 86400) / 86400)
feature_cols = [f"V{i}" for i in range(1, 29)] + ["LogAmount", "HourSin", "HourCos"]

X_train, X_temp, y_train, y_temp = train_test_split(
    df[feature_cols].values, df["Class"].values, test_size=0.4, stratify=df["Class"], random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 2. Fit scaler strictly on legitimate training data
scaler = RobustScaler()
X_train_norm = scaler.fit_transform(X_train[y_train == 0])
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

# 3. Define Autoencoder
class Autoencoder(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(16, 8),
            nn.SiLU(),
            nn.Linear(8, 16),
            nn.SiLU(),
            nn.Linear(16, in_dim),
        )

    def forward(self, x):
        return self.net(x)

model = Autoencoder(X_train_norm.shape[1]).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.SmoothL1Loss()

loader = DataLoader(
    TensorDataset(torch.tensor(X_train_norm, dtype=torch.float32)),
    batch_size=512,
    shuffle=True,
)

# 4. Train on normal transactions only
for epoch in range(25):
    model.train()
    for (xb,) in loader:
        xb = xb.to(device)
        loss = criterion(model(xb), xb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# 5. Compute per-sample reconstruction error
@torch.no_grad()
def anomaly_scores(X_arr: np.ndarray) -> np.ndarray:
    model.eval()
    xt = torch.tensor(X_arr, dtype=torch.float32, device=device)
    recon = model(xt)
    return torch.mean(torch.abs(xt - recon), dim=1).cpu().numpy()

val_scores = anomaly_scores(X_val_s)
test_scores = anomaly_scores(X_test_s)

prec, rec, thr = precision_recall_curve(y_val, val_scores)
f1 = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
test_pred = (test_scores >= thr[np.argmax(f1)]).astype(int)

print(f"Test PR-AUC : {average_precision_score(y_test, test_scores):.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, test_scores):.4f}")
print(classification_report(y_test, test_pred, digits=4))
```

## Real Evaluation Results & Visualization

Evaluated on deduplicated `data/creditcard.csv` (`283,726` unique rows; stratified 60/20/20 Train/Val/Test split; PyTorch CUDA trained strictly on normal `Class == 0` rows; Val-tuned F1 threshold evaluated on `56,746` untouched test rows with `95` true frauds):

| Rank | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP / FP / FN | Execution Time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **8 / 10** | `0.1313` | `0.9527` | `0.2235` | `0.1521` | `0.4211` | `40 / 223 / 55` | `78.15` |

![Deep Autoencoder Evaluation](../assets/charts/algorithms/02_DeepAutoencoder.png)

- **Modest Gain Over Isolation Forest:** Captures `40/95` frauds (`42.1%` recall vs. `34.7%` for iForest) with `0.1313` PR-AUC, though `223` normal outliers also produce high reconstruction error.
- **High ROC-AUC Illusion:** Despite a `0.9527` ROC-AUC in Panel C, Panel B's PR curve stays near the bottom-left because legitimate heavy-tailed transactions (`kurtosis` up to `933`) generate substantial reconstruction residuals.
- **Best Role:** Combine per-feature reconstruction errors with supervised GBDTs rather than deploying reconstruction loss as a standalone fraud classifier.

