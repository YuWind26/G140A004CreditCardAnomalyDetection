"""
Benchmark all 10 anomaly detection & imbalanced classification algorithms
on creditcard.csv with leak-free stratified splitting and Time/Amount scaling.

Outputs:
  - benchmark_results.csv
  - benchmark_leaderboard.md
"""

from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from sklearn.ensemble import IsolationForest
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDOneClassSVM
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer, RobustScaler

import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
RESULTS_CSV = ROOT / "reports" / "benchmark_results.csv"
LEADERBOARD_MD = ROOT / "reports" / "benchmark_leaderboard.md"

SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tune_threshold_f1(y_val: np.ndarray, val_scores: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y_val, val_scores)
    f1s = 2.0 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[int(np.argmax(f1s))])


def evaluate_scores(
    name: str,
    paradigm: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    elapsed_sec: float,
) -> dict:
    best_thr = tune_threshold_f1(y_val, val_scores)
    y_pred = (test_scores >= best_thr).astype(int)

    pr_auc = float(average_precision_score(y_test, test_scores))
    roc_auc = float(roc_auc_score(y_test, test_scores))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    print(
        f"[{name:24s}] PR-AUC={pr_auc:.4f} | ROC-AUC={roc_auc:.4f} | "
        f"F1={f1:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | "
        f"TP={tp:2d} FP={fp:3d} FN={fn:2d} | Time={elapsed_sec:6.2f}s",
        flush=True,
    )
    return {
        "Algorithm": name,
        "Paradigm": paradigm,
        "PR-AUC": round(pr_auc, 4),
        "ROC-AUC": round(roc_auc, 4),
        "F1-Score": round(f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "Execution Time (s)": round(elapsed_sec, 2),
    }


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main():
    print(f"Device: {DEVICE}", flush=True)
    t_load = time.perf_counter()

    # 1. Load & deduplicate to prevent train/test leakage
    df = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    feature_cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X = df[feature_cols].copy()
    y = df["Class"].to_numpy(dtype=int)

    # 2. Stratified 60 / 20 / 20 split (Train / Val / Test)
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        X, y, test_size=0.40, stratify=y, random_state=SEED
    )
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    print(
        f"Loaded & deduplicated {len(df):,} rows in {time.perf_counter() - t_load:.2f}s | "
        f"Train={len(X_train_raw):,} (fraud={y_train.sum()}), "
        f"Val={len(X_val_raw):,} (fraud={y_val.sum()}), "
        f"Test={len(X_test_raw):,} (fraud={y_test.sum()})",
        flush=True,
    )

    # 3. Leak-free scaling of Time and Amount (fit strictly on training splits)
    #    - Supervised splits: RobustScaler fit on X_train_raw[["Time", "Amount"]]
    #    - Semi-supervised splits: RobustScaler fit strictly on X_train_raw[y_train == 0][["Time", "Amount"]]
    sup_ta_scaler = RobustScaler()
    X_train_sup = X_train_raw.copy()
    X_val_sup = X_val_raw.copy()
    X_test_sup = X_test_raw.copy()
    X_train_sup[["Time", "Amount"]] = sup_ta_scaler.fit_transform(X_train_raw[["Time", "Amount"]])
    X_val_sup[["Time", "Amount"]] = sup_ta_scaler.transform(X_val_raw[["Time", "Amount"]])
    X_test_sup[["Time", "Amount"]] = sup_ta_scaler.transform(X_test_raw[["Time", "Amount"]])

    normal_mask = y_train == 0
    semi_ta_scaler = RobustScaler()
    X_train_norm = X_train_raw.loc[normal_mask].copy()
    X_val_semi = X_val_raw.copy()
    X_test_semi = X_test_raw.copy()
    X_train_norm[["Time", "Amount"]] = semi_ta_scaler.fit_transform(
        X_train_raw.loc[normal_mask, ["Time", "Amount"]]
    )
    X_val_semi[["Time", "Amount"]] = semi_ta_scaler.transform(X_val_raw[["Time", "Amount"]])
    X_test_semi[["Time", "Amount"]] = semi_ta_scaler.transform(X_test_raw[["Time", "Amount"]])

    results = []

    # =========================================================================
    # 01. Isolation Forest (Semi-Supervised on Class == 0)
    # =========================================================================
    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=300,
        max_samples=256,
        contamination=0.0017,
        max_features=1.0,
        n_jobs=-1,
        random_state=SEED,
    )
    iso.fit(X_train_norm)
    val_sc = -iso.decision_function(X_val_semi)
    test_sc = -iso.decision_function(X_test_semi)
    results.append(
        evaluate_scores("01. Isolation Forest", "Semi-Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 02. Deep Autoencoder (Semi-Supervised on Class == 0, PyTorch)
    # =========================================================================
    t0 = time.perf_counter()
    ae_scaler = RobustScaler()
    X_ae_tr = ae_scaler.fit_transform(X_train_norm.to_numpy(dtype=np.float32))
    X_ae_val = ae_scaler.transform(X_val_semi.to_numpy(dtype=np.float32))
    X_ae_te = ae_scaler.transform(X_test_semi.to_numpy(dtype=np.float32))

    torch.manual_seed(SEED)
    ae = Autoencoder(X_ae_tr.shape[1]).to(DEVICE)
    ae_opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    ae_crit = nn.SmoothL1Loss()
    ae_loader = DataLoader(TensorDataset(torch.tensor(X_ae_tr, dtype=torch.float32)), batch_size=512, shuffle=True)

    for _ in range(25):
        ae.train()
        for (xb,) in ae_loader:
            xb = xb.to(DEVICE)
            loss = ae_crit(ae(xb), xb)
            ae_opt.zero_grad()
            loss.backward()
            ae_opt.step()

    @torch.no_grad()
    def ae_score(arr: np.ndarray) -> np.ndarray:
        ae.eval()
        scores = []
        for i in range(0, len(arr), 4096):
            xt = torch.tensor(arr[i : i + 4096], dtype=torch.float32, device=DEVICE)
            scores.append(torch.mean(torch.abs(xt - ae(xt)), dim=1).cpu().numpy())
        return np.concatenate(scores)

    val_sc = ae_score(X_ae_val)
    test_sc = ae_score(X_ae_te)
    results.append(
        evaluate_scores("02. Deep Autoencoder", "Semi-Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 03. Gaussian Mixture Model (Quantile Normal Transform + GMM on Class == 0)
    # =========================================================================
    t0 = time.perf_counter()
    qt = QuantileTransformer(output_distribution="normal", subsample=50_000, random_state=SEED)
    X_gmm_tr = qt.fit_transform(X_train_norm)
    X_gmm_val = qt.transform(X_val_semi)
    X_gmm_te = qt.transform(X_test_semi)

    gmm = GaussianMixture(
        n_components=5,
        covariance_type="full",
        reg_covar=1e-5,
        max_iter=200,
        random_state=SEED,
    )
    gmm.fit(X_gmm_tr)
    val_sc = -gmm.score_samples(X_gmm_val)
    test_sc = -gmm.score_samples(X_gmm_te)
    results.append(
        evaluate_scores("03. GMM", "Semi-Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 04. Local Outlier Factor (Semi-Supervised, 30k normal reference subsample)
    # =========================================================================
    t0 = time.perf_counter()
    lof_scaler = RobustScaler()
    X_lof_tr = lof_scaler.fit_transform(X_train_norm)
    X_lof_val = lof_scaler.transform(X_val_semi)
    X_lof_te = lof_scaler.transform(X_test_semi)

    rng = np.random.default_rng(SEED)
    ref_idx = rng.choice(len(X_lof_tr), size=min(30_000, len(X_lof_tr)), replace=False)

    lof = LocalOutlierFactor(
        n_neighbors=35,
        novelty=True,
        metric="manhattan",
        contamination=0.0017,
        n_jobs=-1,
    )
    lof.fit(X_lof_tr[ref_idx])
    val_sc = -lof.decision_function(X_lof_val)
    test_sc = -lof.decision_function(X_lof_te)
    results.append(
        evaluate_scores("04. Local Outlier Factor", "Semi-Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 05. Scalable One-Class SVM (Nystroem + SGDOneClassSVM on Class == 0)
    # =========================================================================
    t0 = time.perf_counter()
    ocsvm = make_pipeline(
        RobustScaler(),
        Nystroem(kernel="rbf", gamma=0.03, n_components=400, random_state=SEED),
        SGDOneClassSVM(nu=0.01, max_iter=1000, tol=1e-4, random_state=SEED),
    )
    ocsvm.fit(X_train_norm)
    val_sc = -ocsvm.decision_function(X_val_semi)
    test_sc = -ocsvm.decision_function(X_test_semi)
    results.append(
        evaluate_scores("05. SGD One-Class SVM", "Semi-Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 06. LightGBM (Supervised)
    # =========================================================================
    t0 = time.perf_counter()
    lgbm = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        scale_pos_weight=20.0,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_train_sup,
        y_train,
        eval_set=[(X_val_sup, y_val)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    val_sc = lgbm.predict_proba(X_val_sup)[:, 1]
    test_sc = lgbm.predict_proba(X_test_sup)[:, 1]
    results.append(
        evaluate_scores("06. LightGBM", "Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 07. XGBoost (Supervised)
    # =========================================================================
    t0 = time.perf_counter()
    xgb = XGBClassifier(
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
        random_state=SEED,
    )
    xgb.fit(X_train_sup, y_train, eval_set=[(X_val_sup, y_val)], verbose=False)
    val_sc = xgb.predict_proba(X_val_sup)[:, 1]
    test_sc = xgb.predict_proba(X_test_sup)[:, 1]
    results.append(
        evaluate_scores("07. XGBoost", "Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 08. CatBoost (Supervised)
    # =========================================================================
    t0 = time.perf_counter()
    cb = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.04,
        depth=6,
        l2_leaf_reg=5.0,
        class_weights=[1.0, 20.0],
        eval_metric="PRAUC",
        early_stopping_rounds=50,
        random_seed=SEED,
        thread_count=-1,
        verbose=False,
    )
    cb.fit(X_train_sup, y_train, eval_set=(X_val_sup, y_val), use_best_model=True)
    val_sc = cb.predict_proba(X_val_sup)[:, 1]
    test_sc = cb.predict_proba(X_test_sup)[:, 1]
    results.append(
        evaluate_scores("08. CatBoost", "Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 09. Balanced Random Forest (Supervised)
    # =========================================================================
    t0 = time.perf_counter()
    brf = BalancedRandomForestClassifier(
        n_estimators=400,
        max_depth=14,
        min_samples_leaf=3,
        max_features="sqrt",
        sampling_strategy=0.1,
        replacement=True,
        bootstrap=False,
        n_jobs=-1,
        random_state=SEED,
    )
    brf.fit(X_train_sup, y_train)
    val_sc = brf.predict_proba(X_val_sup)[:, 1]
    test_sc = brf.predict_proba(X_test_sup)[:, 1]
    results.append(
        evaluate_scores("09. Balanced RF", "Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # 10. Focal-Loss MLP (Supervised, PyTorch)
    # =========================================================================
    t0 = time.perf_counter()
    mlp_scaler = RobustScaler()
    X_mlp_tr = mlp_scaler.fit_transform(X_train_sup.to_numpy(dtype=np.float32))
    X_mlp_val = mlp_scaler.transform(X_val_sup.to_numpy(dtype=np.float32))
    X_mlp_te = mlp_scaler.transform(X_test_sup.to_numpy(dtype=np.float32))

    torch.manual_seed(SEED)
    mlp = FraudMLP(X_mlp_tr.shape[1]).to(DEVICE)
    mlp_crit = FocalLoss(alpha=0.85, gamma=2.0)
    mlp_opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3, weight_decay=1e-3)
    mlp_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_mlp_tr, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        ),
        batch_size=1024,
        shuffle=True,
    )

    best_ap, best_state = -1.0, None
    X_mlp_val_t = torch.tensor(X_mlp_val, dtype=torch.float32, device=DEVICE)

    for _ in range(25):
        mlp.train()
        for xb, yb in mlp_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            loss = mlp_crit(mlp(xb), yb)
            mlp_opt.zero_grad()
            loss.backward()
            mlp_opt.step()

        mlp.eval()
        with torch.no_grad():
            vp = torch.sigmoid(mlp(X_mlp_val_t)).cpu().numpy()
        ap = average_precision_score(y_val, vp)
        if ap > best_ap:
            best_ap = ap
            best_state = {k: v.cpu().clone() for k, v in mlp.state_dict().items()}

    mlp.load_state_dict(best_state)
    mlp.eval()
    with torch.no_grad():
        val_sc = torch.sigmoid(mlp(X_mlp_val_t)).cpu().numpy()
        test_sc = torch.sigmoid(
            mlp(torch.tensor(X_mlp_te, dtype=torch.float32, device=DEVICE))
        ).cpu().numpy()

    results.append(
        evaluate_scores("10. Focal-Loss MLP", "Supervised", y_val, val_sc, y_test, test_sc, time.perf_counter() - t0)
    )

    # =========================================================================
    # Build Leaderboard & Save Outputs
    # =========================================================================
    lb = pd.DataFrame(results).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
    lb.insert(0, "Rank", range(1, len(lb) + 1))

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    lb.to_csv(RESULTS_CSV, index=False)

    md_lines = [
        "# Credit Card Anomaly Detection — 10-Algorithm Benchmark Leaderboard",
        "",
        "## Experimental Setup (Leak-Free Protocol)",
        f"- **Dataset:** `creditcard.csv` deduplicated from `284,807` to **`{len(df):,}` unique rows** (`{int((y == 0).sum()):,}` legitimate, `{int(y.sum())}` fraud; ratio `598.84 : 1`).",
        f"- **Stratified Split (60 / 20 / 20, `seed={SEED}`):**",
        f"  - Train: `{len(X_train_raw):,}` rows (`{int(y_train.sum())}` fraud)",
        f"  - Validation: `{len(X_val_raw):,}` rows (`{int(y_val.sum())}` fraud) — used strictly for early stopping and F1 threshold selection",
        f"  - Test: `{len(X_test_raw):,}` rows (`{int(y_test.sum())}` fraud) — held out for final evaluation only",
        "- **Leak-Free Scaling:** `Time` and `Amount` scaled with `RobustScaler` fit strictly on the training split (and strictly on `Class == 0` training rows for semi-supervised models).",
        f"- **Hardware:** PyTorch device = `{DEVICE}`.",
        "",
        "## Benchmark Leaderboard (Ranked by Test PR-AUC)",
        "",
        "| Rank | Algorithm | Paradigm | PR-AUC | ROC-AUC | F1-Score | Precision | Recall | TP | FP | FN | Execution Time (s) |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in lb.iterrows():
        md_lines.append(
            f"| {row['Rank']} | **{row['Algorithm']}** | {row['Paradigm']} | "
            f"**{row['PR-AUC']:.4f}** | {row['ROC-AUC']:.4f} | {row['F1-Score']:.4f} | "
            f"{row['Precision']:.4f} | {row['Recall']:.4f} | {row['TP']} | {row['FP']} | {row['FN']} | {row['Execution Time (s)']:.2f} |"
        )

    md_lines.extend([
        "",
        "## Benchmark Visualizations",
        "",
        "![10-Algorithm PR-AUC Leaderboard](../assets/charts/benchmark/s11_leaderboard_prauc.png)",
        "",
        "![PR-AUC vs. Execution Time Efficiency Frontier](../assets/charts/benchmark/s12_speed_vs_prauc.png)",
        "",
        "## Notes",
        "- **PR-AUC (Average Precision)** is the primary ranking metric; random baseline on the test set is `0.0017`.",
        "- **F1-Score, Precision, Recall, TP, FP, FN** are evaluated on the untouched Test split (`95` true frauds) using the threshold that maximized F1 on the Validation split.",
        "- Semi-supervised models (`01`–`05`) were trained exclusively on normal (`Class == 0`) training transactions (`04. Local Outlier Factor` used a `30,000`-row normal reference subsample for tractable runtime).",
    ])

    with open(LEADERBOARD_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print("\n=== FINAL LEADERBOARD (SORTED BY PR-AUC) ===")
    print(lb.to_string(index=False))
    print(f"\nSaved: {RESULTS_CSV} and {LEADERBOARD_MD}")


if __name__ == "__main__":
    main()
