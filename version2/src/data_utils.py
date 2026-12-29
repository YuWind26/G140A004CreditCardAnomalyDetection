"""Shared data loading, leakage-free preprocessing, resampling, and evaluation utilities."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "creditcard.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
CHARTS_DIR = RESULTS_DIR / "charts"

FALSE_POSITIVE_INVESTIGATION_COST_USD = 10.0


def ensure_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)


def load_and_prepare_data(
    csv_path: Path = DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    save_eda: bool = True,
) -> Dict[str, object]:
    """Load creditcard.csv, deduplicate before splitting, apply RobustScaler on train only."""
    ensure_dirs()
    raw_df = pd.read_csv(csv_path)
    raw_rows = int(len(raw_df))
    raw_fraud = int(raw_df["Class"].sum())
    dup_mask = raw_df.duplicated()
    dup_total = int(dup_mask.sum())
    dup_fraud = int(raw_df.loc[dup_mask, "Class"].sum())

    df = raw_df.drop_duplicates().reset_index(drop=True)
    dedup_rows = int(len(df))
    dedup_fraud = int(df["Class"].sum())
    dedup_legit = dedup_rows - dedup_fraud

    feature_cols = [c for c in df.columns if c != "Class"]
    X = df[feature_cols].copy()
    y = df["Class"].astype(int).values
    raw_amounts = df["Amount"].values.copy()

    indices = np.arange(len(df))
    tr_idx, te_idx = train_test_split(
        indices, test_size=test_size, stratify=y, random_state=random_state
    )

    X_train_df = X.iloc[tr_idx].copy()
    X_test_df = X.iloc[te_idx].copy()
    y_train = y[tr_idx]
    y_test = y[te_idx]
    amount_test = raw_amounts[te_idx]

    scaler = RobustScaler()
    X_train_df[["Time", "Amount"]] = scaler.fit_transform(X_train_df[["Time", "Amount"]])
    X_test_df[["Time", "Amount"]] = scaler.transform(X_test_df[["Time", "Amount"]])

    # Compute EDA summary statistics
    corrs = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
    top_neg_corr = {k: round(float(v), 4) for k, v in corrs.head(6).items()}
    top_pos_corr = {k: round(float(v), 4) for k, v in corrs.tail(6).items()}

    eda_summary = {
        "raw_rows": raw_rows,
        "raw_fraud": raw_fraud,
        "raw_legit": raw_rows - raw_fraud,
        "raw_fraud_pct": round(raw_fraud / raw_rows * 100.0, 4),
        "duplicates_removed": dup_total,
        "duplicate_fraud_rows": dup_fraud,
        "dedup_rows": dedup_rows,
        "dedup_fraud": dedup_fraud,
        "dedup_legit": dedup_legit,
        "dedup_fraud_pct": round(dedup_fraud / dedup_rows * 100.0, 4),
        "imbalance_ratio": round(dedup_legit / dedup_fraud, 2),
        "train_rows": int(len(y_train)),
        "train_fraud": int(y_train.sum()),
        "test_rows": int(len(y_test)),
        "test_fraud": int(y_test.sum()),
        "test_total_fraud_usd": round(float(amount_test[y_test == 1].sum()), 2),
        "amount_legit_mean": round(float(df.loc[df["Class"] == 0, "Amount"].mean()), 2),
        "amount_legit_median": round(float(df.loc[df["Class"] == 0, "Amount"].median()), 2),
        "amount_fraud_mean": round(float(df.loc[df["Class"] == 1, "Amount"].mean()), 2),
        "amount_fraud_median": round(float(df.loc[df["Class"] == 1, "Amount"].median()), 2),
        "amount_fraud_max": round(float(df.loc[df["Class"] == 1, "Amount"].max()), 2),
        "time_span_hours": round(float((df["Time"].max() - df["Time"].min()) / 3600.0), 2),
        "top_negative_corr": top_neg_corr,
        "top_positive_corr": top_pos_corr,
        "feature_columns": feature_cols,
    }

    if save_eda:
        with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
            json.dump(eda_summary, f, indent=2)

    return {
        "X_train": X_train_df.values.astype(np.float32),
        "X_test": X_test_df.values.astype(np.float32),
        "y_train": y_train,
        "y_test": y_test,
        "X_test_raw": X.iloc[te_idx].reset_index(drop=True),
        "amount_test": amount_test,
        "feature_cols": feature_cols,
        "scaler": scaler,
        "eda": eda_summary,
    }


def apply_resampling(
    X_train: np.ndarray,
    y_train: np.ndarray,
    strategy: str,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Apply Original / SMOTE / ADASYN strictly to training arrays."""
    t0 = time.perf_counter()
    key = strategy.lower()
    if key == "original":
        return X_train, y_train, 0.0
    if key == "smote":
        sampler = SMOTE(sampling_strategy=1.0, k_neighbors=5, random_state=random_state)
        Xr, yr = sampler.fit_resample(X_train, y_train)
        return Xr.astype(np.float32), yr, time.perf_counter() - t0
    if key == "adasyn":
        sampler = ADASYN(sampling_strategy=1.0, n_neighbors=5, random_state=random_state)
        Xr, yr = sampler.fit_resample(X_train, y_train)
        return Xr.astype(np.float32), yr, time.perf_counter() - t0
    raise ValueError(f"Unknown strategy: {strategy}")


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amount_test: np.ndarray,
    train_time: float,
    infer_time: float,
) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Compute comprehensive metrics at default (0.5) and optimal-F1 threshold plus downsampled curves."""
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    mcc = float(matthews_corrcoef(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    brier = float(brier_score_loss(y_true, y_prob))

    # Optimal F1 threshold along PR curve
    prec_curve, rec_curve, thresholds = precision_recall_curve(y_true, y_prob)
    f1_curve = (2 * prec_curve[:-1] * rec_curve[:-1]) / np.maximum(
        prec_curve[:-1] + rec_curve[:-1], 1e-12
    )
    best_idx = int(np.argmax(f1_curve)) if len(f1_curve) > 0 else 0
    best_thresh = float(thresholds[best_idx]) if len(thresholds) > 0 else 0.5
    best_f1 = float(f1_curve[best_idx]) if len(f1_curve) > 0 else f1
    best_prec = float(prec_curve[best_idx]) if len(prec_curve) > 0 else prec
    best_rec = float(rec_curve[best_idx]) if len(rec_curve) > 0 else rec

    # Financial cost analysis (at default 0.5 and at optimal threshold)
    fn_mask = (y_true == 1) & (y_pred == 0)
    missed_fraud_usd = float(amount_test[fn_mask].sum())
    fp_cost_usd = float(fp * FALSE_POSITIVE_INVESTIGATION_COST_USD)
    total_cost_usd = missed_fraud_usd + fp_cost_usd

    y_pred_opt = (y_prob >= best_thresh).astype(int)
    fp_opt = int(((y_true == 0) & (y_pred_opt == 1)).sum())
    fn_opt_usd = float(amount_test[(y_true == 1) & (y_pred_opt == 0)].sum())
    opt_cost_usd = fn_opt_usd + fp_opt * FALSE_POSITIVE_INVESTIGATION_COST_USD

    # Downsample curves to <= 200 points for compact storage & fast plotting
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
    pr_idx = np.linspace(0, len(prec_curve) - 1, min(200, len(prec_curve))).astype(int)

    metrics = {
        "PR_AUC": round(pr_auc, 5),
        "ROC_AUC": round(roc_auc, 5),
        "F1": round(f1, 5),
        "Precision": round(prec, 5),
        "Recall": round(rec, 5),
        "Specificity": round(spec, 5),
        "MCC": round(mcc, 5),
        "Balanced_Accuracy": round(bal_acc, 5),
        "Brier_Score": round(brier, 6),
        "Optimal_Threshold": round(best_thresh, 5),
        "Best_F1": round(best_f1, 5),
        "Best_Precision": round(best_prec, 5),
        "Best_Recall": round(best_rec, 5),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "Missed_Fraud_USD": round(missed_fraud_usd, 2),
        "FP_Cost_USD": round(fp_cost_usd, 2),
        "Total_Cost_USD": round(total_cost_usd, 2),
        "Opt_Total_Cost_USD": round(opt_cost_usd, 2),
        "Train_Time_Sec": round(float(train_time), 3),
        "Infer_Ms_Per_1k": round(float(infer_time / len(y_true) * 1000.0 * 1000.0), 3),
    }
    curves = {
        "fpr": fpr[roc_idx].astype(np.float32),
        "tpr": tpr[roc_idx].astype(np.float32),
        "pr_recall": rec_curve[pr_idx].astype(np.float32),
        "pr_precision": prec_curve[pr_idx].astype(np.float32),
    }
    return metrics, curves
