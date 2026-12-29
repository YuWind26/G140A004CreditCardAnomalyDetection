"""Train and benchmark all 30 basic algorithm variations (10 algorithms x 3 sampling regimes)."""
from __future__ import annotations

import json
import time
import warnings
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data_utils import (
    MODELS_DIR,
    RESULTS_DIR,
    apply_resampling,
    compute_metrics,
    load_and_prepare_data,
)

warnings.filterwarnings("ignore")

SAMPLING_STRATEGIES = ["Original", "SMOTE", "ADASYN"]


def build_base_algorithms(random_state: int = 42) -> Dict[str, object]:
    """Return the 10 base algorithms spanning linear, probabilistic, tree, bagging, boosting, and neural families."""
    return {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, solver="lbfgs", random_state=random_state
        ),
        "Gaussian Naive Bayes": GaussianNB(var_smoothing=1e-9),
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
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=random_state),
            n_estimators=50,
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
            iterations=250,
            depth=6,
            learning_rate=0.08,
            loss_function="Logloss",
            random_seed=random_state,
            thread_count=-1,
            verbose=0,
        ),
        "MLP Neural Net": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                alpha=1e-3,
                batch_size=512,
                learning_rate_init=1e-3,
                max_iter=35,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=5,
                random_state=random_state,
            )),
        ]),
    }


def extract_feature_importance(model, feature_cols):
    """Extract normalized feature importance or absolute coefficient magnitude."""
    est = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_, dtype=np.float64)
    elif hasattr(est, "coef_"):
        imp = np.abs(np.asarray(est.coef_, dtype=np.float64)).ravel()
    else:
        return None
    total = imp.sum()
    if total > 0:
        imp = imp / total
    return {col: round(float(val), 6) for col, val in zip(feature_cols, imp)}


def save_sample_transactions(X_test_raw: pd.DataFrame, y_test: np.ndarray, probs: np.ndarray):
    """Save curated real holdout transactions (fraud + legitimate) for Gradio & FastAPI demos."""
    samples = []
    fraud_idx = np.where(y_test == 1)[0]
    legit_idx = np.where(y_test == 0)[0]

    # Pick high-confidence fraud, borderline fraud, and diverse legitimate examples
    fraud_sorted = fraud_idx[np.argsort(-probs[fraud_idx])]
    chosen_fraud = [
        ("High-Confidence Fraud", int(fraud_sorted[0])),
        ("Typical Fraud", int(fraud_sorted[len(fraud_sorted) // 3])),
        ("Subtle / Borderline Fraud", int(fraud_sorted[int(len(fraud_sorted) * 0.80)])),
    ]

    legit_amounts = X_test_raw["Amount"].values[legit_idx]
    low_amt_legit = int(legit_idx[np.argmin(np.abs(legit_amounts - 19.99))])
    high_amt_legit = int(legit_idx[np.argmin(np.abs(legit_amounts - 850.0))])
    chosen_legit = [
        ("Routine Legitimate ($20)", low_amt_legit),
        ("High-Value Legitimate ($850)", high_amt_legit),
    ]

    for label, idx in chosen_fraud + chosen_legit:
        row = X_test_raw.iloc[idx].to_dict()
        row_clean = {k: round(float(v), 6) for k, v in row.items()}
        samples.append({
            "label": label,
            "true_class": int(y_test[idx]),
            "best_model_prob": round(float(probs[idx]), 6),
            "features": row_clean,
        })

    with open(MODELS_DIR / "sample_transactions.json", "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2)


def run_basic_30():
    print("=" * 80)
    print("CREDIT CARD ANOMALY DETECTION — 30 BASIC ALGORITHM VARIATIONS BENCHMARK")
    print("=" * 80)

    data = load_and_prepare_data()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    amount_test = data["amount_test"]
    feature_cols = data["feature_cols"]
    scaler = data["scaler"]

    print(
        f"Dataset deduplicated: {data['eda']['dedup_rows']:,} rows "
        f"({data['eda']['dedup_fraud']} fraud, {data['eda']['dedup_fraud_pct']}%)"
    )
    print(f"Train: {len(y_train):,} ({y_train.sum()} fraud) | Test: {len(y_test):,} ({y_test.sum()} fraud)\n")

    rows = []
    curves_store = {}
    feature_importances = {}
    trained_models = {}
    test_probs_store = {}

    for strategy in SAMPLING_STRATEGIES:
        print(f"\n--- Sampling Strategy: {strategy} ---")
        Xr, yr, resample_sec = apply_resampling(X_train, y_train, strategy)
        print(
            f"Prepared training set: shape={Xr.shape}, fraud={int(yr.sum()):,}, "
            f"legit={int((yr == 0).sum()):,} ({resample_sec:.2f}s)"
        )

        models = build_base_algorithms(random_state=42)
        for alg_name, model in models.items():
            var_id = f"{alg_name}__{strategy}"
            t0 = time.perf_counter()
            model.fit(Xr, yr)
            train_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = model.predict_proba(X_test)[:, 1]
            infer_sec = time.perf_counter() - t1

            metrics, curves = compute_metrics(y_test, probs, amount_test, train_sec, infer_sec)
            record = {
                "Variation": f"{alg_name} ({strategy})",
                "Algorithm": alg_name,
                "Sampling": strategy,
                "Resample_Sec": round(resample_sec, 3),
                **metrics,
            }
            rows.append(record)

            # Save curves
            safe_key = var_id.replace(" ", "_")
            for ck, cv in curves.items():
                curves_store[f"{safe_key}__{ck}"] = cv

            # Save feature importances for Original & SMOTE
            if strategy == "Original":
                fi = extract_feature_importance(model, feature_cols)
                if fi is not None:
                    feature_importances[alg_name] = fi

            trained_models[var_id] = model
            test_probs_store[var_id] = probs

            print(
                f"  [{len(rows):2d}/30] {alg_name:22s} | {strategy:8s} | "
                f"PR-AUC={metrics['PR_AUC']:.4f} | ROC={metrics['ROC_AUC']:.4f} | "
                f"F1={metrics['F1']:.4f} (Opt={metrics['Best_F1']:.4f}) | "
                f"P={metrics['Precision']:.3f} R={metrics['Recall']:.3f} | "
                f"Cost=${metrics['Total_Cost_USD']:,.0f} | {train_sec:.1f}s"
            )

            # Checkpoint CSV incrementally
            pd.DataFrame(rows).to_csv(RESULTS_DIR / "basic_30_results.csv", index=False)

    df_res = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_res.to_csv(RESULTS_DIR / "basic_30_results.csv", index=False)
    with open(RESULTS_DIR / "basic_30_results.json", "w", encoding="utf-8") as f:
        json.dump(df_res.to_dict(orient="records"), f, indent=2)
    with open(RESULTS_DIR / "feature_importances.json", "w", encoding="utf-8") as f:
        json.dump(feature_importances, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "basic_30_curves.npz", **curves_store)

    # Identify top models to bundle for Gradio & FastAPI serving
    best_row = df_res.iloc[0]
    best_id = f"{best_row['Algorithm']}__{best_row['Sampling']}"

    # Keep the best overall model + top 4 unique algorithms (best variation of each) for live model switcher
    serve_models = {}
    serve_meta = {}
    seen_algs = set()
    for _, r in df_res.iterrows():
        alg = r["Algorithm"]
        if alg not in seen_algs and len(serve_models) < 5:
            vid = f"{alg}__{r['Sampling']}"
            label = r["Variation"]
            serve_models[label] = trained_models[vid]
            serve_meta[label] = {
                "algorithm": alg,
                "sampling": r["Sampling"],
                "pr_auc": float(r["PR_AUC"]),
                "roc_auc": float(r["ROC_AUC"]),
                "f1": float(r["F1"]),
                "best_f1": float(r["Best_F1"]),
                "optimal_threshold": float(r["Optimal_Threshold"]),
                "precision": float(r["Precision"]),
                "recall": float(r["Recall"]),
            }
            seen_algs.add(alg)

    bundle = {
        "best_model_name": best_row["Variation"],
        "models": serve_models,
        "metadata": serve_meta,
        "scaler": scaler,
        "feature_cols": feature_cols,
    }
    joblib.dump(bundle, MODELS_DIR / "model_bundle.joblib", compress=3)
    save_sample_transactions(data["X_test_raw"], y_test, test_probs_store[best_id])

    print("\n" + "=" * 80)
    print(f"TOP 5 MODELS BY PR-AUC (Best: {best_row['Variation']} | PR-AUC={best_row['PR_AUC']:.4f})")
    print(df_res[["Variation", "PR_AUC", "ROC_AUC", "F1", "Best_F1", "Precision", "Recall", "Total_Cost_USD"]].head(10).to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    run_basic_30()
