"""Advanced experiments: PCA, Parametric t-SNE, and UMAP paired with top-performing algorithms."""
from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(__file__).resolve().parent.parent / ".numba_cache"))

import joblib
import numpy as np
import pandas as pd
import umap
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.manifold import TSNE
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data_utils import MODELS_DIR, RESULTS_DIR, compute_metrics, load_and_prepare_data

warnings.filterwarnings("ignore")


def get_top_algorithm_factories(top_names: List[str], random_state: int = 42) -> Dict[str, callable]:
    """Map algorithm names to clean factory functions for advanced DR pipelines."""
    registry = {
        "XGBoost": lambda: XGBClassifier(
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
        "LightGBM": lambda: LGBMClassifier(
            n_estimators=200,
            num_leaves=31,
            learning_rate=0.06,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        ),
        "CatBoost": lambda: CatBoostClassifier(
            iterations=250,
            depth=6,
            learning_rate=0.08,
            loss_function="Logloss",
            random_seed=random_state,
            thread_count=-1,
            verbose=0,
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100,
            max_depth=18,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "Extra Trees": lambda: ExtraTreesClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=random_state,
        ),
        "MLP Neural Net": lambda: Pipeline([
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
    selected = {}
    for name in top_names:
        if name in registry:
            selected[name] = registry[name]
        if len(selected) == 4:
            break
    # Fallback fill if fewer than 4
    for name, fn in registry.items():
        if len(selected) == 4:
            break
        if name not in selected:
            selected[name] = fn
    return selected


def build_stratified_anchor(
    X_train: np.ndarray, y_train: np.ndarray, n_legit: int, random_state: int = 42
):
    """Retain 100% of training fraud points plus a stratified random subset of legitimate points."""
    rng = np.random.default_rng(random_state)
    fraud_idx = np.where(y_train == 1)[0]
    legit_idx = np.where(y_train == 0)[0]
    chosen_legit = rng.choice(legit_idx, size=min(n_legit, len(legit_idx)), replace=False)
    idx = np.concatenate([fraud_idx, chosen_legit])
    rng.shuffle(idx)
    return X_train[idx], y_train[idx], idx


def run_advanced_dr():
    print("=" * 80)
    print("ADVANCED EXPERIMENTS — PCA, PARAMETRIC t-SNE, AND UMAP + TOP 4 ALGORITHMS")
    print("=" * 80)

    basic_df = pd.read_csv(RESULTS_DIR / "basic_30_results.csv")
    # Pick top 4 distinct algorithms by best Original or overall PR-AUC
    top_algs = (
        basic_df.groupby("Algorithm")["PR_AUC"]
        .max()
        .sort_values(ascending=False)
        .index.tolist()
    )
    factories = get_top_algorithm_factories(top_algs)
    print("Selected Top 4 Algorithms from Basic Benchmark:", list(factories.keys()))

    data = load_and_prepare_data(save_eda=False)
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    amount_test = data["amount_test"]

    # Standardize all 30 features strictly on training set for distance/variance-based DR
    std_scaler = StandardScaler()
    X_tr_s = std_scaler.fit_transform(X_train).astype(np.float32)
    X_te_s = std_scaler.transform(X_test).astype(np.float32)

    dr_datasets = {}
    dr_times = {}
    dr_meta = {}

    # 1. PCA (Full spectrum variance + 15D + 10D + 2D)
    print("\n[1/3] Running PCA...")
    t0 = time.perf_counter()
    pca_full = PCA(n_components=30, random_state=42).fit(X_tr_s)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    dr_meta["pca_explained_variance_ratio"] = [round(float(v), 5) for v in pca_full.explained_variance_ratio_]
    dr_meta["pca_cumulative_variance"] = [round(float(v), 5) for v in cum_var]

    for n_comp in [15, 10, 2]:
        tc = time.perf_counter()
        pca = PCA(n_components=n_comp, random_state=42)
        Z_tr = pca.fit_transform(X_tr_s).astype(np.float32)
        Z_te = pca.transform(X_te_s).astype(np.float32)
        elapsed = time.perf_counter() - tc
        key = f"PCA-{n_comp}D"
        dr_datasets[key] = (Z_tr, Z_te)
        dr_times[key] = round(elapsed, 3)
        print(f"  {key}: cum_var={pca.explained_variance_ratio_.sum()*100:.2f}% | {elapsed:.2f}s")
    pca_2d_model = PCA(n_components=2, random_state=42).fit(X_tr_s)

    # 2. Parametric t-SNE (2D, leakage-free via train-only anchor + MLP out-of-sample encoder)
    print("\n[2/3] Running Leakage-Free Parametric t-SNE (2D)...")
    t0 = time.perf_counter()
    X_anchor_tsne, y_anchor_tsne, _ = build_stratified_anchor(X_tr_s, y_train, n_legit=8000, random_state=42)
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        max_iter=750,
        random_state=42,
    )
    Z_anchor_tsne = tsne.fit_transform(X_anchor_tsne)
    tsne_encoder = MLPRegressor(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        alpha=1e-3,
        batch_size=256,
        max_iter=60,
        early_stopping=True,
        random_state=42,
    )
    tsne_encoder.fit(X_anchor_tsne, Z_anchor_tsne)
    encoder_r2 = float(tsne_encoder.score(X_anchor_tsne, Z_anchor_tsne))
    Z_tr_tsne = tsne_encoder.predict(X_tr_s).astype(np.float32)
    Z_te_tsne = tsne_encoder.predict(X_te_s).astype(np.float32)
    tsne_elapsed = time.perf_counter() - t0
    dr_datasets["t-SNE-2D (Parametric)"] = (Z_tr_tsne, Z_te_tsne)
    dr_times["t-SNE-2D (Parametric)"] = round(tsne_elapsed, 3)
    dr_meta["tsne_anchor_size"] = int(len(X_anchor_tsne))
    dr_meta["tsne_encoder_r2"] = round(encoder_r2, 4)
    print(f"  t-SNE-2D (Parametric): anchor={len(X_anchor_tsne)}, encoder_R2={encoder_r2:.4f} | {tsne_elapsed:.2f}s")

    # 3. UMAP (10D for classification + 2D for classification & manifold visualization)
    print("\n[3/3] Running UMAP (10D & 2D)...")
    X_anchor_umap, _, _ = build_stratified_anchor(X_tr_s, y_train, n_legit=12000, random_state=42)
    umap_2d_model = None
    for n_comp in [10, 2]:
        t0 = time.perf_counter()
        reducer = umap.UMAP(
            n_components=n_comp,
            n_neighbors=15,
            min_dist=0.1,
            metric="euclidean",
            random_state=42,
            low_memory=True,
        )
        reducer.fit(X_anchor_umap)
        Z_tr_u = reducer.transform(X_tr_s).astype(np.float32)
        Z_te_u = reducer.transform(X_te_s).astype(np.float32)
        u_elapsed = time.perf_counter() - t0
        key = f"UMAP-{n_comp}D"
        dr_datasets[key] = (Z_tr_u, Z_te_u)
        dr_times[key] = round(u_elapsed, 3)
        if n_comp == 2:
            umap_2d_model = reducer
        print(f"  {key}: anchor={len(X_anchor_umap)} | {u_elapsed:.2f}s")

    # Save 2D visualization embeddings of the test set (all test fraud + 4,000 random test legit)
    rng = np.random.default_rng(42)
    te_fraud = np.where(y_test == 1)[0]
    te_legit = rng.choice(np.where(y_test == 0)[0], size=4000, replace=False)
    vis_idx = np.concatenate([te_fraud, te_legit])
    np.savez_compressed(
        RESULTS_DIR / "dr_embeddings_2d.npz",
        y_vis=y_test[vis_idx],
        pca_2d=dr_datasets["PCA-2D"][1][vis_idx],
        tsne_2d=dr_datasets["t-SNE-2D (Parametric)"][1][vis_idx],
        umap_2d=dr_datasets["UMAP-2D"][1][vis_idx],
    )

    # Evaluate every DR representation paired with the Top 4 classifiers
    rows = []
    curves_store = {}
    print("\n--- Evaluating Dimensionality Reduction x Top 4 Classifiers ---")
    for dr_name, (Z_tr, Z_te) in dr_datasets.items():
        n_dims = Z_tr.shape[1]
        for alg_name, factory in factories.items():
            model = factory()
            t0 = time.perf_counter()
            model.fit(Z_tr, y_train)
            train_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            probs = model.predict_proba(Z_te)[:, 1]
            infer_sec = time.perf_counter() - t1

            metrics, curves = compute_metrics(y_test, probs, amount_test, train_sec, infer_sec)
            # Compare vs same algorithm's Original 30D baseline
            orig_match = basic_df[
                (basic_df["Algorithm"] == alg_name) & (basic_df["Sampling"] == "Original")
            ]
            orig_pr_auc = float(orig_match["PR_AUC"].iloc[0]) if len(orig_match) > 0 else np.nan
            delta_pr_auc = round(metrics["PR_AUC"] - orig_pr_auc, 5)

            record = {
                "Pipeline": f"{dr_name} + {alg_name}",
                "DR_Method": dr_name,
                "Dimensions": int(n_dims),
                "Algorithm": alg_name,
                "DR_Fit_Transform_Sec": dr_times[dr_name],
                "Baseline_30D_PR_AUC": round(orig_pr_auc, 5),
                "Delta_PR_AUC": delta_pr_auc,
                **metrics,
            }
            rows.append(record)
            safe_key = f"{dr_name}__{alg_name}".replace(" ", "_").replace("(", "").replace(")", "")
            for ck, cv in curves.items():
                curves_store[f"{safe_key}__{ck}"] = cv

            print(
                f"  {dr_name:22s} + {alg_name:14s} | PR-AUC={metrics['PR_AUC']:.4f} "
                f"(Δ={delta_pr_auc:+.4f}) | ROC={metrics['ROC_AUC']:.4f} | "
                f"F1={metrics['F1']:.4f} | {train_sec:.1f}s"
            )

    df_adv = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_adv.to_csv(RESULTS_DIR / "advanced_dr_results.csv", index=False)
    with open(RESULTS_DIR / "advanced_dr_results.json", "w", encoding="utf-8") as f:
        json.dump(df_adv.to_dict(orient="records"), f, indent=2)
    with open(RESULTS_DIR / "dr_metadata.json", "w", encoding="utf-8") as f:
        json.dump(dr_meta, f, indent=2)
    np.savez_compressed(RESULTS_DIR / "advanced_dr_curves.npz", **curves_store)

    # Save 2D projection bundle for interactive Gradio embedding visualization
    joblib.dump(
        {
            "std_scaler": std_scaler,
            "pca_2d": pca_2d_model,
            "tsne_encoder": tsne_encoder,
            "umap_2d": umap_2d_model,
        },
        MODELS_DIR / "dr_2d_projectors.joblib",
        compress=3,
    )

    print("\n" + "=" * 80)
    print("TOP 10 ADVANCED DR PIPELINES BY PR-AUC")
    print(df_adv[["Pipeline", "Dimensions", "PR_AUC", "Delta_PR_AUC", "ROC_AUC", "F1", "Best_F1"]].head(10).to_string(index=False))
    print("=" * 80)


if __name__ == "__main__":
    run_advanced_dr()
