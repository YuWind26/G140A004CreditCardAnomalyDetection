"""Generate 16 publication-grade, 300-DPI charts from real experimental outputs."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_utils import CHARTS_DIR, DATA_PATH, RESULTS_DIR, ensure_dirs

# Cohesive editorial visual palette (non-generic, high contrast)
NAVY = "#0F172A"
SLATE = "#475569"
LIGHT_SLATE = "#CBD5E1"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
CRIMSON = "#DC2626"
VIOLET = "#7C3AED"
BG_WHITE = "#FFFFFF"
GRID_COLOR = "#E2E8F0"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#94A3B8",
    "axes.linewidth": 0.9,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "figure.facecolor": BG_WHITE,
    "axes.facecolor": BG_WHITE,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": BG_WHITE,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.6, color=GRID_COLOR)
        ax.set_axisbelow(True)


def generate_eda_charts(df: pd.DataFrame, eda: dict):
    # 01: Class imbalance + Amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    counts = [eda["dedup_legit"], eda["dedup_fraud"]]
    bars = axes[0].bar(["Legitimate (0)", "Fraudulent (1)"], counts, color=[BLUE, CRIMSON], width=0.52, edgecolor=NAVY, linewidth=0.7)
    axes[0].set_yscale("log")
    axes[0].set_ylim(100, 700000)
    axes[0].set_ylabel("Transaction Count (Log Scale)")
    axes[0].set_title(f"Extreme Class Imbalance ({eda['imbalance_ratio']:.0f} : 1 Ratio)")
    style_ax(axes[0], "y")
    for b, c in zip(bars, counts):
        pct = c / eda["dedup_rows"] * 100
        axes[0].text(b.get_x() + b.get_width() / 2, c * 1.25, f"{c:,}\n({pct:.3f}%)", ha="center", va="bottom", fontweight="bold", color=NAVY, fontsize=9.5)

    legit_amt = np.log1p(df.loc[df["Class"] == 0, "Amount"].values)
    fraud_amt = np.log1p(df.loc[df["Class"] == 1, "Amount"].values)
    axes[1].hist(legit_amt, bins=45, density=True, alpha=0.55, color=BLUE, label=f"Legitimate (median=${eda['amount_legit_median']:.2f})")
    axes[1].hist(fraud_amt, bins=35, density=True, alpha=0.65, color=CRIMSON, label=f"Fraud (median=${eda['amount_fraud_median']:.2f}, mean=${eda['amount_fraud_mean']:.2f})")
    axes[1].set_xlabel("log(1 + Transaction Amount in EUR/USD)")
    axes[1].set_ylabel("Probability Density")
    axes[1].set_title("Transaction Amount Distribution by Class")
    axes[1].legend(frameon=True, facecolor=BG_WHITE, edgecolor=LIGHT_SLATE, fontsize=9)
    style_ax(axes[1], "y")

    fig.tight_layout(pad=2.0)
    fig.savefig(CHARTS_DIR / "01_eda_class_imbalance_amount.png")
    plt.close(fig)

    # 02: Feature correlations with Class
    corrs = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    colors = [CRIMSON if v < 0 else TEAL for v in corrs.values]
    ax.barh(corrs.index, corrs.values, color=colors, height=0.72, edgecolor=NAVY, linewidth=0.4)
    ax.axvline(0, color=NAVY, linewidth=1.0)
    ax.set_xlabel("Pearson Correlation with Fraud Label (Class)")
    ax.set_title("Feature-Target Linear Correlation Across All 30 Predictors")
    style_ax(ax, "x")
    for idx, (feat, val) in enumerate(corrs.items()):
        if abs(val) >= 0.12:
            offset = -0.008 if val < 0 else 0.008
            ha = "right" if val < 0 else "left"
            ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold", color=NAVY)
    ax.set_xlim(corrs.min() - 0.06, corrs.max() + 0.06)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_eda_feature_correlations.png")
    plt.close(fig)

    # 03: Temporal pattern over 48 hours
    hours = (df["Time"] // 3600).astype(int)
    hourly = df.groupby(hours)["Class"].agg(["count", "sum"]).reset_index()
    hourly["fraud_rate_pct"] = hourly["sum"] / hourly["count"] * 100.0

    fig, ax1 = plt.subplots(figsize=(12, 4.6))
    ax1.bar(hourly["Time"], hourly["count"], color="#CBD5E1", alpha=0.85, label="Total Transactions / Hour", width=0.8)
    ax1.set_xlabel("Elapsed Time (Hours Across 48-Hour Window)")
    ax1.set_ylabel("Total Transactions", color=SLATE)
    ax1.set_title("Circadian Transaction Volume vs. Hourly Fraud Prevalence Spike")
    style_ax(ax1, "y")

    ax2 = ax1.twinx()
    ax2.plot(hourly["Time"], hourly["fraud_rate_pct"], color=CRIMSON, marker="o", markersize=4, linewidth=2.0, label="Fraud Rate (%)")
    ax2.set_ylabel("Hourly Fraud Rate (%)", color=CRIMSON)
    ax2.tick_params(axis="y", colors=CRIMSON)
    ax2.spines["top"].set_visible(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", frameon=True, facecolor=BG_WHITE)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_eda_time_fraud_pattern.png")
    plt.close(fig)


def generate_basic30_charts(df_b: pd.DataFrame, curves_npz, feat_imp: dict, eda: dict):
    alg_order = (
        df_b.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=False).index.tolist()
    )
    samp_order = ["Original", "SMOTE", "ADASYN"]

    # 04: PR-AUC Heatmap (10 x 3)
    piv_pr = df_b.pivot(index="Algorithm", columns="Sampling", values="PR_AUC").loc[alg_order, samp_order]
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    sns.heatmap(piv_pr, annot=True, fmt=".4f", cmap="YlGnBu", linewidths=0.8, linecolor="white", vmin=0.0, vmax=0.90, cbar_kws={"label": "PR-AUC (Average Precision)"}, ax=ax)
    ax.set_title("30 Basic Variations: PR-AUC Matrix (10 Algorithms × 3 Sampling Regimes)")
    ax.set_xlabel("Training Sampling Regime")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_basic30_prauc_heatmap.png")
    plt.close(fig)

    # 05: Default F1 vs Optimal-Threshold F1 side-by-side heatmaps
    piv_f1 = df_b.pivot(index="Algorithm", columns="Sampling", values="F1").loc[alg_order, samp_order]
    piv_bf1 = df_b.pivot(index="Algorithm", columns="Sampling", values="Best_F1").loc[alg_order, samp_order]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.0), sharey=True)
    sns.heatmap(piv_f1, annot=True, fmt=".4f", cmap="RdYlGn", linewidths=0.8, linecolor="white", vmin=0.0, vmax=0.90, ax=axes[0], cbar_kws={"label": "F1 @ Default 0.50"})
    axes[0].set_title("F1-Score at Default Threshold (0.50)")
    axes[0].set_xlabel("Sampling Regime")
    axes[0].set_ylabel("")

    sns.heatmap(piv_bf1, annot=True, fmt=".4f", cmap="RdYlGn", linewidths=0.8, linecolor="white", vmin=0.0, vmax=0.90, ax=axes[1], cbar_kws={"label": "Optimal F1 (Threshold-Tuned)"})
    axes[1].set_title("Optimal F1-Score After Threshold Calibration")
    axes[1].set_xlabel("Sampling Regime")
    axes[1].set_ylabel("")
    fig.suptitle("Prior-Shift Effect: Default 0.50 Threshold Penalizes SMOTE/ADASYN Precision Until Recalibrated", fontweight="bold", y=1.02, color=NAVY)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_basic30_f1_vs_bestf1_heatmap.png")
    plt.close(fig)

    # 06: Precision-Recall shift across Original -> SMOTE -> ADASYN
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    palette = {"Original": NAVY, "SMOTE": TEAL, "ADASYN": AMBER}
    markers = {"Original": "o", "SMOTE": "s", "ADASYN": "^"}
    for alg in alg_order:
        sub = df_b[df_b["Algorithm"] == alg].set_index("Sampling")
        o, s, a = sub.loc["Original"], sub.loc["SMOTE"], sub.loc["ADASYN"]
        ax.plot([o["Recall"], s["Recall"]], [o["Precision"], s["Precision"]], color="#94A3B8", linestyle="-", linewidth=1.1, alpha=0.7)
        ax.plot([o["Recall"], a["Recall"]], [o["Precision"], a["Precision"]], color="#CBD5E1", linestyle="--", linewidth=1.0, alpha=0.7)

    for samp in samp_order:
        sub = df_b[df_b["Sampling"] == samp]
        ax.scatter(sub["Recall"], sub["Precision"], c=palette[samp], marker=markers[samp], s=95, label=samp, edgecolor="white", linewidth=0.8, zorder=4)

    for alg in alg_order:
        o = df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == "Original")].iloc[0]
        ax.annotate(alg, (o["Recall"], o["Precision"]), textcoords="offset points", xytext=(6, 4), fontsize=8.2, color=NAVY, fontweight="bold")

    ax.set_xlabel("Recall (Sensitivity @ 0.50)")
    ax.set_ylabel("Precision (@ 0.50)")
    ax.set_title("Precision–Recall Trade-Off Shift Induced by SMOTE and ADASYN")
    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(-0.02, 1.05)
    ax.legend(title="Sampling Regime", frameon=True, facecolor=BG_WHITE)
    style_ax(ax, "both")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "06_basic30_precision_recall_shift.png")
    plt.close(fig)

    # 07: Top 15 ranking lollipop/bar chart
    top15 = df_b.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    bar_colors = [NAVY if s == "Original" else (TEAL if s == "SMOTE" else AMBER) for s in top15["Sampling"]]
    bars = ax.barh(top15["Variation"], top15["PR_AUC"], color=bar_colors, height=0.68, edgecolor="white")
    for b, (_, r) in zip(bars, top15.iterrows()):
        ax.text(r["PR_AUC"] + 0.008, b.get_y() + b.get_height() / 2, f"PR-AUC={r['PR_AUC']:.4f}  |  Opt-F1={r['Best_F1']:.4f}", va="center", fontsize=8.5, color=NAVY, fontweight="bold")
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("PR-AUC (Average Precision on Unseen Holdout Test Set)")
    ax.set_title("Top 15 Performing Variations Out of 30 Basic Models", pad=22)
    style_ax(ax, "x")
    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(color=NAVY, label="Original"), Patch(color=TEAL, label="SMOTE"), Patch(color=AMBER, label="ADASYN")],
        loc="upper right", bbox_to_anchor=(1.0, 1.07), ncol=3, frameon=True, fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "07_basic30_top12_ranking.png")
    plt.close(fig)

    # 08: Dual ROC & PR curves for top 6 unique algorithms
    top6_unique = []
    seen = set()
    for _, r in df_b.iterrows():
        if r["Algorithm"] not in seen:
            top6_unique.append(r)
            seen.add(r["Algorithm"])
        if len(top6_unique) == 6:
            break

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    line_colors = [CRIMSON, BLUE, TEAL, AMBER, VIOLET, NAVY]
    for color, r in zip(line_colors, top6_unique):
        key = f"{r['Algorithm']}__{r['Sampling']}".replace(" ", "_")
        axes[0].plot(curves_npz[f"{key}__fpr"], curves_npz[f"{key}__tpr"], color=color, linewidth=2.0, label=f"{r['Variation']} (AUC={r['ROC_AUC']:.4f})")
        axes[1].plot(curves_npz[f"{key}__pr_recall"], curves_npz[f"{key}__pr_precision"], color=color, linewidth=2.0, label=f"{r['Variation']} (AP={r['PR_AUC']:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, linewidth=1)
    axes[0].set_title("ROC Curves — Top 6 Distinct Algorithms")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.3, frameon=True)
    style_ax(axes[0], "both")

    baseline_pr = eda["test_fraud"] / eda["test_rows"]
    axes[1].axhline(baseline_pr, color=SLATE, linestyle=":", linewidth=1.2, label=f"No-Skill Baseline ({baseline_pr:.4f})")
    axes[1].set_title("Precision–Recall Curves — Top 6 Distinct Algorithms")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.3, frameon=True)
    style_ax(axes[1], "both")

    fig.tight_layout(pad=2.0)
    fig.savefig(CHARTS_DIR / "08_basic30_roc_pr_curves.png")
    plt.close(fig)

    # 09: Confusion Matrices for Top-2 Algorithms across Original / SMOTE / ADASYN
    top2_algs = alg_order[:2]
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
    for i, alg in enumerate(top2_algs):
        for j, samp in enumerate(samp_order):
            row = df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == samp)].iloc[0]
            cm = np.array([[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]])
            sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=axes[i, j], annot_kws={"size": 11, "weight": "bold"}, linewidths=1, linecolor="white")
            axes[i, j].set_title(f"{alg} — {samp}\nPR-AUC={row['PR_AUC']:.4f} | F1={row['F1']:.3f}", fontsize=10, fontweight="bold")
            axes[i, j].set_xticklabels(["Pred Legit", "Pred Fraud"], fontsize=9)
            axes[i, j].set_yticklabels(["True Legit", "True Fraud"], fontsize=9, rotation=0)
    fig.suptitle("Confusion Matrices of Top 2 Ensembles Across All Three Sampling Regimes (Default Threshold 0.50)", fontweight="bold", y=1.01, color=NAVY)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "09_basic30_confusion_matrices.png")
    plt.close(fig)

    # 10: Financial Cost Comparison
    top12_cost = df_b.sort_values("Opt_Total_Cost_USD").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    y_pos = np.arange(len(top12_cost))
    h = 0.36
    ax.barh(y_pos + h / 2, top12_cost["Total_Cost_USD"], height=h, color="#94A3B8", label="Default Threshold (0.50) Cost")
    ax.barh(y_pos - h / 2, top12_cost["Opt_Total_Cost_USD"], height=h, color=TEAL, label="Optimal-F1 Threshold Cost")
    ax.axvline(eda["test_total_fraud_usd"], color=CRIMSON, linestyle="--", linewidth=1.6, label=f"No-Model Fraud Loss (${eda['test_total_fraud_usd']:,.0f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12_cost["Variation"])
    ax.set_xlabel("Total Holdout Financial Cost (Missed Fraud USD + $10 × False Positives)")
    ax.set_title("Economic Impact Analysis: Top 12 Most Cost-Effective Models on Holdout Test Set")
    for idx, (_, r) in enumerate(top12_cost.iterrows()):
        ax.text(r["Opt_Total_Cost_USD"] + 150, idx - h / 2, f"${r['Opt_Total_Cost_USD']:,.0f}", va="center", fontsize=8.3, color=NAVY, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    style_ax(ax, "x")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "10_basic30_financial_cost.png")
    plt.close(fig)

    # 11: Speed vs PR-AUC Pareto plot
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for samp in samp_order:
        sub = df_b[df_b["Sampling"] == samp]
        sizes = np.clip(sub["Infer_Ms_Per_1k"] * 8, 40, 320)
        ax.scatter(sub["Train_Time_Sec"], sub["PR_AUC"], s=sizes, c=palette[samp], marker=markers[samp], alpha=0.85, edgecolor=NAVY, linewidth=0.7, label=samp)

    # Label standout points
    for _, r in df_b.head(6).iterrows():
        ax.annotate(r["Variation"], (r["Train_Time_Sec"], r["PR_AUC"]), textcoords="offset points", xytext=(6, 4), fontsize=8.0, color=NAVY)
    ax.set_xscale("log")
    ax.set_xlabel("Training Time (Seconds, Log Scale)")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_title("Efficiency Pareto Frontier: Training Latency vs. PR-AUC (Bubble Size ∝ Inference Latency)")
    ax.legend(title="Sampling", loc="lower right", frameon=True)
    style_ax(ax, "both")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "11_basic30_speed_vs_prauc.png")
    plt.close(fig)

    # 12: Feature importance consensus across tree ensembles
    tree_keys = [k for k in ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "Extra Trees"] if k in feat_imp]
    if tree_keys:
        fi_df = pd.DataFrame({k: feat_imp[k] for k in tree_keys})
        fi_df["Mean"] = fi_df.mean(axis=1)
        top_feats = fi_df.sort_values("Mean", ascending=False).head(12).drop(columns=["Mean"])

        fig, ax = plt.subplots(figsize=(11, 5.8))
        top_feats.iloc[::-1].plot(kind="barh", stacked=False, width=0.8, ax=ax, color=[NAVY, TEAL, BLUE, AMBER, VIOLET][:len(tree_keys)])
        ax.set_xlabel("Normalized Feature Importance Share")
        ax.set_title("Multi-Ensemble Feature Importance Consensus (Top 12 Predictors)")
        ax.legend(title="Ensemble Model", frameon=True, loc="lower right")
        style_ax(ax, "x")
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "12_feature_importance_consensus.png")
        plt.close(fig)


def generate_advanced_dr_charts(df_adv: pd.DataFrame, df_b: pd.DataFrame, dr_meta: dict, emb_npz):
    # 13: PCA Scree plot
    evr = np.array(dr_meta["pca_explained_variance_ratio"]) * 100
    cum = np.array(dr_meta["pca_cumulative_variance"]) * 100
    comps = np.arange(1, len(evr) + 1)

    fig, ax1 = plt.subplots(figsize=(11, 4.8))
    ax1.bar(comps, evr, color=BLUE, alpha=0.75, label="Individual Explained Variance (%)")
    ax1.set_xlabel("Principal Component Index")
    ax1.set_ylabel("Individual Variance (%)", color=BLUE)
    ax1.set_title("PCA Scree Plot: Flat Eigenspectrum Confirms V1–V28 Are Pre-Orthogonalized Components")
    style_ax(ax1, "y")

    ax2 = ax1.twinx()
    ax2.plot(comps, cum, color=CRIMSON, marker="o", markersize=4, linewidth=2.0, label="Cumulative Explained Variance (%)")
    ax2.axhline(50, color=SLATE, linestyle=":", alpha=0.7)
    ax2.axvline(10, color=AMBER, linestyle="--", alpha=0.8, label=f"PCA-10D ({cum[9]:.1f}%)")
    ax2.axvline(15, color=TEAL, linestyle="--", alpha=0.8, label=f"PCA-15D ({cum[14]:.1f}%)")
    ax2.set_ylabel("Cumulative Variance (%)", color=CRIMSON)
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "13_dr_pca_scree.png")
    plt.close(fig)

    # 14: 3-panel 2D manifold embeddings
    y_vis = emb_npz["y_vis"]
    legit_m = y_vis == 0
    fraud_m = y_vis == 1
    panels = [
        ("PCA-2D (Linear Projection)", emb_npz["pca_2d"]),
        (f"Parametric t-SNE-2D (Out-of-Sample R²={dr_meta['tsne_encoder_r2']:.2f})", emb_npz["tsne_2d"]),
        ("UMAP-2D (Non-Linear Manifold)", emb_npz["umap_2d"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for ax, (title, coords) in zip(axes, panels):
        ax.scatter(coords[legit_m, 0], coords[legit_m, 1], c="#94A3B8", s=6, alpha=0.35, label="Legitimate (4,000 sample)")
        ax.scatter(coords[fraud_m, 0], coords[fraud_m, 1], c=CRIMSON, s=26, alpha=0.92, edgecolor="white", linewidth=0.4, label=f"Fraud (all {int(fraud_m.sum())} test cases)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Dim 1")
        ax.set_ylabel("Dim 2")
        style_ax(ax, "both")
    axes[0].legend(loc="upper right", fontsize=8.3, frameon=True)
    fig.suptitle("Held-Out Test Set Manifold Geometry: PCA vs. Parametric t-SNE vs. UMAP", fontweight="bold", y=1.02, color=NAVY)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "14_dr_2d_manifolds.png")
    plt.close(fig)

    # 15: Grouped bar comparison — 30D Baseline vs DR Methods across Top 4 Algorithms
    top_algs = df_adv["Algorithm"].unique().tolist()
    dr_order = ["30D Original", "PCA-15D", "PCA-10D", "UMAP-10D", "UMAP-2D", "t-SNE-2D (Parametric)", "PCA-2D"]
    rows_cmp = []
    for alg in top_algs:
        b_pr = float(df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == "Original")]["PR_AUC"].iloc[0])
        rows_cmp.append({"Algorithm": alg, "Representation": "30D Original", "PR_AUC": b_pr})
    for _, r in df_adv.iterrows():
        rows_cmp.append({"Algorithm": r["Algorithm"], "Representation": r["DR_Method"], "PR_AUC": r["PR_AUC"]})
    cmp_df = pd.DataFrame(rows_cmp)
    piv_cmp = cmp_df.pivot(index="Representation", columns="Algorithm", values="PR_AUC").reindex([d for d in dr_order if d in cmp_df["Representation"].unique()])

    fig, ax = plt.subplots(figsize=(12.2, 5.6))
    piv_cmp.plot(kind="bar", ax=ax, width=0.76, color=[NAVY, TEAL, BLUE, AMBER][:len(top_algs)], edgecolor="white")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_xlabel("")
    ax.set_title("Impact of Dimensionality Reduction (PCA, t-SNE, UMAP) Across Top 4 Classifiers")
    ax.set_ylim(0, 0.98)
    plt.xticks(rotation=20, ha="right")
    ax.legend(title="Classifier", frameon=True, ncol=4, loc="upper right")
    style_ax(ax, "y")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.5, padding=2, rotation=90)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "15_dr_performance_comparison.png")
    plt.close(fig)

    # 16: Delta PR-AUC heatmap
    piv_delta = df_adv.pivot(index="DR_Method", columns="Algorithm", values="Delta_PR_AUC")
    order_present = [d for d in ["PCA-15D", "PCA-10D", "UMAP-10D", "UMAP-2D", "t-SNE-2D (Parametric)", "PCA-2D"] if d in piv_delta.index]
    piv_delta = piv_delta.loc[order_present]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    sns.heatmap(piv_delta, annot=True, fmt="+.4f", cmap="RdYlGn", center=0.0, linewidths=0.8, linecolor="white", ax=ax, cbar_kws={"label": "Δ PR-AUC vs. 30D Original Baseline"})
    ax.set_title("Dimensionality Reduction Trade-Off: Change in PR-AUC Relative to Full 30D Features")
    ax.set_xlabel("Top-Performing Classifier")
    ax.set_ylabel("Dimensionality Reduction Representation")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "16_dr_delta_heatmap.png")
    plt.close(fig)


def generate_all_charts():
    ensure_dirs()
    df_raw = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    with open(RESULTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda = json.load(f)
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv")
    curves_npz = np.load(RESULTS_DIR / "basic_30_curves.npz")
    with open(RESULTS_DIR / "feature_importances.json", encoding="utf-8") as f:
        feat_imp = json.load(f)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv")
    with open(RESULTS_DIR / "dr_metadata.json", encoding="utf-8") as f:
        dr_meta = json.load(f)
    emb_npz = np.load(RESULTS_DIR / "dr_embeddings_2d.npz")

    generate_eda_charts(df_raw, eda)
    generate_basic30_charts(df_b, curves_npz, feat_imp, eda)
    generate_advanced_dr_charts(df_adv, df_b, dr_meta, emb_npz)
    print(f"Generated 16 publication charts in {CHARTS_DIR}")


if __name__ == "__main__":
    generate_all_charts()
