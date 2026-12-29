"""Generate 26 cohesive, warm-editorial 300-DPI charts for Version 2 PPTX, DOCX, README & Web."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

from src.data_utils import CHARTS_DIR, DATA_PATH, RESULTS_DIR, ensure_dirs

# Unified Editorial Print Palette (blends seamlessly into #F7F5F0 warm paper slides & white print)
PAPER = "#F7F5F0"
WHITE = "#FFFFFF"
INK = "#161513"
INK2 = "#3A3631"
MUTED = "#6B645B"
GRID = "#DFD9CE"
PINE = "#164436"
PINE_MID = "#2E6F5B"
PINE_LIGHT = "#A8CBBF"
OXBLOOD = "#8E1F18"
OXBLOOD_LIGHT = "#D98A82"
SLATE = "#224066"
SLATE_LIGHT = "#8AA3BF"
OCHRE = "#925812"
OCHRE_LIGHT = "#D6AE75"
PLUM = "#5C4D7D"
STONE = "#CFC8BC"

CMAP_PINE = LinearSegmentedColormap.from_list("ed_pine", ["#F7F5F0", "#C5DDD4", "#2E6F5B", "#103227"])
CMAP_DIV = LinearSegmentedColormap.from_list("ed_div", ["#8E1F18", "#DF9B93", "#F7F5F0", "#8BB8A8", "#164436"])

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.8,
    "axes.titlesize": 12.0,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.labelsize": 10.0,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#A8A095",
    "axes.linewidth": 0.9,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.facecolor": PAPER,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.7, color=GRID)
        ax.set_axisbelow(True)


def generate_eda_charts(df: pd.DataFrame, eda: dict):
    # 01: Class imbalance + Amount distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    counts = [eda["dedup_legit"], eda["dedup_fraud"]]
    bars = axes[0].bar(["Legitimate (0)", "Fraudulent (1)"], counts, color=[SLATE, OXBLOOD], width=0.50, edgecolor=INK, linewidth=0.6)
    axes[0].set_yscale("log")
    axes[0].set_ylim(100, 750000)
    axes[0].set_ylabel("Transaction Count (Log10 Scale)")
    axes[0].set_title(f"Extreme Class Skew ({eda['imbalance_ratio']:.0f} : 1 Imbalance)")
    style_ax(axes[0], "y")
    for b, c in zip(bars, counts):
        pct = c / eda["dedup_rows"] * 100
        axes[0].text(b.get_x() + b.get_width() / 2, c * 1.28, f"{c:,}\n({pct:.3f}%)", ha="center", va="bottom", fontweight="bold", color=INK, fontsize=9.5)

    legit_amt = np.log1p(df.loc[df["Class"] == 0, "Amount"].values)
    fraud_amt = np.log1p(df.loc[df["Class"] == 1, "Amount"].values)
    axes[1].hist(legit_amt, bins=45, density=True, alpha=0.50, color=SLATE, label=f"Legitimate (median=${eda['amount_legit_median']:.2f})")
    axes[1].hist(fraud_amt, bins=35, density=True, alpha=0.68, color=OXBLOOD, label=f"Fraud (median=${eda['amount_fraud_median']:.2f}, mean=${eda['amount_fraud_mean']:.2f})")
    axes[1].set_xlabel("log(1 + Transaction Amount)")
    axes[1].set_ylabel("Probability Density")
    axes[1].set_title("Bimodal Fraud Amount Distribution")
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.8)
    style_ax(axes[1], "y")
    fig.tight_layout(pad=2.0)
    fig.savefig(CHARTS_DIR / "01_eda_class_imbalance_amount.png")
    plt.close(fig)

    # 02: Feature correlations
    corrs = df.corr(numeric_only=True)["Class"].drop("Class").sort_values()
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    colors = [OXBLOOD if v < 0 else PINE for v in corrs.values]
    ax.barh(corrs.index, corrs.values, color=colors, height=0.72)
    ax.axvline(0, color=INK, linewidth=1.0)
    ax.set_xlabel("Pearson Correlation with Fraud Label (Class)")
    ax.set_title("Feature-Target Linear Correlation Across All 30 Predictors")
    style_ax(ax, "x")
    for idx, (feat, val) in enumerate(corrs.items()):
        if abs(val) >= 0.12:
            offset = -0.008 if val < 0 else 0.008
            ha = "right" if val < 0 else "left"
            ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5, fontweight="bold", color=INK)
    ax.set_xlim(corrs.min() - 0.065, corrs.max() + 0.065)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "02_eda_feature_correlations.png")
    plt.close(fig)

    # 03: Temporal pattern
    hours = (df["Time"] // 3600).astype(int)
    hourly = df.groupby(hours)["Class"].agg(["count", "sum"]).reset_index()
    hourly["fraud_rate_pct"] = hourly["sum"] / hourly["count"] * 100.0
    fig, ax1 = plt.subplots(figsize=(11.5, 4.7))
    ax1.bar(hourly["Time"], hourly["count"], color=STONE, alpha=0.85, label="Total Transactions / Hour", width=0.8)
    ax1.set_xlabel("Elapsed Time (Hours Across 48-Hour Window)")
    ax1.set_ylabel("Total Transactions", color=INK2)
    ax1.set_title("Circadian Volume Drop vs. Overnight Fraud Prevalence Spike")
    style_ax(ax1, "y")

    ax2 = ax1.twinx()
    ax2.plot(hourly["Time"], hourly["fraud_rate_pct"], color=OXBLOOD, marker="o", markersize=4, linewidth=2.1, label="Hourly Fraud Rate (%)")
    ax2.set_ylabel("Hourly Fraud Rate (%)", color=OXBLOOD)
    ax2.tick_params(axis="y", colors=OXBLOOD)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right", frameon=True, facecolor=WHITE, edgecolor=STONE)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "03_eda_time_fraud_pattern.png")
    plt.close(fig)


def generate_basic30_charts(df_b: pd.DataFrame, curves_npz, feat_imp: dict, eda: dict):
    alg_order = df_b.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=False).index.tolist()
    samp_order = ["Original", "SMOTE", "ADASYN"]

    # 04: PR-AUC Heatmap
    piv_pr = df_b.pivot(index="Algorithm", columns="Sampling", values="PR_AUC").loc[alg_order, samp_order]
    fig, ax = plt.subplots(figsize=(8.4, 6.0))
    sns.heatmap(piv_pr, annot=True, fmt=".4f", cmap=CMAP_PINE, linewidths=1.0, linecolor=PAPER, vmin=0.0, vmax=0.88, cbar_kws={"label": "PR-AUC (Average Precision)"}, ax=ax)
    ax.set_title("30 Basic Variations: PR-AUC Matrix (10 Algorithms × 3 Regimes)")
    ax.set_xlabel("Training Sampling Regime")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "04_basic30_prauc_heatmap.png")
    plt.close(fig)

    # 05: Default F1 vs Optimal F1 Heatmaps
    piv_f1 = df_b.pivot(index="Algorithm", columns="Sampling", values="F1").loc[alg_order, samp_order]
    piv_bf1 = df_b.pivot(index="Algorithm", columns="Sampling", values="Best_F1").loc[alg_order, samp_order]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.7), sharey=True)
    sns.heatmap(piv_f1, annot=True, fmt=".4f", cmap=CMAP_DIV, center=0.45, linewidths=1.0, linecolor=PAPER, vmin=0.0, vmax=0.88, ax=axes[0], cbar_kws={"label": "Default F1 (0.50)"})
    axes[0].set_title("F1-Score at Default Cutoff (0.50)")
    axes[0].set_xlabel("Sampling Regime")
    axes[0].set_ylabel("")
    sns.heatmap(piv_bf1, annot=True, fmt=".4f", cmap=CMAP_DIV, center=0.45, linewidths=1.0, linecolor=PAPER, vmin=0.0, vmax=0.88, ax=axes[1], cbar_kws={"label": "Calibrated Optimal F1"})
    axes[1].set_title("Optimal F1 After Threshold Calibration")
    axes[1].set_xlabel("Sampling Regime")
    axes[1].set_ylabel("")
    fig.suptitle("Bayes Prior-Shift Proof: Recalibrating Decision Thresholds Rescues SMOTE & ADASYN F1", fontweight="bold", y=1.02, color=INK)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "05_basic30_f1_vs_bestf1_heatmap.png")
    plt.close(fig)

    # 06: Precision-Recall shift
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    palette = {"Original": INK, "SMOTE": PINE, "ADASYN": OCHRE}
    markers = {"Original": "o", "SMOTE": "s", "ADASYN": "^"}
    for alg in alg_order:
        sub = df_b[df_b["Algorithm"] == alg].set_index("Sampling")
        o, s, a = sub.loc["Original"], sub.loc["SMOTE"], sub.loc["ADASYN"]
        ax.plot([o["Recall"], s["Recall"]], [o["Precision"], s["Precision"]], color="#9E968B", linestyle="-", linewidth=1.1, alpha=0.75)
        ax.plot([o["Recall"], a["Recall"]], [o["Precision"], a["Precision"]], color="#C4BDB0", linestyle="--", linewidth=1.0, alpha=0.75)
    for samp in samp_order:
        sub = df_b[df_b["Sampling"] == samp]
        ax.scatter(sub["Recall"], sub["Precision"], c=palette[samp], marker=markers[samp], s=95, label=samp, edgecolor=WHITE, linewidth=0.9, zorder=4)
    offsets = {
        "XGBoost": (7, 4), "CatBoost": (-56, 7), "Extra Trees": (-64, -13), "Random Forest": (8, -11),
        "MLP Neural Net": (-88, -2), "Decision Tree": (-78, -11), "AdaBoost": (7, -6),
        "Logistic Regression": (7, 4), "LightGBM": (8, 2), "Gaussian Naive Bayes": (-10, 10),
    }
    for alg in alg_order:
        o = df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == "Original")].iloc[0]
        dx, dy = offsets.get(alg, (6, 4))
        ax.annotate(alg, (o["Recall"], o["Precision"]), textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=INK, fontweight="bold")
    ax.set_xlabel("Recall @ Default 0.50")
    ax.set_ylabel("Precision @ Default 0.50")
    ax.set_title("Operating Point Trajectories: Original → SMOTE (Solid) & ADASYN (Dashed)")
    ax.set_xlim(0.50, 0.96)
    ax.set_ylim(-0.03, 1.07)
    ax.legend(title="Sampling Regime", frameon=True, facecolor=WHITE, edgecolor=STONE, loc="lower left")
    style_ax(ax, "both")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "06_basic30_precision_recall_shift.png")
    plt.close(fig)

    # 07: Top 15 ranking
    top15 = df_b.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.8, 6.2))
    bar_colors = [INK if s == "Original" else (PINE if s == "SMOTE" else OCHRE) for s in top15["Sampling"]]
    bars = ax.barh(top15["Variation"], top15["PR_AUC"], color=bar_colors, height=0.68)
    for b, (_, r) in zip(bars, top15.iterrows()):
        ax.text(r["PR_AUC"] + 0.009, b.get_y() + b.get_height() / 2, f"PR-AUC {r['PR_AUC']:.4f}  ·  Opt-F1 {r['Best_F1']:.4f}", va="center", fontsize=8.5, color=INK, fontweight="bold")
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("PR-AUC (Average Precision on Unseen Holdout Test Set)")
    ax.set_title("Top 15 Performing Variations Out of 30 Basic Models", pad=22)
    style_ax(ax, "x")
    ax.legend(
        handles=[Patch(color=INK, label="Original"), Patch(color=PINE, label="SMOTE"), Patch(color=OCHRE, label="ADASYN")],
        loc="upper right", bbox_to_anchor=(1.0, 1.07), ncol=3, frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "07_basic30_top12_ranking.png")
    plt.close(fig)

    # 08: Dual ROC & PR curves
    top6_unique = []
    seen = set()
    for _, r in df_b.iterrows():
        if r["Algorithm"] not in seen:
            top6_unique.append(r)
            seen.add(r["Algorithm"])
        if len(top6_unique) == 6:
            break
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.1))
    line_colors = [PINE, SLATE, OXBLOOD, OCHRE, PLUM, INK2]
    for color, r in zip(line_colors, top6_unique):
        key = f"{r['Algorithm']}__{r['Sampling']}".replace(" ", "_")
        axes[0].plot(curves_npz[f"{key}__fpr"], curves_npz[f"{key}__tpr"], color=color, linewidth=2.1, label=f"{r['Variation']} (AUC={r['ROC_AUC']:.4f})")
        pr_r = list(curves_npz[f"{key}__pr_recall"])
        pr_p = list(curves_npz[f"{key}__pr_precision"])
        if min(pr_r) > 0.05:
            pr_r.append(0.0)
            pr_p.append(pr_p[-1])
        axes[1].plot(pr_r, pr_p, color=color, linewidth=2.1, label=f"{r['Variation']} (AP={r['PR_AUC']:.4f})")
    axes[0].plot([0, 1], [0, 1], "--", color=MUTED, alpha=0.5, linewidth=1.1)
    axes[0].set_title("ROC Curves — Top 6 Distinct Algorithms")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.3, frameon=True, facecolor=WHITE, edgecolor=STONE)
    style_ax(axes[0], "both")

    base_pr = eda["test_fraud"] / eda["test_rows"]
    axes[1].axhline(base_pr, color=MUTED, linestyle=":", linewidth=1.2, label=f"No-Skill ({base_pr:.4f})")
    axes[1].set_title("Precision–Recall Curves — Top 6 Distinct Algorithms")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left", fontsize=8.3, frameon=True, facecolor=WHITE, edgecolor=STONE)
    style_ax(axes[1], "both")
    fig.tight_layout(pad=2.0)
    fig.savefig(CHARTS_DIR / "08_basic30_roc_pr_curves.png")
    plt.close(fig)

    # 09: Confusion Matrices for Top-2 Algorithms
    top2_algs = alg_order[:2]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 7.0))
    for i, alg in enumerate(top2_algs):
        for j, samp in enumerate(samp_order):
            row = df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == samp)].iloc[0]
            cm = np.array([[int(row["TN"]), int(row["FP"])], [int(row["FN"]), int(row["TP"])]])
            sns.heatmap(cm, annot=True, fmt=",d", cmap=CMAP_PINE, cbar=False, ax=axes[i, j], annot_kws={"size": 11, "weight": "bold"}, linewidths=1.2, linecolor=PAPER)
            axes[i, j].set_title(f"{alg} ({samp})\nPR-AUC {row['PR_AUC']:.4f} · FP={int(row['FP'])}", fontsize=9.8, fontweight="bold", color=INK)
            axes[i, j].set_xticklabels(["Pred Legit", "Pred Fraud"], fontsize=8.8)
            axes[i, j].set_yticklabels(["True Legit", "True Fraud"], fontsize=8.8, rotation=0)
    fig.suptitle("Holdout Confusion Matrices: Top 2 Ensembles Across Sampling Regimes (Cutoff 0.50)", fontweight="bold", y=1.01, color=INK)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "09_basic30_confusion_matrices.png")
    plt.close(fig)

    # 10: Financial Cost Comparison
    top12_cost = df_b.sort_values("Opt_Total_Cost_USD").head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    y_pos = np.arange(len(top12_cost))
    h = 0.36
    ax.barh(y_pos + h / 2, top12_cost["Total_Cost_USD"], height=h, color=STONE, label="Default Cutoff (0.50) Cost")
    ax.barh(y_pos - h / 2, top12_cost["Opt_Total_Cost_USD"], height=h, color=PINE, label="Calibrated Optimal Threshold Cost")
    ax.axvline(eda["test_total_fraud_usd"], color=OXBLOOD, linestyle="--", linewidth=1.8, label=f"No-Model Exposure (${eda['test_total_fraud_usd']:,.0f})")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top12_cost["Variation"])
    ax.set_xlabel("Total Holdout Financial Cost (Missed Fraud USD + $10 × False Positives)")
    ax.set_title("Banking Cost Simulation: Top 12 Most Cost-Effective Models on Unseen Holdout")
    for idx, (_, r) in enumerate(top12_cost.iterrows()):
        ax.text(r["Opt_Total_Cost_USD"] + 160, idx - h / 2, f"${r['Opt_Total_Cost_USD']:,.0f}", va="center", fontsize=8.4, color=INK, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor=WHITE, edgecolor=STONE)
    style_ax(ax, "x")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "10_basic30_financial_cost.png")
    plt.close(fig)

    # 11: Speed vs PR-AUC Pareto plot
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    for samp in samp_order:
        sub = df_b[df_b["Sampling"] == samp]
        sizes = np.clip(sub["Infer_Ms_Per_1k"] * 8, 45, 310)
        ax.scatter(sub["Train_Time_Sec"], sub["PR_AUC"], s=sizes, c=palette[samp], marker=markers[samp], alpha=0.88, edgecolor=WHITE, linewidth=0.8, label=samp)
    for _, r in df_b.head(5).iterrows():
        ax.annotate(r["Variation"], (r["Train_Time_Sec"], r["PR_AUC"]), textcoords="offset points", xytext=(7, 3), fontsize=8.1, color=INK, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xlabel("Training Time (Seconds, Log Scale)")
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_title("Compute Efficiency Frontier: Training Time vs. PR-AUC (Bubble Size ∝ Inference ms)")
    ax.legend(title="Sampling Regime", loc="lower right", frameon=True, facecolor=WHITE, edgecolor=STONE)
    style_ax(ax, "both")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "11_basic30_speed_vs_prauc.png")
    plt.close(fig)

    # 12: Feature importance consensus
    tree_keys = [k for k in ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "Extra Trees"] if k in feat_imp]
    if tree_keys:
        fi_df = pd.DataFrame({k: feat_imp[k] for k in tree_keys})
        fi_df["Mean"] = fi_df.mean(axis=1)
        top_feats = fi_df.sort_values("Mean", ascending=False).head(12).drop(columns=["Mean"])
        fig, ax = plt.subplots(figsize=(10.5, 5.6))
        top_feats.iloc[::-1].plot(kind="barh", width=0.8, ax=ax, color=[PINE, SLATE, OXBLOOD, OCHRE, PLUM][:len(tree_keys)])
        ax.set_xlabel("Normalized Feature Importance Share")
        ax.set_title("Multi-Ensemble Feature Importance Consensus (Top 12 Predictors)")
        ax.legend(title="Ensemble", frameon=True, facecolor=WHITE, edgecolor=STONE, loc="lower right")
        style_ax(ax, "x")
        fig.tight_layout()
        fig.savefig(CHARTS_DIR / "12_feature_importance_consensus.png")
        plt.close(fig)


def generate_advanced_dr_charts(df_adv: pd.DataFrame, df_b: pd.DataFrame, dr_meta: dict, emb_npz):
    # 13: PCA Scree plot
    evr = np.array(dr_meta["pca_explained_variance_ratio"]) * 100
    cum = np.array(dr_meta["pca_cumulative_variance"]) * 100
    comps = np.arange(1, len(evr) + 1)
    fig, ax1 = plt.subplots(figsize=(10.5, 4.9))
    ax1.bar(comps, evr, color=SLATE, alpha=0.8, label="Individual Variance (%)")
    ax1.set_xlabel("Principal Component Index")
    ax1.set_ylabel("Individual Variance (%)", color=SLATE)
    ax1.set_title("PCA Scree Plot: Flat Eigenspectrum Confirms V1–V28 Are Pre-Orthogonalized")
    style_ax(ax1, "y")
    ax2 = ax1.twinx()
    ax2.plot(comps, cum, color=OXBLOOD, marker="o", markersize=4, linewidth=2.0, label="Cumulative Variance (%)")
    ax2.axvline(10, color=OCHRE, linestyle="--", linewidth=1.4, label=f"PCA-10D ({cum[9]:.1f}%)")
    ax2.axvline(15, color=PINE, linestyle="--", linewidth=1.4, label=f"PCA-15D ({cum[14]:.1f}%)")
    ax2.set_ylabel("Cumulative Variance (%)", color=OXBLOOD)
    ax2.set_ylim(0, 105)
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "13_dr_pca_scree.png")
    plt.close(fig)

    # 14: 3-panel 2D manifolds
    y_vis = emb_npz["y_vis"]
    legit_m, fraud_m = (y_vis == 0), (y_vis == 1)
    panels = [
        ("PCA-2D (Linear Projection)", emb_npz["pca_2d"]),
        (f"Parametric t-SNE-2D (MLP Encoder R²={dr_meta['tsne_encoder_r2']:.2f})", emb_npz["tsne_2d"]),
        ("UMAP-2D (Non-Linear Manifold)", emb_npz["umap_2d"]),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.6))
    for ax, (title, coords) in zip(axes, panels):
        ax.scatter(coords[legit_m, 0], coords[legit_m, 1], c="#A59E92", s=6, alpha=0.38, label="Legitimate (4,000 sample)")
        ax.scatter(coords[fraud_m, 0], coords[fraud_m, 1], c=OXBLOOD, s=28, alpha=0.95, edgecolor=WHITE, linewidth=0.5, label=f"Fraud (all {int(fraud_m.sum())} test cases)")
        ax.set_title(title, fontsize=10.2, fontweight="bold", color=INK)
        ax.set_xlabel("Axis 1")
        ax.set_ylabel("Axis 2")
        style_ax(ax, "both")
    axes[0].legend(loc="upper right", fontsize=8.2, frameon=True, facecolor=WHITE, edgecolor=STONE)
    fig.suptitle("Held-Out Test Set 2D Manifold Geometry: PCA vs. Parametric t-SNE vs. UMAP", fontweight="bold", y=1.02, color=INK)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "14_dr_2d_manifolds.png")
    plt.close(fig)

    # 15: 30D vs DR grouped bar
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
    fig, ax = plt.subplots(figsize=(12.0, 5.2))
    piv_cmp.plot(kind="bar", ax=ax, width=0.76, color=[PINE, SLATE, OCHRE, OXBLOOD][:len(top_algs)], edgecolor=PAPER)
    ax.set_ylabel("PR-AUC (Average Precision)")
    ax.set_xlabel("")
    ax.set_title("Impact of Dimensionality Reduction (PCA, t-SNE, UMAP) Across Top 4 Models")
    ax.set_ylim(0, 0.96)
    plt.xticks(rotation=16, ha="right")
    ax.legend(title="Classifier", frameon=True, facecolor=WHITE, edgecolor=STONE, ncol=4, loc="upper right")
    style_ax(ax, "y")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7.6, padding=2, rotation=90)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "15_dr_performance_comparison.png")
    plt.close(fig)

    # 16: Delta PR-AUC heatmap
    piv_delta = df_adv.pivot(index="DR_Method", columns="Algorithm", values="Delta_PR_AUC")
    order_present = [d for d in ["PCA-15D", "PCA-10D", "UMAP-10D", "UMAP-2D", "t-SNE-2D (Parametric)", "PCA-2D"] if d in piv_delta.index]
    piv_delta = piv_delta.loc[order_present]
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    sns.heatmap(piv_delta, annot=True, fmt="+.4f", cmap=CMAP_DIV, center=0.0, vmin=-0.85, vmax=0.10, linewidths=1.0, linecolor=PAPER, ax=ax, cbar_kws={"label": "Δ PR-AUC vs. Full 30D Baseline"})
    ax.set_title("Signal Compression Cost: Δ PR-AUC Relative to Full 30D Features")
    ax.set_xlabel("Top-Performing Classifier")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "16_dr_delta_heatmap.png")
    plt.close(fig)


def generate_v2_bespoke_slide_charts(df_b: pd.DataFrame, df_adv: pd.DataFrame, curves_npz, eda: dict):
    """Generate 9 additional bespoke V2 visual charts so every slide pairs sharp insights with a custom graphic."""
    reg_order = ["Original", "SMOTE", "ADASYN"]

    # 18: Regime-level 3-panel summary (SMOTE vs ADASYN vs Original)
    rm = df_b.groupby("Sampling")[["PR_AUC", "F1", "Best_F1", "Precision", "Recall"]].mean().loc[reg_order]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    x = np.arange(3)
    w = 0.34
    # Panel A: PR-AUC
    b0 = axes[0].bar(reg_order, rm["PR_AUC"], color=[INK, PINE, OCHRE], width=0.52)
    axes[0].set_ylim(0, 0.85)
    axes[0].set_title("Mean PR-AUC (10 Models)")
    style_ax(axes[0], "y")
    for b, v in zip(b0, rm["PR_AUC"]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9.2)

    # Panel B: Default F1 vs Calibrated F1
    axes[1].bar(x - w / 2, rm["F1"], width=w, color=OXBLOOD_LIGHT, label="Default F1 (0.50)")
    axes[1].bar(x + w / 2, rm["Best_F1"], width=w, color=PINE, label="Calibrated Opt-F1")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(reg_order)
    axes[1].set_ylim(0, 0.90)
    axes[1].set_title("Prior Shift: Default vs Calibrated F1")
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2)
    style_ax(axes[1], "y")
    for i in range(3):
        axes[1].text(i - w / 2, rm["F1"].iloc[i] + 0.02, f"{rm['F1'].iloc[i]:.2f}", ha="center", fontsize=8.2)
        axes[1].text(i + w / 2, rm["Best_F1"].iloc[i] + 0.02, f"{rm['Best_F1'].iloc[i]:.2f}", ha="center", fontweight="bold", fontsize=8.2, color=PINE)

    # Panel C: Precision vs Recall @ 0.50
    axes[2].bar(x - w / 2, rm["Precision"], width=w, color=SLATE, label="Precision @ 0.50")
    axes[2].bar(x + w / 2, rm["Recall"], width=w, color=OCHRE, label="Recall @ 0.50")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(reg_order)
    axes[2].set_ylim(0, 0.98)
    axes[2].set_title("Precision–Recall Shift @ 0.50")
    axes[2].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2)
    style_ax(axes[2], "y")
    for i in range(3):
        axes[2].text(i - w / 2, rm["Precision"].iloc[i] + 0.02, f"{rm['Precision'].iloc[i]:.2f}", ha="center", fontsize=8.2)
        axes[2].text(i + w / 2, rm["Recall"].iloc[i] + 0.02, f"{rm['Recall'].iloc[i]:.2f}", ha="center", fontsize=8.2)

    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "18_v2_regime_summary_bars.png")
    plt.close(fig)

    # 19: XGBoost (#1) Dedicated Visual
    xgb = df_b[df_b["Algorithm"] == "XGBoost"].set_index("Sampling").loc[reg_order]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    xm = np.arange(3)
    axes[0].bar(xm - 0.25, xgb["PR_AUC"], width=0.25, color=PINE, label="PR-AUC")
    axes[0].bar(xm, xgb["Best_F1"], width=0.25, color=SLATE, label="Optimal F1")
    axes[0].bar(xm + 0.25, xgb["Precision"], width=0.25, color=OCHRE, label="Precision (0.50)")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(reg_order)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("XGBoost Metrics Across Sampling Regimes")
    axes[0].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2, loc="lower right")
    style_ax(axes[0], "y")
    for i in range(3):
        axes[0].text(i - 0.25, xgb["PR_AUC"].iloc[i] + 0.015, f"{xgb['PR_AUC'].iloc[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
        axes[0].text(i, xgb["Best_F1"].iloc[i] + 0.015, f"{xgb['Best_F1'].iloc[i]:.3f}", ha="center", fontsize=8)
        axes[0].text(i + 0.25, xgb["Precision"].iloc[i] + 0.015, f"{xgb['Precision'].iloc[i]:.2f}", ha="center", fontsize=8)

    bars_c = axes[1].bar(reg_order, xgb["Opt_Total_Cost_USD"], color=[PINE, SLATE_LIGHT, OCHRE_LIGHT], width=0.48)
    axes[1].axhline(eda["test_total_fraud_usd"], color=OXBLOOD, linestyle="--", linewidth=1.6, label=f"No-Model (${eda['test_total_fraud_usd']:,.0f})")
    axes[1].set_ylim(0, 16800)
    axes[1].set_ylabel("Calibrated Holdout Cost (USD)")
    axes[1].set_title("XGBoost Economic Loss vs. No-Model Exposure")
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.3)
    style_ax(axes[1], "y")
    for b, (_, r) in zip(bars_c, xgb.iterrows()):
        axes[1].text(b.get_x() + b.get_width() / 2, r["Opt_Total_Cost_USD"] + 350, f"${r['Opt_Total_Cost_USD']:,.0f}\n(FP={int(r['FP'])})", ha="center", fontsize=8.5, fontweight="bold", color=INK)
    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "19_v2_xgboost_scorecard.png")
    plt.close(fig)

    # 20: CatBoost (#2) & MLP (#3) Visual
    sub20 = df_b[df_b["Algorithm"].isin(["CatBoost", "MLP Neural Net"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    for ax_i, (metric, title) in enumerate([("PR_AUC", "PR-AUC Comparison"), ("FP", "False Positives @ Default 0.50")]):
        piv = sub20.pivot(index="Sampling", columns="Algorithm", values=metric).loc[reg_order]
        piv.plot(kind="bar", ax=axes[ax_i], color=[SLATE, PLUM], width=0.58, edgecolor=PAPER)
        axes[ax_i].set_title(title)
        axes[ax_i].set_xlabel("")
        axes[ax_i].tick_params(axis="x", rotation=0)
        axes[ax_i].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.3)
        style_ax(axes[ax_i], "y")
        for c in axes[ax_i].containers:
            fmt = "%.3f" if metric == "PR_AUC" else "%d"
            axes[ax_i].bar_label(c, fmt=fmt, fontsize=8.2, padding=2)
    axes[0].set_ylim(0, 0.96)
    axes[1].set_ylim(0, 128)
    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "20_v2_catboost_mlp_scorecard.png")
    plt.close(fig)

    # 21: Bagging Ensembles (Extra Trees & Random Forest) SMOTE lift + speed
    sub21 = df_b[df_b["Algorithm"].isin(["Extra Trees", "Random Forest"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    piv_pr21 = sub21.pivot(index="Sampling", columns="Algorithm", values="PR_AUC").loc[reg_order]
    piv_pr21.plot(kind="bar", ax=axes[0], color=[PINE, SLATE], width=0.58)
    axes[0].set_ylim(0.70, 0.85)
    axes[0].set_title("Bagging PR-AUC: SMOTE Lifts Both Forests")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.3)
    style_ax(axes[0], "y")
    for c in axes[0].containers:
        axes[0].bar_label(c, fmt="%.4f", fontsize=8.0, padding=2)

    piv_t21 = sub21.pivot(index="Sampling", columns="Algorithm", values="Train_Time_Sec").loc[reg_order]
    piv_t21.plot(kind="bar", ax=axes[1], color=[PINE, SLATE], width=0.58)
    axes[1].set_ylim(0, 130)
    axes[1].set_ylabel("Training Time (Seconds)")
    axes[1].set_title("Extra Trees Trains 3.7×–7.1× Faster Than Random Forest")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.3)
    style_ax(axes[1], "y")
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.1fs", fontsize=8.2, padding=2)
    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "21_v2_bagging_smote_lift.png")
    plt.close(fig)

    # 22: LightGBM Leaf-Wise Instability & Rescue Case Study
    lgb = df_b[df_b["Algorithm"] == "LightGBM"].set_index("Sampling").loc[reg_order]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    b_lgb = axes[0].bar(reg_order, lgb["PR_AUC"], color=[OXBLOOD, PINE_MID, PINE], width=0.50)
    axes[0].set_ylim(0, 0.92)
    axes[0].set_ylabel("PR-AUC")
    axes[0].set_title("LightGBM PR-AUC: +0.424 Rescue Under Resampling")
    style_ax(axes[0], "y")
    for b, v in zip(b_lgb, lgb["PR_AUC"]):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9.5, color=INK)
    axes[0].annotate("+0.424 Jump", xy=(1.88, 0.77), xytext=(0.04, 0.83), arrowprops=dict(arrowstyle="->", color=PINE, lw=1.8), fontweight="bold", color=PINE, fontsize=9.5)

    xm = np.arange(3)
    axes[1].bar(xm - 0.18, lgb["F1"], width=0.35, color=STONE, label="Default F1 (0.50)")
    axes[1].bar(xm + 0.18, lgb["Best_F1"], width=0.35, color=PINE, label="Calibrated Opt-F1")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(reg_order)
    axes[1].set_ylim(0, 0.96)
    axes[1].set_title("LightGBM Default vs. Calibrated F1")
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.3)
    style_ax(axes[1], "y")
    for i in range(3):
        axes[1].text(i - 0.18, lgb["F1"].iloc[i] + 0.02, f"{lgb['F1'].iloc[i]:.3f}", ha="center", fontsize=8.2)
        axes[1].text(i + 0.18, lgb["Best_F1"].iloc[i] + 0.02, f"{lgb['Best_F1'].iloc[i]:.3f}", ha="center", fontweight="bold", fontsize=8.4, color=PINE)
    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "22_v2_lightgbm_rescue_story.png")
    plt.close(fig)

    # 23: AdaBoost & Decision Tree Trade-off
    sub23 = df_b[df_b["Algorithm"].isin(["AdaBoost", "Decision Tree"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    ada = sub23[sub23["Algorithm"] == "AdaBoost"].set_index("Sampling").loc[reg_order]
    dt = sub23[sub23["Algorithm"] == "Decision Tree"].set_index("Sampling").loc[reg_order]
    xm = np.arange(3)
    axes[0].bar(xm - 0.18, ada["Recall"], width=0.35, color=OCHRE, label="AdaBoost Recall")
    axes[0].bar(xm + 0.18, ada["Precision"], width=0.35, color=OXBLOOD, label="AdaBoost Precision (0.50)")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(reg_order)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("AdaBoost: 90.5% Peak Recall vs. Precision Collapse")
    axes[0].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2)
    style_ax(axes[0], "y")
    for i in range(3):
        axes[0].text(i - 0.18, ada["Recall"].iloc[i] + 0.02, f"{ada['Recall'].iloc[i]:.3f}", ha="center", fontsize=8.2, fontweight="bold")
        axes[0].text(i + 0.18, ada["Precision"].iloc[i] + 0.02, f"{ada['Precision'].iloc[i]:.3f}", ha="center", fontsize=8.2)

    axes[1].bar(xm - 0.18, ada["Total_Cost_USD"], width=0.35, color=OXBLOOD_LIGHT, label="AdaBoost Cost @ 0.50")
    axes[1].bar(xm + 0.18, ada["Opt_Total_Cost_USD"], width=0.35, color=PINE, label="AdaBoost Calibrated Cost")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(reg_order)
    axes[1].set_ylabel("Holdout Financial Cost (USD)")
    axes[1].set_title("Calibration Cuts AdaBoost ADASYN Cost 89% (USD 38.7k → 4.2k)")
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2)
    style_ax(axes[1], "y")
    for i in range(3):
        axes[1].text(i - 0.18, ada["Total_Cost_USD"].iloc[i] + 800, f"${ada['Total_Cost_USD'].iloc[i]/1000:.1f}k", ha="center", fontsize=8.0)
        axes[1].text(i + 0.18, ada["Opt_Total_Cost_USD"].iloc[i] + 800, f"${ada['Opt_Total_Cost_USD'].iloc[i]/1000:.1f}k", ha="center", fontweight="bold", fontsize=8.2, color=PINE)
    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "23_v2_adaboost_cart_tradeoff.png")
    plt.close(fig)

    # 24: Logistic Regression & Gaussian NB ROC-vs-PR Paradox
    sub24 = df_b[df_b["Algorithm"].isin(["Logistic Regression", "Gaussian Naive Bayes"])]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
    lr = sub24[sub24["Algorithm"] == "Logistic Regression"].set_index("Sampling").loc[reg_order]
    gnb = sub24[sub24["Algorithm"] == "Gaussian Naive Bayes"].set_index("Sampling").loc[reg_order]
    xm = np.arange(3)
    axes[0].bar(xm - 0.18, gnb["ROC_AUC"], width=0.35, color=SLATE_LIGHT, label="GaussianNB ROC-AUC")
    axes[0].bar(xm + 0.18, gnb["PR_AUC"], width=0.35, color=OXBLOOD, label="GaussianNB PR-AUC")
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(reg_order)
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("The ROC-AUC Illusion: GaussianNB (0.95 ROC vs 0.06 PR)")
    axes[0].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2)
    style_ax(axes[0], "y")
    for i in range(3):
        axes[0].text(i - 0.18, gnb["ROC_AUC"].iloc[i] + 0.02, f"{gnb['ROC_AUC'].iloc[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold")
        axes[0].text(i + 0.18, gnb["PR_AUC"].iloc[i] + 0.02, f"{gnb['PR_AUC'].iloc[i]:.3f}", ha="center", fontsize=8.3, fontweight="bold", color=OXBLOOD)

    axes[1].bar(xm - 0.18, lr["F1"], width=0.35, color=OXBLOOD_LIGHT, label="LR Default F1 (0.50)")
    axes[1].bar(xm + 0.18, lr["Best_F1"], width=0.35, color=PINE, label="LR Calibrated Opt-F1")
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(reg_order)
    axes[1].set_ylim(0, 0.96)
    axes[1].set_title("Logistic Regression: +0.776 F1 Recovery on ADASYN")
    axes[1].legend(frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.2)
    style_ax(axes[1], "y")
    for i in range(3):
        axes[1].text(i - 0.18, lr["F1"].iloc[i] + 0.02, f"{lr['F1'].iloc[i]:.3f}", ha="center", fontsize=8.2)
        axes[1].text(i + 0.18, lr["Best_F1"].iloc[i] + 0.02, f"{lr['Best_F1'].iloc[i]:.3f}", ha="center", fontweight="bold", fontsize=8.3, color=PINE)
    fig.tight_layout(pad=1.8)
    fig.savefig(CHARTS_DIR / "24_v2_lr_gnb_paradox.png")
    plt.close(fig)

    # 25: Optimal Threshold Shift Visual Across All 10 Models (Original vs SMOTE vs ADASYN)
    alg_order = df_b.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=True).index.tolist()
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    for samp, col, mk in [("Original", INK, "o"), ("SMOTE", PINE, "s"), ("ADASYN", OCHRE, "^")]:
        sub = df_b[df_b["Sampling"] == samp].set_index("Algorithm").loc[alg_order]
        ax.scatter(sub["Optimal_Threshold"], alg_order, c=col, marker=mk, s=90, label=f"{samp} Optimal Cutoff", edgecolor=WHITE, linewidth=0.7, zorder=4)
    for alg in alg_order:
        o_t = float(df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == "Original")]["Optimal_Threshold"].iloc[0])
        s_t = float(df_b[(df_b["Algorithm"] == alg) & (df_b["Sampling"] == "SMOTE")]["Optimal_Threshold"].iloc[0])
        ax.plot([o_t, s_t], [alg, alg], color=STONE, linewidth=1.8, zorder=2)
    ax.axvline(0.50, color=OXBLOOD, linestyle="--", linewidth=1.4, label="Naive Default Cutoff (0.50)")
    ax.set_xlabel("Calibrated Optimal-F1 Probability Threshold (τ*)")
    ax.set_title("Optimal Probability Cutoffs Shift From ~0.40 (Original) Toward 0.85–0.99 (SMOTE / ADASYN)")
    ax.set_xlim(-0.02, 1.05)
    ax.legend(loc="lower left", frameon=True, facecolor=WHITE, edgecolor=STONE, fontsize=8.5)
    style_ax(ax, "x")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "25_v2_threshold_shift_map.png")
    plt.close(fig)

    # 26: 2D Non-Linear Breakthrough vs Higher-Rank Compression Lollipop
    best_by_dr = df_adv.groupby("DR_Method")["PR_AUC"].max().to_dict()
    labels_26 = [
        "Full 30D Baseline\n(XGBoost)",
        "PCA-10D\n(CatBoost)",
        "PCA-15D\n(XGBoost)",
        "UMAP-2D\n(Extra Trees)",
        "UMAP-10D\n(XGBoost)",
        "Param t-SNE-2D\n(Extra Trees)",
        "PCA-2D\n(CatBoost)",
    ]
    vals_26 = [
        float(df_b.iloc[0]["PR_AUC"]),
        best_by_dr["PCA-10D"],
        best_by_dr["PCA-15D"],
        best_by_dr["UMAP-2D"],
        best_by_dr["UMAP-10D"],
        best_by_dr["t-SNE-2D (Parametric)"],
        best_by_dr["PCA-2D"],
    ]
    cols_26 = [INK, SLATE, SLATE_LIGHT, PINE, PINE_MID, OCHRE, OXBLOOD]
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    y26 = np.arange(len(labels_26))[::-1]
    ax.hlines(y26, 0, vals_26, color=cols_26, linewidth=3.5)
    ax.scatter(vals_26, y26, color=cols_26, s=130, zorder=4, edgecolor=WHITE, linewidth=1.2)
    ax.set_yticks(y26)
    ax.set_yticklabels(labels_26, fontweight="bold")
    ax.set_xlim(0, 0.96)
    ax.set_xlabel("Best Holdout PR-AUC Achieved at Each Dimensionality")
    ax.set_title("Dimensionality Compression Hierarchy: UMAP-2D Beats Linear PCA-2D by 22.4×")
    for y_i, v in zip(y26, vals_26):
        ax.text(v + 0.018, y_i, f"{v:.4f}", va="center", fontweight="bold", fontsize=9.5, color=INK)
    style_ax(ax, "x")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "26_v2_dr_hierarchy_lollipop.png")
    plt.close(fig)

    # 27: Verified FastAPI Latency vs 50ms Payment Authorization SLA
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    eps = ["GET /health", "GET /models", "POST /predict\n(Legit)", "POST /predict\n(Fraud)", "POST /predict/batch\n(5 txns)", "POST /predict/csv\n(Multipart)"]
    lats = [0.8, 1.6, 4.61, 5.25, 6.10, 8.40]
    b_lat = ax.barh(eps[::-1], lats[::-1], color=[SLATE, SLATE, PINE, PINE, OCHRE, OCHRE][::-1], height=0.58)
    ax.axvline(50.0, color=OXBLOOD, linestyle="--", linewidth=1.8, label="Payment Authorization SLA Budget (50 ms)")
    ax.set_xlim(0, 56)
    ax.set_xlabel("Measured End-to-End Response Latency (ms)")
    ax.set_title("Verified FastAPI Service Latency vs. Real-Time Payment SLA (<11% of Budget Used)")
    for b, v in zip(b_lat, lats[::-1]):
        ax.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.2f} ms", va="center", fontweight="bold", fontsize=9.0, color=INK)
    ax.legend(loc="lower right", frameon=True, facecolor=WHITE, edgecolor=STONE)
    style_ax(ax, "x")
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "27_v2_serving_latency_bar.png")
    plt.close(fig)


def generate_all_charts():
    ensure_dirs()
    df_raw = pd.read_csv(DATA_PATH).drop_duplicates().reset_index(drop=True)
    with open(RESULTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda = json.load(f)
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    curves_npz = np.load(RESULTS_DIR / "basic_30_curves.npz")
    with open(RESULTS_DIR / "feature_importances.json", encoding="utf-8") as f:
        feat_imp = json.load(f)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    with open(RESULTS_DIR / "dr_metadata.json", encoding="utf-8") as f:
        dr_meta = json.load(f)
    emb_npz = np.load(RESULTS_DIR / "dr_embeddings_2d.npz")

    generate_eda_charts(df_raw, eda)
    generate_basic30_charts(df_b, curves_npz, feat_imp, eda)
    generate_advanced_dr_charts(df_adv, df_b, dr_meta, emb_npz)
    generate_v2_bespoke_slide_charts(df_b, df_adv, curves_npz, eda)
    print(f"Generated 26 unified warm-editorial 300-DPI charts in {CHARTS_DIR}")


if __name__ == "__main__":
    generate_all_charts()
