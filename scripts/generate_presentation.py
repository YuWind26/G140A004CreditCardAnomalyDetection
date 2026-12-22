"""
Generate executive-grade Swiss Editorial teaching presentation
(CreditCard_Anomaly_Detection.pptx) and 300-DPI charts in charts/
using real EDA statistics from creditcard.csv and real Step 13 benchmark results
from benchmark_results.csv.
"""

import argparse
import os
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.lines import Line2D
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import lightgbm as lgb
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

warnings.filterwarnings("ignore")

# =============================================================================
# STRICT 4-COLOR SWISS EDITORIAL PALETTE
# =============================================================================
HEX_CANVAS = "#FAF9F6"     # Warm off-white (all content slides & charts)
HEX_DARK = "#0F172A"       # Deep navy (Slide 1 & Slide 13 only)
HEX_CHARCOAL = "#1E293B"   # Primary text
HEX_SLATE = "#64748B"      # Muted labels / captions / secondary series
HEX_HAIRLINE = "#CBD5E1"   # Subtle neutral hairline divider
HEX_SLATE_BLUE = "#1E3A5F" # Primary accent (legit txns & standard models)
HEX_CRIMSON = "#C83E37"    # Highlight accent ONLY for fraud or #1 winner

C_CANVAS = RGBColor(0xFA, 0xF9, 0xF6)
C_DARK = RGBColor(0x0F, 0x17, 0x2A)
C_CHARCOAL = RGBColor(0x1E, 0x29, 0x3B)
C_SLATE = RGBColor(0x64, 0x74, 0x8B)
C_HAIRLINE = RGBColor(0xCB, 0xD5, 0xE1)
C_LIGHT_RULE = RGBColor(0xE2, 0xE8, 0xF0)
C_SLATE_BLUE = RGBColor(0x1E, 0x3A, 0x5F)
C_CRIMSON = RGBColor(0xC8, 0x3E, 0x37)
C_DARK_TEXT_SUB = RGBColor(0xCB, 0xD5, 0xE1)
C_DARK_RULE = RGBColor(0x33, 0x41, 0x55)

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "creditcard.csv"
RESULTS_CSV = ROOT / "reports" / "benchmark_results.csv"
CHART_EDA_DIR = ROOT / "assets" / "charts" / "eda"
CHART_ALGO_DIR = ROOT / "assets" / "charts" / "algorithms"
CHART_BENCH_DIR = ROOT / "assets" / "charts" / "benchmark"
OUT_PPTX = ROOT / "presentation" / "CreditCard_Anomaly_Detection.pptx"

FONT = "Segoe UI"
SEED = 42
TOTAL_SLIDES = 13


def chart_path(filename: str) -> str:
    if filename.startswith(("s03_", "s04_", "s05_")):
        return str(CHART_EDA_DIR / filename)
    if filename.startswith(("s06_", "s07_", "s08_")):
        return str(CHART_ALGO_DIR / filename)
    return str(CHART_BENCH_DIR / filename)


def configure_matplotlib():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "figure.facecolor": HEX_CANVAS,
        "axes.facecolor": HEX_CANVAS,
        "savefig.facecolor": HEX_CANVAS,
        "axes.edgecolor": HEX_SLATE,
        "axes.linewidth": 0.9,
        "axes.labelcolor": HEX_CHARCOAL,
        "text.color": HEX_CHARCOAL,
        "xtick.color": HEX_SLATE,
        "ytick.color": HEX_SLATE,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
    })


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(HEX_HAIRLINE)
    ax.spines["bottom"].set_color(HEX_HAIRLINE)


def generate_all_charts(df_raw: pd.DataFrame, lb: pd.DataFrame):
    CHART_EDA_DIR.mkdir(parents=True, exist_ok=True)
    CHART_ALGO_DIR.mkdir(parents=True, exist_ok=True)
    CHART_BENCH_DIR.mkdir(parents=True, exist_ok=True)
    configure_matplotlib()

    # -------------------------------------------------------------------------
    # Chart S03: Severe Class Imbalance (Log-Scale Bar Chart)
    # -------------------------------------------------------------------------
    counts = df_raw["Class"].value_counts().sort_index()
    n_legit, n_fraud = int(counts[0]), int(counts[1])
    total = len(df_raw)

    fig, ax = plt.subplots(figsize=(6.8, 4.7), dpi=300)
    bars = ax.bar(
        ["Legitimate\n(Class 0)", "Fraud\n(Class 1)"],
        [n_legit, n_fraud],
        color=[HEX_SLATE_BLUE, HEX_CRIMSON],
        width=0.46,
    )
    ax.set_yscale("log")
    ax.set_ylim(100, 1_400_000)
    despine(ax)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4, color=HEX_HAIRLINE)
    ax.set_axisbelow(True)
    ax.set_ylabel("Transaction Count (Log10 Scale)", fontweight="bold")
    ax.set_title("Transaction Distribution in creditcard.csv (N = 284,807)", loc="left", pad=14)
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x):,}"))
    ax.tick_params(axis="x", labelsize=11, colors=HEX_CHARCOAL)

    labels_top = [
        f"{n_legit:,}\n({n_legit / total * 100:.2f}%)",
        f"{n_fraud:,}\n({n_fraud / total * 100:.4f}%)",
    ]
    for bar, lbl, col in zip(bars, labels_top, [HEX_SLATE_BLUE, HEX_CRIMSON]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.25,
            lbl,
            ha="center",
            va="bottom",
            fontsize=11.5,
            fontweight="bold",
            color=col,
        )

    # Ratio annotation arrow between bars (stops cleanly above Fraud label)
    ax.annotate(
        "577.88 : 1\nImbalance Ratio",
        xy=(0.92, 2_300),
        xytext=(0.50, 35_000),
        ha="center",
        fontsize=10.5,
        fontweight="bold",
        color=HEX_CRIMSON,
        arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.4, connectionstyle="arc3,rad=-0.15"),
    )
    fig.tight_layout()
    fig.savefig(chart_path("s03_class_imbalance.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S04: Amount & Time Behavior (Dual-Panel Real Distributions)
    # -------------------------------------------------------------------------
    legit = df_raw[df_raw["Class"] == 0]
    fraud = df_raw[df_raw["Class"] == 1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.0, 5.1), dpi=300)

    # Panel A: log10(Amount + 1) KDE
    sns.kdeplot(np.log10(legit["Amount"] + 1.0), ax=ax1, color=HEX_SLATE_BLUE, lw=2.2,
                fill=True, alpha=0.14, label="Legitimate (Median $22.00)")
    sns.kdeplot(np.log10(fraud["Amount"] + 1.0), ax=ax1, color=HEX_CRIMSON, lw=2.2,
                fill=True, alpha=0.18, label="Fraud (Median $9.25)")
    ax1.axvline(np.log10(1.0 + 1.0), color=HEX_CRIMSON, ls=":", lw=1.4)
    ax1.set_ylim(0, 0.84)
    ax1.annotate("36.8% of frauds <= $1\n(card-testing peak)",
                 xy=(np.log10(2.0), 0.62), xytext=(0.72, 0.70),
                 fontsize=8.8, fontweight="bold", color=HEX_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.2))
    ax1.set_xlim(-0.1, 4.2)
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax1.set_xticklabels(["$0", "$9", "$99", "$999", "$10k"])
    ax1.set_xlabel("Transaction Amount (Log Scale)", fontweight="bold")
    ax1.set_ylabel("Density", fontweight="bold")
    ax1.set_title("A. Transaction Amount Distribution (Legit vs. Fraud)", loc="left", pad=8, fontsize=11.5)
    despine(ax1)
    ax1.legend(frameon=False, fontsize=8.8, loc="upper right")

    # Panel B: Hour of Day (24h diurnal cycle)
    h_legit = ((legit["Time"] // 3600).astype(int)) % 24
    h_fraud = ((fraud["Time"] // 3600).astype(int)) % 24
    hrs = np.arange(24)
    p_legit = h_legit.value_counts(normalize=True).reindex(hrs, fill_value=0) * 100
    p_fraud = h_fraud.value_counts(normalize=True).reindex(hrs, fill_value=0) * 100

    ax2.plot(hrs, p_legit.values, color=HEX_SLATE_BLUE, lw=2.1, marker="o", ms=3.5, label="Legitimate (% of class)")
    ax2.plot(hrs, p_fraud.values, color=HEX_CRIMSON, lw=2.2, marker="o", ms=4.2, label="Fraud (% of class)")
    ax2.fill_between(hrs, p_legit.values, p_fraud.values, where=(p_fraud.values > p_legit.values),
                     color=HEX_CRIMSON, alpha=0.12, interpolate=True)
    ax2.set_ylim(0, 14.0)
    ax2.annotate("Hour 2: 1.71% rate\n(~10x baseline)",
                 xy=(2, p_fraud.values[2]), xytext=(3.8, 11.4),
                 fontsize=8.8, fontweight="bold", color=HEX_CRIMSON,
                 arrowprops=dict(arrowstyle="->", color=HEX_CRIMSON, lw=1.2))
    ax2.set_xticks(range(0, 24, 3))
    ax2.set_xlabel("Hour of Day (0–23h, Combined 48h Span)", fontweight="bold")
    ax2.set_ylabel("Share of Class (%)", fontweight="bold")
    ax2.set_title("B. Diurnal Timing Pattern (Overnight Fraud Surge)", loc="left", pad=8, fontsize=11.5)
    despine(ax2)
    ax2.legend(frameon=False, fontsize=8.8, loc="upper right")

    fig.tight_layout(h_pad=1.6)
    fig.savefig(chart_path("s04_amount_time.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S05: Most Discriminative Features (Top 10 Corr + V17 KDE Split)
    # -------------------------------------------------------------------------
    feat_cols = [f"V{i}" for i in range(1, 29)] + ["Time", "Amount"]
    corrs = df_raw[feat_cols].corrwith(df_raw["Class"])
    top10 = corrs.reindex(corrs.abs().sort_values(ascending=False).index[:10])[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 4.7), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    colors_c = [HEX_CRIMSON if v < 0 else HEX_SLATE_BLUE for v in top10.values]
    bars = ax1.barh(top10.index, top10.values, color=colors_c, height=0.64)
    ax1.axvline(0, color=HEX_CHARCOAL, lw=0.9)
    ax1.set_xlim(-0.48, 0.27)
    despine(ax1)
    ax1.xaxis.grid(True, linestyle="--", alpha=0.35, color=HEX_HAIRLINE)
    ax1.set_axisbelow(True)
    ax1.set_xlabel("Pearson Correlation with Class (r)", fontweight="bold")
    ax1.set_title("A. Top 10 Features Correlated with Fraud", loc="left", pad=10, fontsize=11)
    ax1.tick_params(axis="y", labelsize=9.5, colors=HEX_CHARCOAL)

    for bar, v in zip(bars, top10.values):
        offset = -0.014 if v < 0 else 0.014
        ha = "right" if v < 0 else "left"
        ax1.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}",
                 va="center", ha=ha, fontsize=8.5, fontweight="bold",
                 color=HEX_CRIMSON if v < 0 else HEX_SLATE_BLUE)

    # Panel B: KDE Density Split of Top Feature V17
    v17_0 = legit["V17"].clip(-20, 6)
    v17_1 = fraud["V17"].clip(-20, 6)
    sns.kdeplot(v17_0, ax=ax2, color=HEX_SLATE_BLUE, lw=2.2, fill=True, alpha=0.16, label="Legit (Med -0.06)")
    sns.kdeplot(v17_1, ax=ax2, color=HEX_CRIMSON, lw=2.2, fill=True, alpha=0.20, label="Fraud (Med -5.30)")
    ax2.axvline(float(legit["V17"].median()), color=HEX_SLATE_BLUE, ls="--", lw=1.2)
    ax2.axvline(float(fraud["V17"].median()), color=HEX_CRIMSON, ls="--", lw=1.2)
    ax2.set_xlim(-20.5, 5)
    ax2.set_ylim(0, 0.72)
    despine(ax2)
    ax2.set_xlabel("V17 Value (Strongest Linear Signal)", fontweight="bold")
    ax2.set_ylabel("Density", fontweight="bold")
    ax2.set_title("B. V17 Class Density Separation", loc="left", pad=10, fontsize=11)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout(w_pad=1.6)
    fig.savefig(chart_path("s05_discriminative_features.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S06: Taxonomy 2x2 Quadrant Diagram of All 10 Algorithms
    # -------------------------------------------------------------------------
    lb_map = {row["Algorithm"]: row["PR-AUC"] for _, row in lb.iterrows()}

    fig, ax = plt.subplots(figsize=(7.5, 4.9), dpi=300)
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 10)
    ax.axis("off")

    # Quadrant dividers
    ax.plot([5.35, 5.35], [0.6, 9.2], color=HEX_SLATE, lw=1.2, ls="--")
    ax.plot([0.55, 10.35], [4.9, 4.9], color=HEX_SLATE, lw=1.2, ls="--")

    # Axis Headers
    ax.text(2.95, 9.55, "SEMI-SUPERVISED (Class 0 Only)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=HEX_SLATE)
    ax.text(7.85, 9.55, "SUPERVISED (Labeled Imbalanced)", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=HEX_SLATE_BLUE)

    ax.text(0.20, 7.05, "TREE /\nENSEMBLE", ha="center", va="center", rotation=90,
            fontsize=10, fontweight="bold", color=HEX_SLATE_BLUE)
    ax.text(0.20, 2.75, "DENSITY / BOUNDARY\n/ NEURAL", ha="center", va="center", rotation=90,
            fontsize=10, fontweight="bold", color=HEX_SLATE)

    quadrants = [
        (0.85, 5.05, 7.75, [
            ("01. Isolation Forest", lb_map["01. Isolation Forest"], HEX_SLATE),
        ], "Path-Length Isolation"),
        (5.65, 10.15, 8.25, [
            ("06. LightGBM (#1)", lb_map["06. LightGBM"], HEX_CRIMSON),
            ("07. XGBoost", lb_map["07. XGBoost"], HEX_SLATE_BLUE),
            ("08. CatBoost", lb_map["08. CatBoost"], HEX_SLATE_BLUE),
            ("09. Balanced RF", lb_map["09. Balanced RF"], HEX_SLATE_BLUE),
        ], "Boosted & Bagged Trees"),
        (0.85, 5.05, 4.00, [
            ("03. GMM (Top Semi-Sup)", lb_map["03. GMM"], HEX_SLATE_BLUE),
            ("04. Local Outlier Factor", lb_map["04. Local Outlier Factor"], HEX_SLATE),
            ("02. Deep Autoencoder", lb_map["02. Deep Autoencoder"], HEX_SLATE),
            ("05. SGD One-Class SVM", lb_map["05. SGD One-Class SVM"], HEX_SLATE),
        ], "Density, Neighbors & Recon Error"),
        (5.65, 10.15, 3.30, [
            ("10. Focal-Loss MLP (#2)", lb_map["10. Focal-Loss MLP"], HEX_SLATE_BLUE),
        ], "Imbalance-Focused Deep Learning"),
    ]

    for x_left, x_right, qy_top, items, subtitle in quadrants:
        x_mid = (x_left + x_right) / 2
        ax.text(x_mid, qy_top + 0.55, subtitle, ha="center", va="center",
                fontsize=9, style="italic", color=HEX_SLATE)
        for idx, (lbl, pr, col) in enumerate(items):
            yy = qy_top - idx * 0.88
            ax.scatter([x_left + 0.12], [yy], color=col, s=52, zorder=3)
            ax.text(x_left + 0.34, yy, lbl, ha="left", va="center",
                    fontsize=9.8, fontweight="bold" if col != HEX_SLATE else "normal", color=col)
            ax.text(x_right - 0.05, yy, f"{pr:.4f}", ha="right", va="center",
                    fontsize=9.6, fontweight="bold", color=col)

    ax.text(5.45, 0.18, "Numbers denote real Test PR-AUC from Step 13 benchmark (random baseline = 0.0017).",
            ha="center", va="center", fontsize=8.8, color=HEX_SLATE)
    fig.tight_layout()
    fig.savefig(chart_path("s06_taxonomy_quadrant.png"), dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S07: Unsupervised / Semi-Supervised Overview (5 Models)
    # -------------------------------------------------------------------------
    semi = lb[lb["Paradigm"] == "Semi-Supervised"].sort_values("PR-AUC", ascending=True)
    mech = {
        "03. GMM": "Quantile-Gaussian Density",
        "04. Local Outlier Factor": "k-NN Local Density",
        "02. Deep Autoencoder": "Neural Recon. Error",
        "01. Isolation Forest": "Random Tree Path Depth",
        "05. SGD One-Class SVM": "RBF Boundary Margin",
    }

    fig, ax = plt.subplots(figsize=(7.6, 4.7), dpi=300)
    y_pos = np.arange(len(semi))
    bar_cols = [HEX_SLATE_BLUE if a == "03. GMM" else "#7A8FA8" for a in semi["Algorithm"]]
    bars = ax.barh(y_pos, semi["PR-AUC"], color=bar_cols, height=0.56)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{a}\n({mech[a]})" for a in semi["Algorithm"]],
        fontsize=9.2, color=HEX_CHARCOAL, fontweight="bold",
    )
    ax.set_xlim(0, 1.32)
    despine(ax)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, color=HEX_HAIRLINE)
    ax.set_axisbelow(True)
    ax.set_xlabel("Test PR-AUC (Trained Strictly on Normal Class 0)", fontweight="bold")
    ax.set_title("Semi-Supervised Models: PR-AUC, F1 & Runtime", loc="left", pad=12, fontsize=12)

    for bar, (_, row) in zip(bars, semi.iterrows()):
        is_top = row["Algorithm"] == "03. GMM"
        ax.text(
            row["PR-AUC"] + 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"PR-AUC {row['PR-AUC']:.4f} | F1 {row['F1-Score']:.3f} | {row['Execution Time (s)']:.1f}s",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if is_top else "normal",
            color=HEX_SLATE_BLUE if is_top else HEX_CHARCOAL,
        )

    fig.tight_layout()
    fig.savefig(chart_path("s07_unsupervised_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S08: Supervised Models Multi-Metric Comparison (PR-AUC, F1, Recall)
    # -------------------------------------------------------------------------
    sup = lb[lb["Paradigm"] == "Supervised"].sort_values("PR-AUC", ascending=True)
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=300)
    y_pos = np.arange(len(sup))
    h = 0.25

    pr_cols = [HEX_CRIMSON if r["Rank"] == 1 else HEX_SLATE_BLUE for _, r in sup.iterrows()]
    ax.barh(y_pos + h, sup["PR-AUC"], height=h, color=pr_cols, label="PR-AUC (Primary)")
    ax.barh(y_pos, sup["F1-Score"], height=h, color="#64748B", label="F1-Score")
    ax.barh(y_pos - h, sup["Recall"], height=h, color="#B0BEC5", label="Recall")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"{r['Algorithm']}\n({r['Execution Time (s)']:.1f}s)" for _, r in sup.iterrows()],
        fontsize=9.5, fontweight="bold", color=HEX_CHARCOAL,
    )
    ax.set_xlim(0.65, 0.935)
    despine(ax)
    ax.xaxis.grid(True, linestyle="--", alpha=0.4, color=HEX_HAIRLINE)
    ax.set_axisbelow(True)
    ax.set_xlabel("Test Score (Zoomed 0.65–0.93 to Show Separation)", fontweight="bold")
    ax.set_title("Supervised Models: PR-AUC, F1 & Recall (Step 13)", loc="left", pad=30, fontsize=12)

    for idx, (_, r) in enumerate(sup.iterrows()):
        c_pr = HEX_CRIMSON if r["Rank"] == 1 else HEX_SLATE_BLUE
        ax.text(r["PR-AUC"] + 0.004, y_pos[idx] + h, f"{r['PR-AUC']:.4f}", va="center", fontsize=8.5, fontweight="bold", color=c_pr)
        ax.text(r["F1-Score"] + 0.004, y_pos[idx], f"{r['F1-Score']:.4f}", va="center", fontsize=8.2, color=HEX_CHARCOAL)
        ax.text(r["Recall"] + 0.004, y_pos[idx] - h, f"{r['Recall']:.4f}", va="center", fontsize=8.2, color=HEX_SLATE)

    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.48, 1.01), fontsize=8.8)
    fig.tight_layout()
    fig.savefig(chart_path("s08_supervised_overview.png"), dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S09: Why Accuracy Fails — Confusion Matrix Contrast (Real Test Split)
    # -------------------------------------------------------------------------
    lgbm_row = lb[lb["Algorithm"] == "06. LightGBM"].iloc[0]
    tp_l, fp_l, fn_l = int(lgbm_row["TP"]), int(lgbm_row["FP"]), int(lgbm_row["FN"])
    n_test_legit = 56_651  # exact deduplicated 20% test split legit count
    tn_l = n_test_legit - fp_l

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 4.4), dpi=300)

    def draw_cm(ax, matrix, title, subtitle, highlight_cell):
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 2)
        ax.set_xticks([0.5, 1.5])
        ax.set_xticklabels(["Pred: Legit", "Pred: Fraud"], fontsize=9.2, fontweight="bold", color=HEX_CHARCOAL)
        ax.set_yticks([0.5, 1.5])
        ax.set_yticklabels(["Actual: Fraud", "Actual: Legit"], fontsize=9.2, fontweight="bold", color=HEX_CHARCOAL)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)

        cell_specs = [
            (0, 1, matrix[0][0], "TN"),
            (1, 1, matrix[0][1], "FP"),
            (0, 0, matrix[1][0], "FN"),
            (1, 0, matrix[1][1], "TP"),
        ]
        for cx, cy, val, tag in cell_specs:
            if tag == highlight_cell:
                fc, tc = HEX_CRIMSON, "#FFFFFF"
            elif tag == "TP" and val > 0:
                fc, tc = HEX_SLATE_BLUE, "#FFFFFF"
            elif tag == "TN":
                fc, tc = "#E8EEF5", HEX_SLATE_BLUE
            else:
                fc, tc = "#F1F5F9", HEX_SLATE
            rect = plt.Rectangle((cx + 0.04, cy + 0.04), 0.92, 0.92, facecolor=fc, edgecolor=HEX_CANVAS, lw=2)
            ax.add_patch(rect)
            ax.text(cx + 0.5, cy + 0.58, f"{val:,}", ha="center", va="center", fontsize=14.5, fontweight="bold", color=tc)
            ax.text(cx + 0.5, cy + 0.28, tag, ha="center", va="center", fontsize=9.2, fontweight="bold", color=tc)

        ax.set_title(title, fontsize=11.2, fontweight="bold", color=HEX_CHARCOAL, pad=14)
        ax.text(1.0, -0.25, subtitle, ha="center", va="top", fontsize=8.8, fontweight="bold",
                color=HEX_CRIMSON if highlight_cell == "FN" else HEX_SLATE_BLUE)

    draw_cm(
        ax1,
        [[n_test_legit, 0], [95, 0]],
        'Dummy "All-Legit" Baseline',
        "Acc: 99.83%  |  Recall: 0.00%\nF1: 0.000  (95 Missed Frauds)",
        highlight_cell="FN",
    )
    draw_cm(
        ax2,
        [[tn_l, fp_l], [fn_l, tp_l]],
        "Real #1 LightGBM (Step 13)",
        f"Acc: 99.96%  |  Recall: 80.00%\nF1: {lgbm_row['F1-Score']:.4f}  |  Prec: {lgbm_row['Precision']*100:.1f}%",
        highlight_cell="NONE",
    )
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.22, wspace=0.48)
    fig.savefig(chart_path("s09_confusion_matrix_paradox.png"), dpi=300, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S10: Real ROC vs. PR Curves (Top 3 Fast Supervised + Isolation Forest)
    # -------------------------------------------------------------------------
    df = df_raw.drop_duplicates().reset_index(drop=True)
    feat_all = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
    X_all, y_all = df[feat_all].copy(), df["Class"].to_numpy(dtype=int)

    X_tr_r, X_tmp_r, y_tr, y_tmp = train_test_split(X_all, y_all, test_size=0.40, stratify=y_all, random_state=SEED)
    X_va_r, X_te_r, y_va, y_te = train_test_split(X_tmp_r, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    sup_sc = RobustScaler()
    X_tr_s, X_va_s, X_te_s = X_tr_r.copy(), X_va_r.copy(), X_te_r.copy()
    X_tr_s[["Time", "Amount"]] = sup_sc.fit_transform(X_tr_r[["Time", "Amount"]])
    X_va_s[["Time", "Amount"]] = sup_sc.transform(X_va_r[["Time", "Amount"]])
    X_te_s[["Time", "Amount"]] = sup_sc.transform(X_te_r[["Time", "Amount"]])

    semi_sc = RobustScaler()
    X_tr_n = X_tr_r.loc[y_tr == 0].copy()
    X_te_n = X_te_r.copy()
    X_tr_n[["Time", "Amount"]] = semi_sc.fit_transform(X_tr_r.loc[y_tr == 0, ["Time", "Amount"]])
    X_te_n[["Time", "Amount"]] = semi_sc.transform(X_te_r[["Time", "Amount"]])

    # Recompute exact Step 13 models for genuine test curves
    m_lgb = lgb.LGBMClassifier(
        n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=20.0,
        reg_alpha=1.0, reg_lambda=5.0, random_state=SEED, n_jobs=-1, verbose=-1,
    )
    m_lgb.fit(X_tr_s, y_tr, eval_set=[(X_va_s, y_va)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(50, verbose=False)])
    sc_lgb = m_lgb.predict_proba(X_te_s)[:, 1]

    m_xgb = XGBClassifier(
        n_estimators=1500, learning_rate=0.03, max_depth=5, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=20.0, max_delta_step=2,
        reg_alpha=1.0, reg_lambda=5.0, tree_method="hist", eval_metric="aucpr",
        early_stopping_rounds=50, n_jobs=-1, random_state=SEED,
    )
    m_xgb.fit(X_tr_s, y_tr, eval_set=[(X_va_s, y_va)], verbose=False)
    sc_xgb = m_xgb.predict_proba(X_te_s)[:, 1]

    m_cb = CatBoostClassifier(
        iterations=1500, learning_rate=0.04, depth=6, l2_leaf_reg=5.0,
        class_weights=[1.0, 20.0], eval_metric="PRAUC", early_stopping_rounds=50,
        random_seed=SEED, thread_count=-1, verbose=False,
    )
    m_cb.fit(X_tr_s, y_tr, eval_set=(X_va_s, y_va), use_best_model=True)
    sc_cb = m_cb.predict_proba(X_te_s)[:, 1]

    m_iso = IsolationForest(n_estimators=300, max_samples=256, contamination=0.0017,
                            max_features=1.0, n_jobs=-1, random_state=SEED)
    m_iso.fit(X_tr_n)
    sc_iso = -m_iso.decision_function(X_te_n)

    curve_specs = [
        ("LightGBM (#1)", sc_lgb, HEX_CRIMSON, "-", 2.4),
        ("XGBoost (#3)", sc_xgb, HEX_SLATE_BLUE, "-", 1.9),
        ("CatBoost (#4)", sc_cb, HEX_CHARCOAL, "--", 1.6),
        ("Isolation Forest (#9)", sc_iso, HEX_SLATE, ":", 2.0),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 4.4), dpi=300)
    for label, sc, col, ls, lw in curve_specs:
        fpr, tpr, _ = roc_curve(y_te, sc)
        ra = roc_auc_score(y_te, sc)
        ax1.plot(fpr, tpr, color=col, ls=ls, lw=lw, label=f"{label} ({ra:.3f})")

        prec, rec, _ = precision_recall_curve(y_te, sc)
        ap = average_precision_score(y_te, sc)
        ax2.plot(rec, prec, color=col, ls=ls, lw=lw, label=f"{label} ({ap:.3f})")

    ax1.plot([0, 1], [0, 1], color=HEX_HAIRLINE, ls="--", lw=1.0)
    despine(ax1)
    ax1.set_title("A. Real ROC Curves (All > 0.95!)", loc="left", fontsize=11, pad=10)
    ax1.set_xlabel("False Positive Rate", fontweight="bold")
    ax1.set_ylabel("True Positive Rate (Recall)", fontweight="bold")
    ax1.legend(frameon=False, fontsize=8.3, loc="lower right")
    ax1.grid(True, linestyle="--", alpha=0.3, color=HEX_HAIRLINE)

    ax2.axhline(y_te.mean(), color=HEX_HAIRLINE, ls="--", lw=1.1, label="Random (0.0017)")
    despine(ax2)
    ax2.set_title("B. Real PR Curves (True Gap)", loc="left", fontsize=11, pad=10)
    ax2.set_xlabel("Recall", fontweight="bold")
    ax2.set_ylabel("Precision", fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.3, loc="center left", bbox_to_anchor=(0.03, 0.56))
    ax2.grid(True, linestyle="--", alpha=0.3, color=HEX_HAIRLINE)

    fig.tight_layout(w_pad=1.6)
    fig.savefig(chart_path("s10_real_pr_vs_roc.png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S11: Full 10-Algorithm Leaderboard (Sorted Horizontal Bar Chart)
    # -------------------------------------------------------------------------
    lb_plot = lb.sort_values("PR-AUC", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    y_pos = np.arange(len(lb_plot))
    colors_lb = []
    for _, r in lb_plot.iterrows():
        if r["Rank"] == 1:
            colors_lb.append(HEX_CRIMSON)
        elif r["Paradigm"] == "Supervised":
            colors_lb.append(HEX_SLATE_BLUE)
        else:
            colors_lb.append("#8A9AB0")

    bars = ax.barh(y_pos, lb_plot["PR-AUC"], color=colors_lb, height=0.62)
    ax.axvline(0.0017, color=HEX_SLATE, ls=":", lw=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [f"#{int(r['Rank'])}  {r['Algorithm']}" for _, r in lb_plot.iterrows()],
        fontsize=9.6, fontweight="bold", color=HEX_CHARCOAL,
    )
    ax.set_xlim(0, 1.42)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    despine(ax)
    ax.xaxis.grid(True, linestyle="--", alpha=0.35, color=HEX_HAIRLINE)
    ax.set_axisbelow(True)
    ax.set_xlabel("Test PR-AUC (Primary Ranking Metric)", fontweight="bold")
    ax.set_title("All 10 Algorithms Ranked by Test PR-AUC (N = 56,746)", loc="left", pad=30, fontsize=12)

    for bar, (_, r) in zip(bars, lb_plot.iterrows()):
        is_win = r["Rank"] == 1
        ax.text(
            r["PR-AUC"] + 0.018,
            bar.get_y() + bar.get_height() / 2,
            f"{r['PR-AUC']:.4f}  (F1 {r['F1-Score']:.3f} | Rec {r['Recall']:.2f})",
            va="center", ha="left", fontsize=8.8,
            fontweight="bold" if is_win else "normal",
            color=HEX_CRIMSON if is_win else HEX_CHARCOAL,
        )

    from matplotlib.patches import Patch
    leg = [
        Patch(facecolor=HEX_CRIMSON, label="#1 Winner (LightGBM)"),
        Patch(facecolor=HEX_SLATE_BLUE, label="Supervised (06–10)"),
        Patch(facecolor="#8A9AB0", label="Semi-Supervised (01–05)"),
    ]
    ax.legend(handles=leg, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=8.8)
    fig.tight_layout()
    fig.savefig(chart_path("s11_leaderboard_prauc.png"), dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Chart S12: Performance vs. Speed Trade-Off (Log Time vs. PR-AUC Scatter)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.6, 5.0), dpi=300)

    frontier_names = ["01. Isolation Forest", "08. CatBoost", "06. LightGBM"]
    fr_pts = lb[lb["Algorithm"].isin(frontier_names)].sort_values("Execution Time (s)")
    ax.plot(fr_pts["Execution Time (s)"], fr_pts["PR-AUC"],
            color=HEX_CRIMSON, ls="--", lw=1.3, alpha=0.7, zorder=1)

    sweet = plt.Rectangle((8.0, 0.77), 7.5, 0.125, facecolor="#E8EEF5", edgecolor=HEX_SLATE_BLUE,
                          ls=":", lw=1.0, alpha=0.45, zorder=0)
    ax.add_patch(sweet)
    ax.text(11.75, 0.908, "Optimal GBDT Zone\n(9–13s, PR-AUC > 0.80)", ha="center", va="bottom",
            fontsize=8.3, fontweight="bold", color=HEX_SLATE_BLUE)

    offsets = {
        "06. LightGBM": (10, 10, "left"),
        "10. Focal-Loss MLP": (-10, 6, "right"),
        "07. XGBoost": (10, -7, "left"),
        "08. CatBoost": (-10, -2, "right"),
        "09. Balanced RF": (10, -10, "left"),
        "03. GMM": (10, 4, "left"),
        "04. Local Outlier Factor": (-10, 6, "right"),
        "02. Deep Autoencoder": (-10, 10, "right"),
        "01. Isolation Forest": (10, 8, "left"),
        "05. SGD One-Class SVM": (10, -12, "left"),
    }

    for _, r in lb.iterrows():
        is_win = r["Rank"] == 1
        is_sup = r["Paradigm"] == "Supervised"
        col = HEX_CRIMSON if is_win else (HEX_SLATE_BLUE if is_sup else HEX_SLATE)
        marker = "o" if is_sup else "D"
        size = 125 if is_win else 80
        ax.scatter(r["Execution Time (s)"], r["PR-AUC"], color=col, marker=marker,
                   s=size, edgecolors=HEX_CANVAS, linewidths=0.9, zorder=3)
        dx, dy, ha = offsets[r["Algorithm"]]
        short = r["Algorithm"].split(". ", 1)[1]
        ax.annotate(
            f"{short} ({r['PR-AUC']:.3f}, {r['Execution Time (s)']:.1f}s)",
            xy=(r["Execution Time (s)"], r["PR-AUC"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha, va="center",
            fontsize=8.3,
            fontweight="bold" if is_win else "normal",
            color=col,
        )

    ax.set_xscale("log")
    ax.set_xlim(4.2, 130)
    ax.set_ylim(0.02, 1.00)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f"{int(x)}s" if x >= 1 else f"{x:.1f}s"))
    despine(ax)
    ax.grid(True, which="major", linestyle="--", alpha=0.35, color=HEX_HAIRLINE)
    ax.set_axisbelow(True)
    ax.set_xlabel("Execution Time — Training + Scoring (Seconds, Log Scale)", fontweight="bold")
    ax.set_ylabel("Test PR-AUC", fontweight="bold")
    ax.set_title("Model Efficiency Frontier: PR-AUC vs. Execution Time", loc="left", pad=30, fontsize=12)

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=HEX_CRIMSON, markersize=8.5, label="#1 LightGBM"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=HEX_SLATE_BLUE, markersize=7.5, label="Supervised"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=HEX_SLATE, markersize=6.5, label="Semi-Supervised"),
        Line2D([0], [0], color=HEX_CRIMSON, ls="--", lw=1.3, label="Efficiency Frontier"),
    ]
    ax.legend(handles=legend_handles, frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0.0, 1.01), fontsize=8.3)
    fig.tight_layout()
    fig.savefig(chart_path("s12_speed_vs_prauc.png"), dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)

    print("All 10 high-res (300 DPI) charts generated in assets/charts/.")


# =============================================================================
# PPTX HELPER FUNCTIONS (SWISS EDITORIAL — FLAT, CLEAN, ZERO SHADOWS/BOX-SLOP)
# =============================================================================
def set_bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_line(slide, x, y, w, h, color):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_flat_rect(slide, x, y, w, h, fill_color, border_color=None, border_pt=0.75):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def add_text(slide, x, y, w, h, text, size=12, bold=False, color=C_CHARCOAL,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_editorial_bullets(slide, x, y, w, h, items, size=12.5, space_after=14, accent=C_SLATE_BLUE):
    """Add 3-4 crisp Swiss editorial bullet fragments: ('Bold Keyword:', 'short text')."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.25
        r_mark = p.add_run()
        r_mark.text = "—  "
        r_mark.font.name = FONT
        r_mark.font.size = Pt(size)
        r_mark.font.bold = True
        r_mark.font.color.rgb = accent

        r_lead = p.add_run()
        r_lead.text = lead + " "
        r_lead.font.name = FONT
        r_lead.font.size = Pt(size)
        r_lead.font.bold = True
        r_lead.font.color.rgb = C_CHARCOAL

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT
        r_body.font.size = Pt(size)
        r_body.font.color.rgb = C_SLATE
    return tb


def add_editorial_header(slide, kicker, action_title, crimson_bar=False):
    set_bg(slide, C_CANVAS)
    # Thin top editorial rule
    add_line(slide, 0.65, 0.36, 0.55, 0.045, C_CRIMSON if crimson_bar else C_SLATE_BLUE)
    add_text(slide, 1.32, 0.25, 6.0, 0.28, kicker.upper(), size=9, bold=True, color=C_SLATE)
    add_text(slide, 0.65, 0.54, 12.03, 0.72, action_title, size=24, bold=True, color=C_CHARCOAL)
    add_line(slide, 0.65, 1.30, 12.03, 0.015, C_HAIRLINE)


def add_editorial_footer(slide, slide_num, source_note, dark=False):
    fg = C_SLATE if not dark else RGBColor(0x94, 0xA3, 0xB8)
    if not dark:
        add_line(slide, 0.65, 7.04, 12.03, 0.012, C_LIGHT_RULE)
    else:
        add_line(slide, 0.65, 7.04, 12.03, 0.012, C_DARK_RULE)
    add_text(slide, 0.65, 7.10, 9.8, 0.28, source_note, size=8.5, color=fg)
    add_text(slide, 11.4, 7.10, 1.28, 0.28, f"{slide_num} / {TOTAL_SLIDES}", size=8.5, bold=True, color=fg, align=PP_ALIGN.RIGHT)


def add_kpi_callout(slide, x, y, w, value, label, sublabel, accent=C_CRIMSON):
    add_line(slide, x, y, 0.06, 1.28, accent)
    add_text(slide, x + 0.22, y - 0.04, w - 0.25, 0.58, value, size=34, bold=True, color=accent)
    add_text(slide, x + 0.22, y + 0.58, w - 0.25, 0.32, label, size=12, bold=True, color=C_CHARCOAL)
    add_text(slide, x + 0.22, y + 0.90, w - 0.25, 0.32, sublabel, size=10, color=C_SLATE)


def build_presentation(lb: pd.DataFrame):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: TITLE SLIDE (Dark Navy Minimalist Editorial)
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_DARK)

    # Thin crimson editorial accent line
    add_line(s1, 0.90, 1.68, 1.15, 0.06, C_CRIMSON)
    add_text(s1, 0.90, 1.92, 11.0, 0.34, "EXECUTIVE DATA SCIENCE BRIEFING  |  FRAUD ANALYTICS",
             size=10.5, bold=True, color=C_DARK_TEXT_SUB)
    add_text(s1, 0.90, 2.38, 11.2, 1.20, "Credit Card Anomaly Detection",
             size=44, bold=True, color=C_CANVAS)
    add_text(s1, 0.90, 3.60, 10.6, 0.85,
             "Empirical EDA and 10-Algorithm Imbalanced Benchmark\non European Cardholder Transactions (creditcard.csv)",
             size=19, color=C_DARK_TEXT_SUB)

    # Clean bottom summary strip separated by subtle hairlines
    add_line(s1, 0.90, 5.25, 11.53, 0.015, C_DARK_RULE)
    strip = [
        ("284,807", "Transactions (48h)"),
        ("492  (0.1727%)", "Fraudulent Cases"),
        ("10 Algorithms", "Benchmarked (Step 13)"),
        ("0.8578 PR-AUC", "Winner: LightGBM (9.75s)"),
    ]
    for i, (v, l) in enumerate(strip):
        sx = 0.90 + i * 2.95
        add_text(s1, sx, 5.46, 2.75, 0.44, v, size=20, bold=True,
                 color=C_CRIMSON if i == 3 else C_CANVAS)
        add_text(s1, sx, 5.92, 2.75, 0.32, l, size=10, color=C_DARK_TEXT_SUB)
    add_line(s1, 0.90, 6.45, 11.53, 0.015, C_DARK_RULE)

    add_editorial_footer(s1, 1, "Source: creditcard.csv & benchmark_results.csv  |  2026-12-22", dark=True)

    # =========================================================================
    # SLIDE 2: PROJECT OVERVIEW & END-TO-END PIPELINE (Native Vector Diagram)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    add_editorial_header(
        s2,
        "01  |  Project Overview",
        "A Leak-Free Five-Stage Pipeline Evaluates 10 Models on 283,726 Unique Rows",
    )

    # Native horizontal 5-stage editorial workflow (flat shapes, top accent rule, arrows)
    stages = [
        ("STAGE 1", "Raw Dataset", "creditcard.csv\n284,807 rows\n30 features + Class", C_SLATE_BLUE),
        ("STAGE 2", "Deduplicate & Split", "Drop 1,081 duplicates\nStratified 60/20/20\nTrain / Val / Test", C_SLATE_BLUE),
        ("STAGE 3", "Leak-Free Scaling", "RobustScaler on\nTime & Amount fit\nstrictly on Train", C_SLATE_BLUE),
        ("STAGE 4", "10 Models", "5 Semi-Supervised\n(Class 0 only) +\n5 Supervised", C_SLATE_BLUE),
        ("STAGE 5", "Real Leaderboard", "Val F1 threshold\nUntouched Test\nPR-AUC ranking", C_CRIMSON),
    ]
    base_y = 2.05
    w_box, h_box, gap = 2.12, 2.25, 0.36
    for idx, (st, head, desc, col) in enumerate(stages):
        bx = 0.65 + idx * (w_box + gap)
        add_flat_rect(s2, bx, base_y, w_box, h_box, RGBColor(0xFF, 0xFF, 0xFF), border_color=C_HAIRLINE, border_pt=0.8)
        add_line(s2, bx, base_y, w_box, 0.07, col)
        add_text(s2, bx + 0.14, base_y + 0.18, w_box - 0.28, 0.25, st, size=8.5, bold=True, color=C_SLATE)
        add_text(s2, bx + 0.14, base_y + 0.45, w_box - 0.28, 0.36, head, size=13, bold=True, color=col)
        add_text(s2, bx + 0.14, base_y + 0.90, w_box - 0.28, 1.20, desc, size=10.5, color=C_CHARCOAL)
        if idx < len(stages) - 1:
            ax_x = bx + w_box + 0.07
            add_text(s2, ax_x, base_y + 0.90, 0.22, 0.40, "→", size=18, bold=True, color=C_SLATE, align=PP_ALIGN.CENTER)

    # Bottom 3 editorial bullets across open whitespace
    add_line(s2, 0.65, 4.78, 12.03, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s2, 0.65, 5.02, 12.03, 1.85, [
        ("Deduplication Prevents Leakage:", "Removing 1,081 exact duplicates (19 frauds) stops identical records crossing splits."),
        ("Strict Scaling Isolation:", "Scalers fit exclusively on training data; semi-supervised scalers use Class 0 only."),
        ("Honest Operating Thresholds:", "Decision cutoffs tune on Validation (56,745 rows) before scoring untouched Test (56,746 rows)."),
    ], size=12, space_after=10)

    add_editorial_footer(s2, 2, "Pipeline implemented in benchmark_all_models.py (seed=42; PyTorch CUDA enabled)")

    # =========================================================================
    # SLIDE 3: EDA — SEVERE CLASS IMBALANCE (Chart Left, KPI + Bullets Right)
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    add_editorial_header(
        s3,
        "02  |  Exploratory Data Analysis",
        "Fraud Represents Just 0.1727% of Transactions—a 578 : 1 Imbalance",
        crimson_bar=True,
    )
    s3.shapes.add_picture(chart_path("s03_class_imbalance.png"),
                          Inches(0.65), Inches(1.55), width=Inches(7.35))

    # Right column: KPI + 3 short bullets
    add_kpi_callout(s3, 8.38, 1.75, 4.30, "492 Frauds", "Out of 284,807 Transactions",
                    "473 unique frauds after deduplication (598.8 : 1)", accent=C_CRIMSON)
    add_line(s3, 8.38, 3.32, 4.30, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s3, 8.38, 3.58, 4.30, 3.10, [
        ("Zero Missing Values:", "All 31 numeric columns have 0 NaNs and 0 infinities."),
        ("Duplicate Concentration:", "3.86% of fraud rows (19/492) are exact duplicates."),
        ("Accuracy Trap:", "Predicting all-Legit yields 99.83% accuracy with zero detection."),
    ], size=12, space_after=16, accent=C_CRIMSON)

    add_editorial_footer(s3, 3, "Source: Full EDA of creditcard.csv (20261222.md)")

    # =========================================================================
    # SLIDE 4: EDA — AMOUNT & TIME BEHAVIOR (Bullets Left, Chart Right)
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    add_editorial_header(
        s4,
        "02  |  Exploratory Data Analysis",
        "Fraud Spikes 10x Overnight and Clusters in Micro-Amounts Under $1",
        crimson_bar=True,
    )
    add_kpi_callout(s4, 0.65, 1.72, 4.45, "1.71% Rate", "Peak Overnight Risk at Hour 2",
                    "~10x the 0.173% baseline (57 frauds in 3,328 txns)", accent=C_CRIMSON)
    add_line(s4, 0.65, 3.26, 4.45, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s4, 0.65, 3.50, 4.45, 3.30, [
        ("Card-Testing Peak:", "36.8% of frauds (181/492) occur at Amount <= $1."),
        ("Bimodal Fraud Value:", "Lower median ($9.25 vs $22) yet higher mean ($122 vs $88)."),
        ("Extreme Right Skew:", "Amount skewness is 16.98 (max $25,691); requires RobustScaler."),
        ("Diurnal Vulnerability:", "Legit volume drops sharply overnight while fraud persists."),
    ], size=11.8, space_after=13, accent=C_SLATE_BLUE)

    s4.shapes.add_picture(chart_path("s04_amount_time.png"),
                          Inches(5.38), Inches(1.48), width=Inches(7.30))

    add_editorial_footer(s4, 4, "Source: creditcard.csv (48-hour span: 0–172,792 seconds; $0–$25,691.16)")

    # =========================================================================
    # SLIDE 5: EDA — MOST DISCRIMINATIVE FEATURES (Chart Left, Bullets Right)
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    add_editorial_header(
        s5,
        "02  |  Exploratory Data Analysis",
        "V17, V14, and V12 Drive Strongest Fraud Separation Across PCA Space",
        crimson_bar=True,
    )
    s5.shapes.add_picture(chart_path("s05_discriminative_features.png"),
                          Inches(0.65), Inches(1.62), width=Inches(7.95))

    add_kpi_callout(s5, 8.92, 1.75, 3.75, "r = +0.97", "Fraud-Only V17–V18 Collinearity",
                    "vs. 0.0000 across the full orthogonal dataset", accent=C_SLATE_BLUE)
    add_line(s5, 8.92, 3.32, 3.75, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s5, 8.92, 3.58, 3.75, 3.15, [
        ("Sharp Tail Shifts:", "V14 (KS=0.84), V10 (0.80), and V17 (r=-0.33) separate classes."),
        ("Broken Orthogonality:", "Fraud collapses onto a tight joint PCA manifold."),
        ("Keep Tail Outliers:", "Fraud sits 3–8 std in tails; outlier pruning deletes signal."),
    ], size=11.8, space_after=16, accent=C_CRIMSON)

    add_editorial_footer(s5, 5, "Source: Pearson correlation & KDE analysis on creditcard.csv (20261222.md)")

    # =========================================================================
    # SLIDE 6: TAXONOMY OF THE 10 ALGORITHMS (Bullets Left, Quadrant Right)
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    add_editorial_header(
        s6,
        "03  |  Algorithm Taxonomy",
        "Ten Benchmarked Models Span Semi-Supervised Detectors and Supervised Ensembles",
    )
    add_editorial_bullets(s6, 0.65, 1.85, 4.45, 4.70, [
        ("Five Semi-Supervised:", "Train strictly on normal Class 0 to detect novel anomalies."),
        ("Five Supervised Models:", "Use labeled frauds with class weights, undersampling, or Focal Loss."),
        ("Clear Performance Divide:", "All five supervised models clear 0.80 PR-AUC vs. 0.69 max semi-supervised."),
        ("Hybrid Potential:", "GMM density scores can enrich tree ensembles for zero-day defense."),
    ], size=12, space_after=18, accent=C_SLATE_BLUE)

    s6.shapes.add_picture(chart_path("s06_taxonomy_quadrant.png"),
                          Inches(5.32), Inches(1.52), width=Inches(7.36))

    add_editorial_footer(s6, 6, "Source: Step 13 Benchmark (benchmark_results.csv; Test PR-AUC shown in quadrant)")

    # =========================================================================
    # SLIDE 7: UNSUPERVISED MODELS OVERVIEW (Chart Left, Bullets Right)
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    add_editorial_header(
        s7,
        "03  |  Unsupervised / Semi-Supervised Models",
        "GMM Leads Semi-Supervised Models at 0.6943 PR-AUC; Others Lag Below 0.43",
    )
    s7.shapes.add_picture(chart_path("s07_unsupervised_overview.png"),
                          Inches(0.65), Inches(1.60), width=Inches(7.65))

    add_kpi_callout(s7, 8.62, 1.72, 4.05, "0.10–0.69", "Semi-Supervised PR-AUC Range",
                    "Runtime: 5.98s (iForest) to 78.15s (Autoencoder)", accent=C_SLATE_BLUE)
    add_line(s7, 8.62, 3.28, 4.05, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s7, 8.62, 3.52, 4.05, 3.25, [
        ("GMM Standout (0.824 F1):", "Quantile-Gaussian covariance catches 75/95 frauds with zero fraud labels."),
        ("LOF Mid-Tier (0.427):", "Local density catches 48 frauds but needs 30k subsampling (59.9s)."),
        ("High False Alarms:", "Autoencoder, iForest, and OC-SVM trigger 168–279 false positives."),
    ], size=11.8, space_after=16, accent=C_SLATE_BLUE)

    add_editorial_footer(s7, 7, "Source: Step 13 Benchmark — models fit exclusively on 169,951 normal training rows")

    # =========================================================================
    # SLIDE 8: SUPERVISED & BOOSTING MODELS OVERVIEW (Bullets Left, Chart Right)
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    add_editorial_header(
        s8,
        "03  |  Supervised Imbalanced Models",
        "All Five Supervised Classifiers Exceed 0.80 PR-AUC, Led by LightGBM",
        crimson_bar=True,
    )
    add_kpi_callout(s8, 0.65, 1.72, 4.25, "0.80–0.86", "Supervised PR-AUC Range",
                    "Runtime: 9.40s (CatBoost) to 94.00s (Focal MLP)", accent=C_CRIMSON)
    add_line(s8, 0.65, 3.28, 4.25, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s8, 0.65, 3.52, 4.25, 3.30, [
        ("LightGBM (#1 Overall):", "Top PR-AUC (0.8578) and F1 (0.8636) in just 9.75s."),
        ("XGBoost Precision (97.3%):", "Only 2 false positives across 56,651 normal test rows."),
        ("CatBoost Recall (82.1%):", "Catches the most frauds (78/95) in the fastest supervised time (9.40s)."),
        ("Focal-Loss MLP (#2 PR-AUC):", "Matches GBDTs (0.8561) but runs ~10x slower (94.0s)."),
    ], size=11.6, space_after=13, accent=C_CRIMSON)

    s8.shapes.add_picture(chart_path("s08_supervised_overview.png"),
                          Inches(5.15), Inches(1.56), width=Inches(7.55))

    add_editorial_footer(s8, 8, "Source: Step 13 Benchmark (benchmark_results.csv; thresholds tuned on Validation)")

    # =========================================================================
    # SLIDE 9: WHY ACCURACY FAILS ON FRAUD DATA (Confusion Matrix Left, Text Right)
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    add_editorial_header(
        s9,
        "04  |  Imbalanced Evaluation",
        "A Dummy Classifier Scores 99.83% Accuracy While Missing All 95 Test Frauds",
        crimson_bar=True,
    )
    s9.shapes.add_picture(chart_path("s09_confusion_matrix_paradox.png"),
                          Inches(0.65), Inches(1.70), width=Inches(7.90))

    add_kpi_callout(s9, 8.88, 1.78, 3.80, "0.00% Recall", "Despite 99.83% Accuracy",
                    "Dummy model misses 95 of 95 real test frauds", accent=C_CRIMSON)
    add_line(s9, 8.88, 3.34, 3.80, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s9, 8.88, 3.60, 3.80, 3.10, [
        ("Majority Dominance:", "56,651 True Negatives mask complete failure on 95 frauds."),
        ("LightGBM Reality:", "Catches 76 frauds with just 5 false alarms (93.8% precision)."),
        ("Asymmetric Cost:", "Every missed fraud (FN) causes direct chargeback loss."),
    ], size=11.8, space_after=16, accent=C_CRIMSON)

    add_editorial_footer(s9, 9, "Source: Actual Test Split confusion counts (N = 56,746; 95 frauds; benchmark_results.csv)")

    # =========================================================================
    # SLIDE 10: EVALUATION METRICS — PR-AUC VS ROC-AUC (Text Left, Real Curves Right)
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    add_editorial_header(
        s10,
        "04  |  Evaluation Metrics",
        "PR-AUC Exposes False-Alarm Failures That 0.95+ ROC-AUC Completely Hides",
        crimson_bar=True,
    )
    add_editorial_bullets(s10, 0.65, 1.80, 4.35, 4.85, [
        ("PR-AUC (Primary Metric):", "Ignores True Negatives; exposes Isolation Forest collapse (0.120 vs 0.858)."),
        ("ROC-AUC (Misleading Alone):", "FPR divides by 56,651 negatives, inflating weak models above 0.95."),
        ("Recall (TP / [TP+FN]):", "Measures share of actual fraud caught; CatBoost leads at 82.1%."),
        ("F1-Score (Harmonic Mean):", "Balances alert purity and fraud capture at the tuned cutoff."),
    ], size=12, space_after=18, accent=C_SLATE_BLUE)

    s10.shapes.add_picture(chart_path("s10_real_pr_vs_roc.png"),
                           Inches(5.18), Inches(1.66), width=Inches(7.52))

    add_editorial_footer(s10, 10, "Source: Real Test Split ROC & PR curves computed on creditcard.csv (seed=42)")

    # =========================================================================
    # SLIDE 11: REAL 10-ALGORITHM LEADERBOARD (Chart Left, Summary Strip Right)
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    add_editorial_header(
        s11,
        "05  |  Benchmark Leaderboard",
        "LightGBM Tops the 10-Model Leaderboard at 0.8578 PR-AUC and 0.8636 F1",
        crimson_bar=True,
    )
    s11.shapes.add_picture(chart_path("s11_leaderboard_prauc.png"),
                           Inches(0.65), Inches(1.50), width=Inches(8.55))

    add_kpi_callout(s11, 9.42, 1.72, 3.28, "0.8578", "#1 LightGBM PR-AUC",
                    "F1: 0.8636 | Rec: 80.0% | 9.75s", accent=C_CRIMSON)
    add_line(s11, 9.42, 3.26, 3.28, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s11, 9.42, 3.52, 3.28, 3.25, [
        ("Tight Top Three:", "LightGBM (0.858), Focal MLP (0.856), and XGBoost (0.851) lead."),
        ("Lowest False Alarms:", "XGBoost flags just 2 false positives (97.3% precision)."),
        ("Best Unsupervised:", "GMM ranks #6 overall (0.694 PR-AUC, 0.824 F1)."),
    ], size=11.3, space_after=15, accent=C_SLATE_BLUE)

    add_editorial_footer(s11, 11, "Source: Exact Step 13 leaderboard (benchmark_results.csv; sorted by Test PR-AUC)")

    # =========================================================================
    # SLIDE 12: PERFORMANCE VS SPEED TRADE-OFF (Bullets Left, Scatter Right)
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    add_editorial_header(
        s12,
        "05  |  Efficiency Frontier",
        "Gradient Boosted Trees Dominate the Efficiency Frontier Under 11 Seconds",
        crimson_bar=True,
    )
    add_kpi_callout(s12, 0.65, 1.72, 4.25, "9.75 sec", "LightGBM Train + Score Time",
                    "9.6x faster than #2 Focal-Loss MLP (94.00s)", accent=C_CRIMSON)
    add_line(s12, 0.65, 3.26, 4.25, 0.015, C_LIGHT_RULE)
    add_editorial_bullets(s12, 0.65, 3.52, 4.25, 3.25, [
        ("Optimal GBDT Zone:", "CatBoost (9.4s), LightGBM (9.8s), and XGBoost (10.5s) sit on the frontier."),
        ("Neural Cost Trade-Off:", "Focal-Loss MLP matches PR-AUC (0.856) at 10x runtime cost."),
        ("Fast Anomaly Screening:", "Isolation Forest runs in 5.98s, suited only as a meta-feature."),
    ], size=11.8, space_after=16, accent=C_SLATE_BLUE)

    s12.shapes.add_picture(chart_path("s12_speed_vs_prauc.png"),
                           Inches(5.12), Inches(1.56), width=Inches(7.58))

    add_editorial_footer(s12, 12, "Source: Step 13 wall-clock execution times vs. Test PR-AUC (benchmark_results.csv)")

    # =========================================================================
    # SLIDE 13: CONCLUSION & PRODUCTION RECOMMENDATIONS (Dark Navy Closing)
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    set_bg(s13, C_DARK)

    add_line(s13, 0.75, 0.50, 0.85, 0.055, C_CRIMSON)
    add_text(s13, 1.75, 0.38, 6.0, 0.28, "06  |  CONCLUSIONS & PRODUCTION RECOMMENDATIONS",
             size=9.5, bold=True, color=C_DARK_TEXT_SUB)
    add_text(s13, 0.75, 0.72, 11.83, 0.82,
             "Deploy LightGBM with Leak-Free Scaling and Validation-Tuned Thresholds",
             size=26, bold=True, color=C_CANVAS)
    add_line(s13, 0.75, 1.62, 11.83, 0.015, C_DARK_RULE)

    recs = [
        ("01", "Primary Production Winner: LightGBM",
         "0.8578 PR-AUC  |  0.8636 F1  |  93.8% Precision  |  9.75s",
         "Delivers the strongest overall fraud capture and speed. Choose XGBoost (97.3% precision, only 2 FP) if customer friction dominates, or CatBoost (82.1% recall, 9.40s) to maximize fraud caught.",
         C_CRIMSON),
        ("02", "Fastest Viable & Unsupervised Complement: CatBoost + GMM",
         "CatBoost: 9.40s (0.8240 PR-AUC)  |  GMM: 0.6943 PR-AUC (Zero Fraud Labels)",
         "CatBoost is the fastest top-tier classifier on the efficiency frontier. Pair supervised trees with Quantile-GMM density scores (0.8242 F1 unsupervised) to flag novel zero-day anomalies.",
         C_DARK_TEXT_SUB),
        ("03", "Non-Negotiable Deployment Guardrails",
         "Deduplicate  →  Fit Scalers on Train  →  Tune Threshold on Val PR Curve",
         "Drop the 1,081 exact duplicates before splitting, never fit RobustScaler on full data, retain tail outliers where fraud concentrates, and monitor PR-AUC plus overnight Hour 2–4 drift.",
         C_DARK_TEXT_SUB),
    ]

    for idx, (num, title, stat, body, num_col) in enumerate(recs):
        ry = 1.98 + idx * 1.62
        add_text(s13, 0.75, ry, 0.85, 0.55, num, size=26, bold=True, color=num_col)
        add_line(s13, 1.68, ry + 0.08, 0.03, 1.25, C_CRIMSON if idx == 0 else C_DARK_RULE)
        add_text(s13, 1.92, ry - 0.02, 10.65, 0.36, title, size=15.5, bold=True, color=C_CANVAS)
        add_text(s13, 1.92, ry + 0.36, 10.65, 0.28, stat, size=10.5, bold=True,
                 color=C_CRIMSON if idx == 0 else C_CANVAS)
        add_text(s13, 1.92, ry + 0.68, 10.65, 0.72, body, size=11, color=C_DARK_TEXT_SUB)
        if idx < 2:
            add_line(s13, 1.92, ry + 1.46, 10.65, 0.012, C_DARK_RULE)

    add_editorial_footer(
        s13,
        13,
        "Reproducible Artifacts: creditcard.csv  |  20261222.md  |  benchmark_all_models.py  |  benchmark_results.csv",
        dark=True,
    )

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))
    print(f"Saved executive presentation: {OUT_PPTX} ({len(prs.slides)} slides)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-charts", action="store_true")
    args = parser.parse_args()

    lb = pd.read_csv(RESULTS_CSV)
    if not args.skip_charts:
        df_raw = pd.read_csv(DATA_PATH)
        generate_all_charts(df_raw, lb)
    build_presentation(lb)


if __name__ == "__main__":
    main()
