"""Bespoke Editorial Fintech Risk-Desk Gradio Application (G140A004_CreditCardAnomalyDetection_122926_AGY)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
ALGORITHMS_DIR = PROJECT_ROOT / "algorithms"

KEY_FEATURES = ["Amount", "Time", "V17", "V14", "V12", "V10", "V11", "V4", "V16", "V7"]
SERIES = ["#1b4d3e", "#2c4a6e", "#9f2b23", "#965a14", "#5c4d7d", "#4a4640"]
PLOT_FONT = dict(family="Plus Jakarta Sans, -apple-system, BlinkMacSystemFont, sans-serif", size=11.5, color="#161513")

EDITORIAL_HEAD = """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Newsreader:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
"""

EDITORIAL_CSS = """
:root,
html,
body,
.gradio-container,
.dark,
.dark .gradio-container {
  color-scheme: light !important;
  --paper: #f7f5f0;
  --surface: #ffffff;
  --ink: #111110;
  --ink-2: #2e2b27;
  --ink-3: #524d46;
  --rule: #ddd7cc;
  --rule-strong: #c4bdb0;
  --pine: #164436;
  --pine-soft: #eaf3ef;
  --oxblood: #8e1f18;
  --oxblood-soft: #fbeeed;
  --ochre: #854d0e;
  --serif: "Newsreader", Georgia, serif;
  --sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, sans-serif;
  --mono: "JetBrains Mono", Consolas, monospace;

  /* Force Gradio light-mode design tokens even when OS/Browser is in Dark Mode */
  --body-background-fill: #f7f5f0 !important;
  --body-text-color: #111110 !important;
  --body-text-color-subdued: #433f3a !important;
  --background-fill-primary: #ffffff !important;
  --background-fill-secondary: #f7f5f0 !important;
  --border-color-primary: #cfc8bc !important;
  --border-color-accent: #164436 !important;
  --block-background-fill: #ffffff !important;
  --block-border-color: #ddd7cc !important;
  --block-label-background-fill: #f3efe8 !important;
  --block-label-text-color: #1f1d1a !important;
  --block-title-text-color: #111110 !important;
  --block-info-text-color: #433f3a !important;
  --panel-background-fill: #ffffff !important;
  --panel-border-color: #ddd7cc !important;
  --input-background-fill: #ffffff !important;
  --input-background-fill-focus: #ffffff !important;
  --input-background-fill-hover: #ffffff !important;
  --input-border-color: #c4bdb0 !important;
  --input-text-color: #111110 !important;
  --input-placeholder-color: #5c564e !important;
  --table-even-background-fill: #ffffff !important;
  --table-odd-background-fill: #f8f6f1 !important;
  --table-row-focus: #eaf3ef !important;
  --table-border-color: #ddd7cc !important;
  --table-text-color: #111110 !important;
  --button-secondary-background-fill: #ffffff !important;
  --button-secondary-background-fill-hover: #efece4 !important;
  --button-secondary-text-color: #111110 !important;
  --button-secondary-border-color: #c4bdb0 !important;
  --button-primary-background-fill: #141413 !important;
  --button-primary-background-fill-hover: #2c2a27 !important;
  --button-primary-text-color: #ffffff !important;
  --checkbox-background-color: #ffffff !important;
  --checkbox-border-color: #b8b0a2 !important;
  --checkbox-label-text-color: #111110 !important;
  --checkbox-label-background-fill: #f3efe8 !important;
  --checkbox-label-background-fill-hover: #e7e1d6 !important;
  --checkbox-label-background-fill-selected: #164436 !important;
  --checkbox-label-text-color-selected: #ffffff !important;
  --slider-color: #164436 !important;
  --color-accent: #164436 !important;
  --color-accent-soft: #eaf3ef !important;
  --code-background-fill: #1a1917 !important;
  --prose-text-color: #111110 !important;
  --prose-header-text-color: #111110 !important;
  --link-text-color: #164436 !important;
}
body, .gradio-container {
  background: var(--paper) !important;
  color: #111110 !important;
  font-family: var(--sans) !important;
  max-width: 1340px !important;
  margin: 0 auto !important;
  padding-top: 12px !important;
}
/* Explicit high-contrast text on all Gradio controls, dropdowns, tables & markdown */
.gradio-container input,
.gradio-container textarea,
.gradio-container select,
.gradio-container option,
.gradio-container label,
.gradio-container .label,
.gradio-container .wrap-inner,
.gradio-container .secondary-wrap,
.gradio-container ul.options,
.gradio-container ul.options li,
.gradio-container table,
.gradio-container th,
.gradio-container td,
.gradio-container .prose,
.gradio-container .prose p,
.gradio-container .prose li,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3,
.gradio-container .prose h4,
.gradio-container .prose strong,
.gradio-container .md,
.gradio-container .md p,
.gradio-container .md li,
.gradio-container .md strong,
.gradio-container .accordion button {
  color: #111110 !important;
}
.gradio-container ul.options,
.gradio-container ul.options li,
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
  background-color: #ffffff !important;
}
.gradio-container ul.options li:hover,
.gradio-container ul.options li.selected {
  background-color: #eaf3ef !important;
  color: #111110 !important;
}
.gradio-container pre,
.gradio-container pre code,
.gradio-container .cm-editor,
.gradio-container .cm-content {
  background-color: #1a1917 !important;
  color: #f3efe8 !important;
}
.gradio-container :not(pre) > code {
  background-color: #ede8df !important;
  color: #111110 !important;
  padding: 1px 5px;
  border-radius: 3px;
}
.gradio-container input[type="radio"]:checked + span,
.gradio-container label.selected,
.gradio-container label.selected span {
  color: #ffffff !important;
}
.ed-masthead {
  background: #ffffff;
  border: 1px solid #c4bdb0;
  border-radius: 8px;
  padding: 18px 24px;
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  flex-wrap: wrap;
  gap: 16px;
  margin-bottom: 14px;
}
.ed-eyebrow {
  font-family: var(--mono);
  font-size: 11px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #164436 !important;
  font-weight: 600;
}
.ed-title {
  font-family: var(--serif);
  font-size: 27px;
  font-weight: 500;
  letter-spacing: -0.015em;
  color: #111110 !important;
  margin: 2px 0 0;
  line-height: 1.15;
}
.ed-meta {
  font-family: var(--mono);
  font-size: 11.5px;
  color: #433f3a !important;
}
.ed-ledger {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  background: #ffffff;
  border: 1px solid #c4bdb0;
  border-radius: 8px;
  overflow: hidden;
  margin-bottom: 16px;
}
.ed-cell {
  padding: 14px 18px;
  border-right: 1px solid #ddd7cc;
}
.ed-cell:last-child { border-right: none; }
.ed-lbl {
  font-size: 10.5px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #524d46 !important;
}
.ed-num {
  font-family: var(--serif);
  font-size: 28px;
  font-weight: 500;
  color: #111110 !important;
  line-height: 1.15;
  margin: 2px 0;
}
.ed-num.pine { color: #164436 !important; }
.ed-sub { font-family: var(--mono); font-size: 11px; color: #2e2b27 !important; }
.ed-verdict {
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 14px;
  align-items: center;
  padding: 16px 20px;
  border-radius: 7px;
  border: 1px solid #c4bdb0;
  background: #eaf3ef;
  color: #111110 !important;
}
.ed-verdict.fraud {
  background: #fbeeed;
  border-color: #dfb4ae;
}
.ed-kicker {
  font-family: var(--mono);
  font-size: 11px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #164436 !important;
}
.ed-verdict.fraud .ed-kicker { color: #8e1f18 !important; }
.ed-vhead {
  font-family: var(--serif);
  font-size: 24px;
  font-weight: 500;
  color: #111110 !important;
  margin: 2px 0 4px;
}
.ed-prob {
  font-family: var(--serif);
  font-size: 38px;
  font-weight: 500;
  color: #111110 !important;
  text-align: right;
  line-height: 1;
}
.ed-tier {
  display: inline-block;
  margin-top: 6px;
  font-family: var(--mono);
  font-size: 10.5px;
  font-weight: 700;
  padding: 3px 8px;
  border-radius: 4px;
  background: #ffffff;
  border: 1px solid currentColor;
}
.tier-LOW { color: #164436 !important; }
.tier-MODERATE { color: #854d0e !important; }
.tier-HIGH, .tier-CRITICAL { color: #8e1f18 !important; }
.ed-meter {
  grid-column: 1 / -1;
  height: 7px;
  background: rgba(17, 17, 16, 0.14);
  border-radius: 4px;
  position: relative;
}
.ed-meter-fill { height: 100%; border-radius: 4px; }
.ed-meter-mark { position: absolute; top: -5px; width: 2px; height: 17px; background: #111110; }
.ed-vfoot {
  grid-column: 1 / -1;
  display: flex;
  gap: 18px;
  flex-wrap: wrap;
  font-family: var(--mono);
  font-size: 11.5px;
  color: #2e2b27 !important;
  padding-top: 6px;
  border-top: 1px solid rgba(17, 17, 16, 0.10);
}
button.primary,
button.primary span {
  background: #141413 !important;
  color: #ffffff !important;
  border: 1px solid #141413 !important;
  border-radius: 6px !important;
  font-weight: 600 !important;
}
button.primary:hover { background: #2c2a27 !important; }
button.secondary,
button.secondary span {
  background: #ffffff !important;
  color: #111110 !important;
  border: 1px solid #c4bdb0 !important;
  border-radius: 6px !important;
}
.tabs > .tab-nav { border-bottom: 1px solid #c4bdb0 !important; gap: 4px !important; background: transparent !important; }
.tabs > .tab-nav > button {
  font-weight: 600 !important;
  font-size: 13px !important;
  color: #433f3a !important;
  background: transparent !important;
  border-radius: 5px 5px 0 0 !important;
}
.tabs > .tab-nav > button.selected {
  color: #111110 !important;
  font-weight: 700 !important;
  border-bottom: 2px solid #164436 !important;
  background: #ffffff !important;
}
.gr-panel, .gr-box, .block, .form {
  background: #ffffff !important;
  border-color: #ddd7cc !important;
  border-radius: 7px !important;
  box-shadow: none !important;
}
table { font-variant-numeric: tabular-nums !important; }
footer { display: none !important; }
"""


def load_resources():
    bundle = joblib.load(MODELS_DIR / "model_bundle.joblib")
    samples = json.loads((MODELS_DIR / "sample_transactions.json").read_text(encoding="utf-8"))
    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    basic_df = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    adv_df = (
        pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
        if (RESULTS_DIR / "advanced_dr_results.csv").exists()
        else pd.DataFrame()
    )
    curves_npz = np.load(RESULTS_DIR / "basic_30_curves.npz") if (RESULTS_DIR / "basic_30_curves.npz").exists() else None
    emb_npz = np.load(RESULTS_DIR / "dr_embeddings_2d.npz") if (RESULTS_DIR / "dr_embeddings_2d.npz").exists() else None
    return bundle, samples, eda, basic_df, adv_df, curves_npz, emb_npz


def risk_tier(prob: float) -> str:
    if prob >= 0.85:
        return "CRITICAL"
    if prob >= 0.50:
        return "HIGH"
    if prob >= 0.15:
        return "MODERATE"
    return "LOW"


def _base_layout(title: str, height: int = 350, **extra):
    layout = dict(
        title=dict(text=title, font=dict(size=12.5, color="#4a4640"), x=0.01),
        height=height,
        margin=dict(t=40, r=18, b=42, l=54),
        font=PLOT_FONT,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
    )
    layout.update(extra)
    return layout


def make_prauc_heatmap(basic_df: pd.DataFrame) -> go.Figure:
    algs = basic_df.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=True).index.tolist()
    regimes = ["Original", "SMOTE", "ADASYN"]
    piv = basic_df.pivot(index="Algorithm", columns="Sampling", values="PR_AUC").loc[algs, regimes]
    fig = go.Figure(
        data=go.Heatmap(
            z=piv.values,
            x=regimes,
            y=algs,
            zmin=0.0,
            zmax=0.90,
            colorscale=[[0.0, "#f7f5f0"], [0.45, "#b7d3c6"], [0.80, "#2e6f5b"], [1.0, "#12352a"]],
            text=[[f"{v:.4f}" for v in row] for row in piv.values],
            texttemplate="%{text}",
            hovertemplate="<b>%{y}</b> (%{x})<br>PR-AUC: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout("PR-AUC Matrix Across 10 Algorithms x 3 Regimes", height=415, margin=dict(t=40, r=16, b=40, l=150)))
    return fig


def make_calibration_dumbbell(basic_df: pd.DataFrame) -> go.Figure:
    algs = basic_df.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=True).index.tolist()
    sm = basic_df[basic_df["Sampling"] == "SMOTE"].set_index("Algorithm").loc[algs]
    shapes = [
        dict(type="line", x0=float(sm.loc[a, "F1"]), x1=float(sm.loc[a, "Best_F1"]), y0=a, y1=a, line=dict(color="#cfc8bc", width=2.5))
        for a in algs
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        y=algs, x=sm["F1"], mode="markers", name="Default F1 (p >= 0.50)",
        marker=dict(color="#9f2b23", size=10, line=dict(color="#ffffff", width=1.5)),
    ))
    fig.add_trace(go.Scatter(
        y=algs, x=sm["Best_F1"], mode="markers", name="Calibrated Optimal F1",
        marker=dict(color="#1b4d3e", size=11, symbol="diamond", line=dict(color="#ffffff", width=1.5)),
    ))
    fig.update_layout(**_base_layout(
        "SMOTE Prior-Shift Calibration Recovery (Default vs. Optimal F1)",
        height=415,
        shapes=shapes,
        margin=dict(t=54, r=18, b=42, l=150),
        xaxis=dict(title="F1-Score", range=[0, 0.96], gridcolor="#efece4"),
        yaxis=dict(gridcolor="#f7f5f0"),
        legend=dict(orientation="h", y=1.10),
    ))
    return fig


def make_curves_fig(basic_df: pd.DataFrame, curves_npz, kind: str = "pr") -> go.Figure:
    fig = go.Figure()
    if curves_npz is None:
        return fig
    seen = set()
    idx = 0
    for _, r in basic_df.iterrows():
        alg = r["Algorithm"]
        if alg in seen:
            continue
        seen.add(alg)
        key = f"{alg}__{r['Sampling']}".replace(" ", "_")
        color = SERIES[idx % len(SERIES)]
        if kind == "pr":
            fig.add_trace(go.Scatter(
                x=curves_npz[f"{key}__pr_recall"],
                y=curves_npz[f"{key}__pr_precision"],
                mode="lines",
                name=f"{r['Variation']} ({r['PR_AUC']:.4f})",
                line=dict(color=color, width=2.2),
            ))
        else:
            fig.add_trace(go.Scatter(
                x=curves_npz[f"{key}__fpr"],
                y=curves_npz[f"{key}__tpr"],
                mode="lines",
                name=f"{r['Variation']} ({r['ROC_AUC']:.4f})",
                line=dict(color=color, width=2.2),
            ))
        idx += 1
        if idx == 6:
            break

    if kind == "pr":
        fig.update_layout(**_base_layout(
            "Precision-Recall Curves (Top 6 Distinct Algorithms)", height=390,
            xaxis=dict(title="Recall", range=[0, 1.02], gridcolor="#efece4"),
            yaxis=dict(title="Precision", range=[0, 1.02], gridcolor="#efece4"),
            legend=dict(x=0.02, y=0.04, bgcolor="rgba(255,255,255,0.92)", bordercolor="#e4dfd5", borderwidth=1),
        ))
    else:
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="No-Skill", line=dict(color="#cfc8bc", dash="dash", width=1.3)))
        fig.update_layout(**_base_layout(
            "ROC Curves (Top 6 Distinct Algorithms)", height=390,
            xaxis=dict(title="False Positive Rate", range=[0, 1.01], gridcolor="#efece4"),
            yaxis=dict(title="True Positive Rate", range=[0, 1.02], gridcolor="#efece4"),
            legend=dict(x=0.40, y=0.04, bgcolor="rgba(255,255,255,0.92)", bordercolor="#e4dfd5", borderwidth=1),
        ))
    return fig


def make_cost_fig(basic_df: pd.DataFrame, eda: dict) -> go.Figure:
    top12 = basic_df.sort_values("Opt_Total_Cost_USD").head(12).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=top12["Variation"], x=top12["Total_Cost_USD"], name="Default 0.50 Cost ($)", orientation="h", marker_color="#d8d2c7"))
    fig.add_trace(go.Bar(y=top12["Variation"], x=top12["Opt_Total_Cost_USD"], name="Calibrated Optimal Cost ($)", orientation="h", marker_color="#1b4d3e"))
    fig.add_vline(x=eda["test_total_fraud_usd"], line_dash="dash", line_color="#9f2b23", annotation_text=f"No-model exposure (${eda['test_total_fraud_usd']:,.0f})", annotation_position="top left")
    fig.update_layout(**_base_layout(
        "Holdout Financial Loss Simulation (Missed Fraud USD + $10 x False Positives)",
        height=430,
        barmode="group",
        margin=dict(t=54, r=24, b=42, l=215),
        xaxis=dict(title="Total Holdout Cost (USD)", gridcolor="#efece4"),
        legend=dict(orientation="h", y=1.10),
    ))
    return fig


def make_manifold_fig(emb_npz, method_key: str) -> go.Figure:
    fig = go.Figure()
    if emb_npz is None:
        return fig
    y = emb_npz["y_vis"]
    coords = emb_npz[method_key]
    legit_m = np.where(y == 0)[0][:1500]
    fraud_m = np.where(y == 1)[0]
    titles = {
        "umap_2d": "UMAP-2D Holdout Manifold (All 95 Frauds vs. 1,500 Legitimate Sample)",
        "tsne_2d": "Parametric t-SNE-2D Holdout Manifold (Out-of-Sample MLP Encoder)",
        "pca_2d": "PCA-2D Linear Projection (Holdout Test Set)",
    }
    fig.add_trace(go.Scattergl(
        x=coords[legit_m, 0], y=coords[legit_m, 1], mode="markers", name="Legitimate",
        marker=dict(color="#b5aea2", size=4.5, opacity=0.45),
    ))
    fig.add_trace(go.Scattergl(
        x=coords[fraud_m, 0], y=coords[fraud_m, 1], mode="markers", name="Fraud (Unseen Holdout)",
        marker=dict(color="#9f2b23", size=8, line=dict(color="#ffffff", width=1)),
    ))
    fig.update_layout(**_base_layout(
        titles.get(method_key, method_key), height=415,
        xaxis=dict(title="Embedding Axis 1", gridcolor="#efece4", zeroline=False),
        yaxis=dict(title="Embedding Axis 2", gridcolor="#efece4", zeroline=False),
        legend=dict(orientation="h", y=1.09),
    ))
    return fig


def make_dr_comparison_fig(adv_df: pd.DataFrame, basic_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if adv_df.empty:
        return fig
    top_algs = adv_df["Algorithm"].unique().tolist()
    dr_order = ["30D Original", "PCA-15D", "PCA-10D", "UMAP-10D", "UMAP-2D", "t-SNE-2D (Parametric)", "PCA-2D"]
    for idx, alg in enumerate(top_algs):
        y_vals = []
        for dr in dr_order:
            if dr == "30D Original":
                m = basic_df[(basic_df["Algorithm"] == alg) & (basic_df["Sampling"] == "Original")]
                y_vals.append(float(m["PR_AUC"].iloc[0]) if len(m) else 0.0)
            else:
                m = adv_df[(adv_df["Algorithm"] == alg) & (adv_df["DR_Method"] == dr)]
                y_vals.append(float(m["PR_AUC"].iloc[0]) if len(m) else 0.0)
        fig.add_trace(go.Bar(name=alg, x=dr_order, y=y_vals, marker_color=SERIES[idx % len(SERIES)]))
    fig.update_layout(**_base_layout(
        "Full 30D Baseline vs. PCA, UMAP & Parametric t-SNE Across Top 4 Models", height=415,
        barmode="group",
        margin=dict(t=54, r=16, b=76, l=54),
        yaxis=dict(title="PR-AUC", range=[0, 0.94], gridcolor="#efece4"),
        xaxis=dict(tickangle=-16),
        legend=dict(orientation="h", y=1.11),
    ))
    return fig


def build_app() -> gr.Blocks:
    bundle, samples, eda, basic_df, adv_df, curves_npz, emb_npz = load_resources()
    model_names = list(bundle["models"].keys())
    best_name = bundle["best_model_name"]
    default_thresh = float(bundle["metadata"][best_name]["optimal_threshold"])
    feature_cols = bundle["feature_cols"]
    scaler = bundle["scaler"]
    sample_by_label = {s["label"]: s for s in samples}
    default_sample = samples[0]

    best_cost_row = basic_df.sort_values("Opt_Total_Cost_USD").iloc[0]
    savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0
    best_dr_lbl = f"{adv_df.iloc[0]['PR_AUC']:.4f}" if not adv_df.empty else "N/A"
    best_dr_sub = f"{adv_df.iloc[0]['Pipeline']} ({int(adv_df.iloc[0]['Dimensions'])}D)" if not adv_df.empty else "Pending"

    masthead_html = f"""
    <div class="ed-masthead">
      <div>
        <div class="ed-eyebrow">G140A004 · Empirical Fraud Research &amp; Risk Desk</div>
        <div class="ed-title">Credit Card Anomaly Detection</div>
      </div>
      <div class="ed-meta">Holdout: {eda['test_rows']:,} txns ({eda['test_fraud']} frauds) · Champion: {best_name}</div>
    </div>
    <div class="ed-ledger">
      <div class="ed-cell">
        <div class="ed-lbl">Champion 30D PR-AUC</div>
        <div class="ed-num pine">{bundle['metadata'][best_name]['pr_auc']:.4f}</div>
        <div class="ed-sub">{best_name} · Opt F1 {bundle['metadata'][best_name]['best_f1']:.4f}</div>
      </div>
      <div class="ed-cell">
        <div class="ed-lbl">Holdout Loss Reduced</div>
        <div class="ed-num">{savings_pct:.1f}%</div>
        <div class="ed-sub">${best_cost_row['Opt_Total_Cost_USD']:,.0f} vs ${eda['test_total_fraud_usd']:,.0f} exposure</div>
      </div>
      <div class="ed-cell">
        <div class="ed-lbl">Deduplicated Corpus</div>
        <div class="ed-num">{eda['dedup_rows']:,}</div>
        <div class="ed-sub">{eda['dedup_fraud']} frauds ({eda['dedup_fraud_pct']}%) · {eda['duplicates_removed']:,} dups removed</div>
      </div>
      <div class="ed-cell">
        <div class="ed-lbl">Top Compressed Pipeline</div>
        <div class="ed-num">{best_dr_lbl}</div>
        <div class="ed-sub">{best_dr_sub}</div>
      </div>
    </div>
    """

    def load_preset(preset_label: str):
        feats = sample_by_label[preset_label]["features"]
        vals = [feats[k] for k in KEY_FEATURES]
        return (*vals, json.dumps(feats, indent=2))

    def score_transaction(model_name: str, threshold: float, full_json: str, *key_vals):
        try:
            feats = json.loads(full_json) if full_json.strip() else {c: 0.0 for c in feature_cols}
        except Exception:
            feats = {c: 0.0 for c in feature_cols}

        for k, v in zip(KEY_FEATURES, key_vals):
            if v is not None:
                feats[k] = float(v)
        for c in feature_cols:
            feats.setdefault(c, 0.0)

        df_one = pd.DataFrame([[feats[c] for c in feature_cols]], columns=feature_cols)
        df_proc = df_one.copy()
        df_proc[["Time", "Amount"]] = scaler.transform(df_proc[["Time", "Amount"]])
        X_arr = df_proc.values.astype(np.float32)

        model = bundle["models"][model_name]
        t0 = time.perf_counter()
        prob = float(model.predict_proba(X_arr)[0, 1])
        lat_ms = (time.perf_counter() - t0) * 1000.0
        is_fraud = prob >= threshold
        tier = risk_tier(prob)
        fill_col = "#9f2b23" if is_fraud else "#1b4d3e"

        verdict_html = f"""
        <div class="ed-verdict {'fraud' if is_fraud else ''}">
          <div>
            <div class="ed-kicker">{'Flagged for Intervention' if is_fraud else 'Authorization Cleared'}</div>
            <div class="ed-vhead">{'Decline or Step-Up Challenge' if is_fraud else 'Approve Transaction'}</div>
            <div style="font-size:12.5px;color:#4a4640;">Scored by <strong>{model_name}</strong> at cutoff <code>{threshold:.3f}</code>.</div>
          </div>
          <div style="text-align:right;">
            <div class="ed-prob">{prob * 100:.2f}%</div>
            <span class="ed-tier tier-{tier}">{tier} RISK</span>
          </div>
          <div class="ed-meter">
            <div class="ed-meter-fill" style="width:{min(100.0, prob * 100.0):.1f}%;background:{fill_col};"></div>
            <div class="ed-meter-mark" style="left:{threshold * 100.0:.1f}%;"></div>
          </div>
          <div class="ed-vfoot">
            <span>Amount: <strong>${feats['Amount']:,.2f}</strong></span>
            <span>Elapsed: <strong>{feats['Time'] / 3600.0:.1f}h</strong></span>
            <span>Inference: <strong>{lat_ms:.2f} ms</strong></span>
          </div>
        </div>
        """

        cmp_rows = []
        for m_name, m_obj in bundle["models"].items():
            p = float(m_obj.predict_proba(X_arr)[0, 1])
            opt_t = float(bundle["metadata"][m_name]["optimal_threshold"])
            cmp_rows.append({
                "Model": m_name,
                "Fraud Prob": round(p, 6),
                "Decision": "Fraud" if p >= opt_t else "Legit",
                "Cutoff": round(opt_t, 4),
                "Risk Tier": risk_tier(p),
                "PR-AUC": round(bundle["metadata"][m_name]["pr_auc"], 4),
            })
        cmp_df = pd.DataFrame(cmp_rows)

        fig_cons = go.Figure()
        bar_cols = ["#9f2b23" if p >= threshold else "#1b4d3e" for p in cmp_df["Fraud Prob"]]
        fig_cons.add_trace(go.Bar(
            y=cmp_df["Model"][::-1],
            x=cmp_df["Fraud Prob"][::-1],
            orientation="h",
            marker_color=bar_cols[::-1],
            text=[f"{p * 100:.1f}%" for p in cmp_df["Fraud Prob"][::-1]],
            textposition="outside",
        ))
        fig_cons.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#161513",
            annotation_text=f"Cutoff {threshold:.2f}",
            annotation_position="top",
            annotation_font=dict(size=11, color="#111110"),
            annotation_bgcolor="rgba(255,255,255,0.92)",
        )
        fig_cons.update_layout(**_base_layout(
            "Cross-Model Ensemble Consensus",
            height=275,
            margin=dict(t=48, r=48, b=36, l=185),
            xaxis=dict(title="Fraud Probability", range=[0, 1.15], gridcolor="#efece4"),
        ))

        v_keys = ["V17", "V14", "V12", "V10", "V11", "V4", "V16", "V7"]
        v_vals = [float(feats[k]) for k in v_keys]
        v_cols = ["#9f2b23" if abs(v) >= 2.5 else "#1b4d3e" for v in v_vals]
        fig_prof = go.Figure(go.Bar(
            x=v_keys, y=v_vals, marker_color=v_cols,
            hovertemplate="<b>%{x}</b>: %{y:+.3f}<extra></extra>",
        ))
        fig_prof.add_hline(y=0, line_color="#161513", line_width=1)
        fig_prof.update_layout(**_base_layout(
            "Principal-Component Signal Profile (Oxblood = |z| >= 2.5 Anomaly Tail)",
            height=260,
            margin=dict(t=36, r=16, b=36, l=48),
            yaxis=dict(title="Component Value", gridcolor="#efece4"),
        ))

        return verdict_html, fig_cons, fig_prof, cmp_df, json.dumps(feats, indent=2)

    def score_batch_csv(csv_file, model_name: str, threshold: float):
        if csv_file is None:
            return "<div class='ed-verdict'><div><div class='ed-kicker'>Awaiting Input</div><div class='ed-vhead'>Upload a transaction CSV to screen</div></div></div>", go.Figure(), pd.DataFrame()
        df_in = pd.read_csv(csv_file.name)
        missing = [c for c in feature_cols if c not in df_in.columns]
        if missing:
            return f"<div class='ed-verdict fraud'><div><div class='ed-kicker'>Schema Error</div><div>Missing required columns: {missing}</div></div></div>", go.Figure(), pd.DataFrame()

        df_proc = df_in[feature_cols].copy()
        df_proc[["Time", "Amount"]] = scaler.transform(df_proc[["Time", "Amount"]])
        t0 = time.perf_counter()
        probs = bundle["models"][model_name].predict_proba(df_proc.values.astype(np.float32))[:, 1]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        preds = (probs >= threshold).astype(int)

        out = df_in[["Time", "Amount", "V17", "V14", "V12", "V10"]].copy()
        out.insert(0, "Row", np.arange(len(df_in)))
        out["Fraud_Prob"] = np.round(probs, 6)
        out["Decision"] = np.where(preds == 1, "Fraud", "Legit")
        out["Risk_Tier"] = [risk_tier(float(p)) for p in probs]
        out = out.sort_values("Fraud_Prob", ascending=False).head(100)

        fig_hist = go.Figure(go.Histogram(x=probs, nbinsx=40, marker_color="#1b4d3e"))
        fig_hist.add_vline(x=threshold, line_dash="dash", line_color="#9f2b23", annotation_text=f"Cutoff {threshold:.2f}")
        fig_hist.update_layout(**_base_layout(
            "Batch Score Distribution (Log Frequency)", height=280,
            xaxis=dict(title="Predicted Fraud Probability", range=[0, 1]),
            yaxis=dict(title="Transactions", type="log", gridcolor="#efece4"),
        ))

        summary_html = f"""
        <div class="ed-verdict">
          <div>
            <div class="ed-kicker">Batch Screening Complete · {Path(csv_file.name).name}</div>
            <div class="ed-vhead">{int(preds.sum()):,} Flagged out of {len(df_in):,} Transactions</div>
          </div>
          <div class="ed-vfoot">
            <span>Flag Rate: <strong>{preds.mean()*100:.3f}%</strong></span>
            <span>Model: <strong>{model_name}</strong></span>
            <span>Latency: <strong>{lat_ms:.1f} ms</strong></span>
          </div>
        </div>
        """
        return summary_html, fig_hist, out

    def filter_basic_table(sampling_filter: str, sort_col: str):
        df = basic_df.copy()
        if sampling_filter != "All":
            df = df[df["Sampling"] == sampling_filter]
        ascending = sort_col in ("Total_Cost_USD", "Opt_Total_Cost_USD", "Train_Time_Sec", "Brier_Score")
        df = df.sort_values(sort_col, ascending=ascending)
        cols = [
            "Variation", "Sampling", "PR_AUC", "ROC_AUC", "F1", "Best_F1",
            "Precision", "Recall", "MCC", "Opt_Total_Cost_USD", "Train_Time_Sec",
        ]
        return df[cols]

    def read_algorithm_doc(doc_name: str):
        p = ALGORITHMS_DIR / doc_name
        return p.read_text(encoding="utf-8") if p.exists() else "Document not found."

    doc_files = sorted([p.name for p in ALGORITHMS_DIR.glob("*.md")])

    init_vals = [default_sample["features"][k] for k in KEY_FEATURES]
    init_json = json.dumps(default_sample["features"], indent=2)
    init_verdict, init_cons_fig, init_prof_fig, init_cmp_df, _ = score_transaction(
        best_name, round(default_thresh, 3), init_json, *init_vals
    )

    with gr.Blocks(title="Credit Card Anomaly Detection — Risk Desk") as demo:
        gr.HTML(masthead_html)

        with gr.Tabs():
            with gr.Tab("Risk Workbench"):
                with gr.Row():
                    with gr.Column(scale=5):
                        model_dd = gr.Dropdown(choices=model_names, value=best_name, label="Scoring Model")
                        thresh_sl = gr.Slider(0.01, 0.99, value=round(default_thresh, 3), step=0.01, label="Operating Decision Threshold")
                        preset_dd = gr.Dropdown(
                            choices=[s["label"] for s in samples],
                            value=default_sample["label"],
                            label="Holdout Case Preset",
                        )
                        with gr.Row():
                            load_btn = gr.Button("Load Preset", variant="secondary")
                            score_btn = gr.Button("Score Transaction", variant="primary")

                        gr.Markdown("**Key Signal Overrides**")
                        key_inputs = []
                        for row_start in range(0, len(KEY_FEATURES), 2):
                            with gr.Row():
                                for feat in KEY_FEATURES[row_start:row_start + 2]:
                                    key_inputs.append(gr.Number(value=default_sample["features"][feat], label=feat))

                        with gr.Accordion("Complete 30-Feature JSON Vector", open=False):
                            full_json_box = gr.Code(value=init_json, language="json", label="Feature Payload")

                    with gr.Column(scale=7):
                        verdict_out = gr.HTML(value=init_verdict)
                        cons_plot = gr.Plot(value=init_cons_fig)
                        prof_plot = gr.Plot(value=init_prof_fig)
                        consensus_df = gr.Dataframe(value=init_cmp_df, label="Cross-Model Consensus Ledger", interactive=False)

                load_btn.click(load_preset, inputs=[preset_dd], outputs=[*key_inputs, full_json_box])
                score_btn.click(
                    score_transaction,
                    inputs=[model_dd, thresh_sl, full_json_box, *key_inputs],
                    outputs=[verdict_out, cons_plot, prof_plot, consensus_df, full_json_box],
                )

            with gr.Tab("Batch CSV Scanner"):
                with gr.Row():
                    csv_in = gr.File(label="Transaction CSV (Time, V1-V28, Amount)", file_types=[".csv"])
                    batch_model = gr.Dropdown(choices=model_names, value=best_name, label="Model")
                    batch_thresh = gr.Slider(0.01, 0.99, value=round(default_thresh, 3), step=0.01, label="Threshold")
                batch_btn = gr.Button("Run Batch Screening", variant="primary")
                batch_summary = gr.HTML("<div class='ed-verdict'><div><div class='ed-kicker'>Ready</div><div class='ed-vhead'>Upload a CSV to screen transactions</div></div></div>")
                batch_plot = gr.Plot()
                batch_table = gr.Dataframe(label="Top 100 Highest-Risk Transactions", interactive=False)
                batch_btn.click(score_batch_csv, inputs=[csv_in, batch_model, batch_thresh], outputs=[batch_summary, batch_plot, batch_table])

            with gr.Tab("30-Model Study"):
                with gr.Row():
                    gr.Plot(value=make_prauc_heatmap(basic_df))
                    gr.Plot(value=make_calibration_dumbbell(basic_df))
                with gr.Row():
                    gr.Plot(value=make_curves_fig(basic_df, curves_npz, "pr"))
                    gr.Plot(value=make_curves_fig(basic_df, curves_npz, "roc"))
                gr.Plot(value=make_cost_fig(basic_df, eda))

                with gr.Row():
                    samp_filter = gr.Radio(["All", "Original", "SMOTE", "ADASYN"], value="All", label="Sampling Regime")
                    sort_dd = gr.Dropdown(
                        ["PR_AUC", "Best_F1", "F1", "ROC_AUC", "Precision", "Recall", "MCC", "Opt_Total_Cost_USD", "Train_Time_Sec"],
                        value="PR_AUC",
                        label="Sort Metric",
                    )
                basic_tbl = gr.Dataframe(value=filter_basic_table("All", "PR_AUC"), interactive=False, label="30 Basic Algorithm Variations")
                samp_filter.change(filter_basic_table, inputs=[samp_filter, sort_dd], outputs=[basic_tbl])
                sort_dd.change(filter_basic_table, inputs=[samp_filter, sort_dd], outputs=[basic_tbl])

            with gr.Tab("PCA · t-SNE · UMAP"):
                with gr.Row():
                    with gr.Column(scale=1):
                        manifold_dd = gr.Dropdown(
                            choices=[
                                ("UMAP 2D (Non-Linear Manifold)", "umap_2d"),
                                ("Parametric t-SNE 2D (MLP Encoder)", "tsne_2d"),
                                ("PCA 2D (Linear Projection)", "pca_2d"),
                            ],
                            value="umap_2d",
                            label="2D Projection Engine",
                        )
                        manifold_plot = gr.Plot(value=make_manifold_fig(emb_npz, "umap_2d"))
                    with gr.Column(scale=1):
                        gr.Plot(value=make_dr_comparison_fig(adv_df, basic_df))
                manifold_dd.change(lambda k: make_manifold_fig(emb_npz, k), inputs=[manifold_dd], outputs=[manifold_plot])

                if not adv_df.empty:
                    adv_cols = ["Pipeline", "DR_Method", "Dimensions", "Algorithm", "PR_AUC", "Delta_PR_AUC", "ROC_AUC", "F1", "Best_F1", "Opt_Total_Cost_USD", "Train_Time_Sec"]
                    gr.Dataframe(value=adv_df[adv_cols], interactive=False, label="24 Dimensionality Reduction Pipelines")

            with gr.Tab("Specs & FastAPI"):
                doc_dd = gr.Dropdown(choices=doc_files, value=doc_files[0] if doc_files else None, label="Algorithm Specification (algorithms/)")
                doc_viewer = gr.Markdown(value=read_algorithm_doc(doc_files[0]) if doc_files else "")
                doc_dd.change(read_algorithm_doc, inputs=[doc_dd], outputs=[doc_viewer])

                gr.Markdown(
                    "---\n### FastAPI REST Microservice (`api.py`)\n"
                    "```bash\n"
                    "uvicorn api:app --host 127.0.0.1 --port 8000\n"
                    "# OpenAPI / Swagger UI: http://127.0.0.1:8000/docs\n"
                    "curl http://127.0.0.1:8000/health\n"
                    "```"
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        css=EDITORIAL_CSS,
        head=EDITORIAL_HEAD,
        js="() => { document.body.classList.remove('dark'); document.documentElement.classList.remove('dark'); }",
    )
