"""Handcrafted Fintech Risk-Desk Gradio Application (G140A004_CreditCardAnomalyDetection_122926_AGY)."""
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

KEY_FEATURES = ["Time", "Amount", "V17", "V14", "V12", "V10", "V16", "V11", "V4", "V7", "V3", "V2"]
PALETTE = ["#0f766e", "#1d4ed8", "#b91c1c", "#b45309", "#6d28d9", "#0f172a"]
PLOT_FONT = dict(family="IBM Plex Sans, Inter, -apple-system, sans-serif", size=11.5, color="#0f172a")

RISK_DESK_CSS = """
:root {
  --obsidian: #0b1220;
  --canvas: #f4f6f9;
  --surface: #ffffff;
  --rule: #dde3ec;
  --ink: #0f172a;
  --muted: #475569;
  --teal: #0f766e;
  --crimson: #b91c1c;
  --amber: #b45309;
  --mono: "IBM Plex Mono", "SFMono-Regular", Consolas, monospace;
}
body, .gradio-container {
  background: var(--canvas) !important;
  color: var(--ink) !important;
  font-family: "Inter", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  max-width: 1380px !important;
  margin: 0 auto !important;
}
.desk-topbar {
  background: #0b1220;
  color: #f8fafc;
  padding: 16px 22px;
  border-radius: 6px;
  border-left: 4px solid #0f766e;
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 12px;
}
.desk-title { font-size: 1.08rem; font-weight: 700; letter-spacing: 0.02em; color: #ffffff; }
.desk-sub { font-family: var(--mono); font-size: 0.74rem; color: #94a3b8; margin-top: 3px; }
.desk-chips { display: flex; gap: 8px; flex-wrap: wrap; }
.desk-chip {
  background: #111b2e;
  border: 1px solid #263449;
  color: #cbd5e1;
  font-family: var(--mono);
  font-size: 0.72rem;
  padding: 5px 10px;
  border-radius: 4px;
}
.desk-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 10px;
  margin-bottom: 14px;
}
.desk-kpi {
  background: #ffffff;
  border: 1px solid #dde3ec;
  border-left: 3px solid #0f766e;
  border-radius: 5px;
  padding: 10px 14px;
}
.desk-kpi.info { border-left-color: #1d4ed8; }
.desk-kpi.warn { border-left-color: #b45309; }
.desk-kpi.dark { border-left-color: #0b1220; }
.desk-kpi-lbl { font-size: 0.68rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #64748b; }
.desk-kpi-val { font-family: var(--mono); font-size: 1.32rem; font-weight: 700; color: #0f172a; margin: 2px 0; }
.desk-kpi-sub { font-size: 0.74rem; color: #475569; }
.verdict-box {
  background: #f0fdfa;
  border: 1px solid #99f6e4;
  border-left: 4px solid #0f766e;
  border-radius: 6px;
  padding: 14px 16px;
}
.verdict-box.fraud {
  background: #fef2f2;
  border-color: #fecaca;
  border-left-color: #b91c1c;
}
.verdict-hdr { display: flex; justify-content: space-between; align-items: center; gap: 8px; }
.verdict-tag { font-size: 0.76rem; font-weight: 700; letter-spacing: 0.06em; color: #0f766e; }
.verdict-box.fraud .verdict-tag { color: #b91c1c; }
.tier-pill { font-family: var(--mono); font-size: 0.70rem; font-weight: 700; padding: 3px 8px; border-radius: 3px; }
.tier-LOW { background: #dcfce7; color: #166534; }
.tier-MODERATE { background: #fef3c7; color: #92400e; }
.tier-HIGH { background: #fee2e2; color: #991b1b; }
.tier-CRITICAL { background: #991b1b; color: #ffffff; }
.verdict-num { font-family: var(--mono); font-size: 1.95rem; font-weight: 700; color: #0f172a; margin: 6px 0; }
.gauge-bar { width: 100%; height: 8px; background: #e2e8f0; border-radius: 4px; position: relative; margin: 8px 0; }
.gauge-fill { height: 100%; border-radius: 4px; }
.gauge-mark { position: absolute; top: -4px; width: 2px; height: 16px; background: #0b1220; }
.verdict-meta { display: flex; gap: 16px; flex-wrap: wrap; font-family: var(--mono); font-size: 0.76rem; color: #475569; }
button.primary {
  background: #0b1220 !important;
  color: #ffffff !important;
  border: 1px solid #0b1220 !important;
  border-radius: 4px !important;
  font-weight: 600 !important;
  letter-spacing: 0.02em !important;
}
button.primary:hover { background: #1e293b !important; }
button.secondary {
  background: #ffffff !important;
  color: #0f172a !important;
  border: 1px solid #cbd5e1 !important;
  border-radius: 4px !important;
}
.tabs > .tab-nav { border-bottom: 1px solid #cbd5e1 !important; }
.tabs > .tab-nav > button { font-weight: 600 !important; font-size: 0.84rem !important; color: #475569 !important; }
.tabs > .tab-nav > button.selected { color: #0f766e !important; border-bottom: 2px solid #0f766e !important; }
.gr-panel, .gr-box, .block { border-color: #dde3ec !important; border-radius: 5px !important; }
table { font-variant-numeric: tabular-nums !important; }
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


def _base_layout(title: str, height: int = 340, **extra):
    layout = dict(
        title=dict(text=title, font=dict(size=12.5, color="#0f172a"), x=0.01),
        height=height,
        margin=dict(t=40, r=18, b=42, l=56),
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
            colorscale=[[0.0, "#f8fafc"], [0.45, "#99f6e4"], [0.80, "#0f766e"], [1.0, "#0b1220"]],
            text=[[f"{v:.4f}" for v in row] for row in piv.values],
            texttemplate="%{text}",
            hovertemplate="<b>%{y}</b> (%{x})<br>PR-AUC: %{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(**_base_layout("PR-AUC Matrix Across 10 Algorithms x 3 Sampling Regimes", height=410, margin=dict(t=42, r=16, b=40, l=150)))
    return fig


def make_f1_calibration_fig(basic_df: pd.DataFrame) -> go.Figure:
    algs = basic_df.groupby("Algorithm")["PR_AUC"].max().sort_values(ascending=True).index.tolist()
    sm = basic_df[basic_df["Sampling"] == "SMOTE"].set_index("Algorithm").loc[algs]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=algs, x=sm["F1"], name="Default F1 (p >= 0.50)", orientation="h", marker_color="#94a3b8"))
    fig.add_trace(go.Bar(y=algs, x=sm["Best_F1"], name="Calibrated Optimal F1", orientation="h", marker_color="#0f766e"))
    fig.update_layout(
        **_base_layout(
            "SMOTE Prior-Shift Diagnostic: Default 0.50 F1 vs. Calibrated Optimal F1",
            height=410,
            barmode="group",
            margin=dict(t=56, r=16, b=40, l=150),
            xaxis=dict(title="F1-Score", range=[0, 0.96], gridcolor="#e2e8f0"),
            legend=dict(orientation="h", y=1.10),
        )
    )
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
        color = PALETTE[idx % len(PALETTE)]
        if kind == "pr":
            fig.add_trace(go.Scatter(
                x=curves_npz[f"{key}__pr_recall"],
                y=curves_npz[f"{key}__pr_precision"],
                mode="lines",
                name=f"{r['Variation']} (AP={r['PR_AUC']:.4f})",
                line=dict(color=color, width=2.2),
            ))
        else:
            fig.add_trace(go.Scatter(
                x=curves_npz[f"{key}__fpr"],
                y=curves_npz[f"{key}__tpr"],
                mode="lines",
                name=f"{r['Variation']} (AUC={r['ROC_AUC']:.4f})",
                line=dict(color=color, width=2.2),
            ))
        idx += 1
        if idx == 6:
            break

    if kind == "pr":
        fig.update_layout(**_base_layout(
            "Precision-Recall Curves (Top 6 Distinct Algorithms)", height=390,
            xaxis=dict(title="Recall", range=[0, 1.02], gridcolor="#e2e8f0"),
            yaxis=dict(title="Precision", range=[0, 1.02], gridcolor="#e2e8f0"),
            legend=dict(x=0.02, y=0.04, bgcolor="rgba(255,255,255,0.88)", bordercolor="#dde3ec", borderwidth=1),
        ))
    else:
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(color="#94a3b8", dash="dash", width=1.2)))
        fig.update_layout(**_base_layout(
            "ROC Curves (Top 6 Distinct Algorithms)", height=390,
            xaxis=dict(title="False Positive Rate", range=[0, 1.01], gridcolor="#e2e8f0"),
            yaxis=dict(title="True Positive Rate", range=[0, 1.02], gridcolor="#e2e8f0"),
            legend=dict(x=0.40, y=0.04, bgcolor="rgba(255,255,255,0.88)", bordercolor="#dde3ec", borderwidth=1),
        ))
    return fig


def make_cost_fig(basic_df: pd.DataFrame, eda: dict) -> go.Figure:
    top12 = basic_df.sort_values("Opt_Total_Cost_USD").head(12).iloc[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=top12["Variation"], x=top12["Total_Cost_USD"], name="Default 0.50 Cost ($)", orientation="h", marker_color="#cbd5e1"))
    fig.add_trace(go.Bar(y=top12["Variation"], x=top12["Opt_Total_Cost_USD"], name="Calibrated Optimal Cost ($)", orientation="h", marker_color="#0f766e"))
    fig.add_vline(x=eda["test_total_fraud_usd"], line_dash="dash", line_color="#b91c1c", annotation_text=f"No-Model Loss (${eda['test_total_fraud_usd']:,.0f})", annotation_position="top left")
    fig.update_layout(**_base_layout(
        "Banking Financial Cost Simulation (Missed Fraud USD + $10 x False Positives)",
        height=430,
        barmode="group",
        margin=dict(t=54, r=24, b=42, l=215),
        xaxis=dict(title="Total Holdout Cost (USD)", gridcolor="#e2e8f0"),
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
        marker=dict(color="#94a3b8", size=4.5, opacity=0.40),
    ))
    fig.add_trace(go.Scattergl(
        x=coords[fraud_m, 0], y=coords[fraud_m, 1], mode="markers", name="Fraud (Unseen Holdout)",
        marker=dict(color="#b91c1c", size=7.5, line=dict(color="#ffffff", width=0.8)),
    ))
    fig.update_layout(**_base_layout(
        titles.get(method_key, method_key), height=410,
        xaxis=dict(title="Component 1", gridcolor="#e2e8f0", zeroline=False),
        yaxis=dict(title="Component 2", gridcolor="#e2e8f0", zeroline=False),
        legend=dict(orientation="h", y=1.10),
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
        fig.add_trace(go.Bar(name=alg, x=dr_order, y=y_vals, marker_color=PALETTE[idx % len(PALETTE)]))
    fig.update_layout(**_base_layout(
        "Full 30D Baseline vs. PCA, UMAP & Parametric t-SNE Across Top 4 Ensembles", height=410,
        barmode="group",
        margin=dict(t=54, r=16, b=76, l=54),
        yaxis=dict(title="PR-AUC", range=[0, 0.96], gridcolor="#e2e8f0"),
        xaxis=dict(tickangle=-18),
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

    topbar_html = f"""
    <div class="desk-topbar">
      <div>
        <div class="desk-title">CARD ANOMALY RISK DESK</div>
        <div class="desk-sub">G140A004_CreditCardAnomalyDetection_122926_AGY &nbsp;/&nbsp; 30 BASIC + 24 DR BENCHMARK ENGINE</div>
      </div>
      <div class="desk-chips">
        <span class="desk-chip">CHAMPION: {best_name.upper()}</span>
        <span class="desk-chip">HOLDOUT: {eda['test_rows']:,} TXNS ({eda['test_fraud']} FRAUDS)</span>
        <span class="desk-chip">API: FASTAPI /DOCS</span>
      </div>
    </div>
    <div class="desk-kpi-grid">
      <div class="desk-kpi">
        <div class="desk-kpi-lbl">Champion 30D PR-AUC</div>
        <div class="desk-kpi-val">{bundle['metadata'][best_name]['pr_auc']:.4f}</div>
        <div class="desk-kpi-sub">{best_name} | Opt-F1 {bundle['metadata'][best_name]['best_f1']:.4f}</div>
      </div>
      <div class="desk-kpi info">
        <div class="desk-kpi-lbl">Holdout Loss Saved</div>
        <div class="desk-kpi-val">{savings_pct:.1f}%</div>
        <div class="desk-kpi-sub">${best_cost_row['Opt_Total_Cost_USD']:,.0f} vs ${eda['test_total_fraud_usd']:,.0f} exposure</div>
      </div>
      <div class="desk-kpi warn">
        <div class="desk-kpi-lbl">Deduplicated Corpus</div>
        <div class="desk-kpi-val">{eda['dedup_rows']:,}</div>
        <div class="desk-kpi-sub">{eda['dedup_fraud']} frauds ({eda['dedup_fraud_pct']}%) | {eda['duplicates_removed']:,} dups purged</div>
      </div>
      <div class="desk-kpi dark">
        <div class="desk-kpi-lbl">Best DR Pipeline PR-AUC</div>
        <div class="desk-kpi-val">{best_dr_lbl}</div>
        <div class="desk-kpi-sub">{best_dr_sub}</div>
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
        pred = 1 if prob >= threshold else 0
        tier = risk_tier(prob)
        fill_col = "#b91c1c" if pred == 1 else "#0f766e"
        verdict_txt = "ALERT // FLAG FOR BLOCK OR STEP-UP" if pred == 1 else "CLEARED // APPROVE AUTHORIZATION"
        box_cls = "verdict-box fraud" if pred == 1 else "verdict-box"

        verdict_html = f"""
        <div class="{box_cls}">
          <div class="verdict-hdr">
            <span class="verdict-tag">{verdict_txt}</span>
            <span class="tier-pill tier-{tier}">TIER: {tier}</span>
          </div>
          <div class="verdict-num">{prob * 100:.2f}% <span style="font-size:0.86rem;font-weight:500;color:#475569;">fraud probability ({model_name})</span></div>
          <div class="gauge-bar">
            <div class="gauge-fill" style="width:{min(100.0, prob * 100.0):.1f}%;background:{fill_col};"></div>
            <div class="gauge-mark" style="left:{threshold * 100.0:.1f}%;"></div>
          </div>
          <div class="verdict-meta">
            <span>THRESHOLD: <strong>{threshold:.3f}</strong></span>
            <span>AMOUNT: <strong>${feats['Amount']:,.2f}</strong></span>
            <span>LATENCY: <strong>{lat_ms:.2f} ms</strong></span>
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
                "Decision (@ Opt)": "FRAUD" if p >= opt_t else "LEGIT",
                "Opt Threshold": round(opt_t, 4),
                "Risk Tier": risk_tier(p),
                "Holdout PR-AUC": round(bundle["metadata"][m_name]["pr_auc"], 4),
            })
        cmp_df = pd.DataFrame(cmp_rows)

        # Interactive Plotly consensus bar chart
        fig_cons = go.Figure()
        bar_cols = ["#b91c1c" if p >= threshold else "#0f766e" for p in cmp_df["Fraud Prob"]]
        fig_cons.add_trace(go.Bar(
            y=cmp_df["Model"][::-1],
            x=cmp_df["Fraud Prob"][::-1],
            orientation="h",
            marker_color=bar_cols[::-1],
            text=[f"{p*100:.1f}%" for p in cmp_df["Fraud Prob"][::-1]],
            textposition="outside",
        ))
        fig_cons.add_vline(x=threshold, line_dash="dash", line_color="#0b1220", annotation_text=f"Cutoff {threshold:.2f}")
        fig_cons.update_layout(**_base_layout(
            "Cross-Model Ensemble Consensus (Live Probability vs. Operating Cutoff)",
            height=265,
            margin=dict(t=36, r=42, b=36, l=185),
            xaxis=dict(title="Fraud Probability", range=[0, 1.12], gridcolor="#e2e8f0"),
        ))

        # Interactive Plotly feature anomaly profile (key V-components)
        v_keys = ["V17", "V14", "V12", "V10", "V16", "V11", "V4", "V7", "V3", "V2"]
        v_vals = [float(feats[k]) for k in v_keys]
        v_cols = ["#b91c1c" if abs(v) >= 2.5 else "#0f766e" for v in v_vals]
        fig_prof = go.Figure(go.Bar(
            x=v_keys, y=v_vals, marker_color=v_cols,
            hovertemplate="<b>%{x}</b>: %{y:+.3f}<extra></extra>",
        ))
        fig_prof.add_hline(y=0, line_color="#0f172a", line_width=1)
        fig_prof.update_layout(**_base_layout(
            "Transaction Principal-Component Signal Profile (Red = |z| >= 2.5 Anomaly Tail)",
            height=265,
            margin=dict(t=36, r=16, b=36, l=48),
            yaxis=dict(title="Component Value", gridcolor="#e2e8f0"),
        ))

        return verdict_html, fig_cons, fig_prof, cmp_df, json.dumps(feats, indent=2)

    def score_batch_csv(csv_file, model_name: str, threshold: float):
        if csv_file is None:
            return "<div class='verdict-box'>Upload a CSV containing Time, V1-V28, and Amount to run batch screening.</div>", go.Figure(), pd.DataFrame()
        df_in = pd.read_csv(csv_file.name)
        missing = [c for c in feature_cols if c not in df_in.columns]
        if missing:
            return f"<div class='verdict-box fraud'>Missing required columns: {missing}</div>", go.Figure(), pd.DataFrame()

        df_proc = df_in[feature_cols].copy()
        df_proc[["Time", "Amount"]] = scaler.transform(df_proc[["Time", "Amount"]])
        t0 = time.perf_counter()
        probs = bundle["models"][model_name].predict_proba(df_proc.values.astype(np.float32))[:, 1]
        lat_ms = (time.perf_counter() - t0) * 1000.0
        preds = (probs >= threshold).astype(int)

        out = df_in[["Time", "Amount", "V17", "V14", "V12", "V10"]].copy()
        out.insert(0, "Row", np.arange(len(df_in)))
        out["Fraud_Prob"] = np.round(probs, 6)
        out["Decision"] = np.where(preds == 1, "FRAUD", "LEGIT")
        out["Risk_Tier"] = [risk_tier(float(p)) for p in probs]
        out = out.sort_values("Fraud_Prob", ascending=False).head(100)

        fig_hist = go.Figure(go.Histogram(x=probs, nbinsx=40, marker_color="#0f766e"))
        fig_hist.add_vline(x=threshold, line_dash="dash", line_color="#b91c1c", annotation_text=f"Cutoff {threshold:.2f}")
        fig_hist.update_layout(**_base_layout(
            "Batch Fraud Probability Distribution (Log Y-Axis)", height=280,
            xaxis=dict(title="Predicted Fraud Probability", range=[0, 1]),
            yaxis=dict(title="Transaction Count", type="log", gridcolor="#e2e8f0"),
        ))

        summary_html = f"""
        <div class="verdict-box">
          <div class="verdict-hdr">
            <span class="verdict-tag">BATCH SCREENING COMPLETE // {Path(csv_file.name).name}</span>
            <span class="tier-pill tier-MODERATE">MODEL: {model_name}</span>
          </div>
          <div class="verdict-meta" style="margin-top:8px;">
            <span>ROWS SCORED: <strong>{len(df_in):,}</strong></span>
            <span>FLAGGED FRAUD: <strong>{int(preds.sum()):,} ({preds.mean()*100:.3f}%)</strong></span>
            <span>LATENCY: <strong>{lat_ms:.1f} ms</strong></span>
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

    # Compute initial live state so the desk loads pre-populated with real data
    init_vals = [default_sample["features"][k] for k in KEY_FEATURES]
    init_json = json.dumps(default_sample["features"], indent=2)
    init_verdict, init_cons_fig, init_prof_fig, init_cmp_df, _ = score_transaction(
        best_name, round(default_thresh, 3), init_json, *init_vals
    )

    with gr.Blocks(title="Risk Desk | G140A004 Credit Card Anomaly Detection") as demo:
        gr.HTML(topbar_html)

        with gr.Tabs():
            # TAB 1: TRANSACTION RISK DESK
            with gr.Tab("Transaction Risk Desk"):
                with gr.Row():
                    with gr.Column(scale=5):
                        model_dd = gr.Dropdown(choices=model_names, value=best_name, label="Primary Scoring Engine")
                        thresh_sl = gr.Slider(0.01, 0.99, value=round(default_thresh, 3), step=0.01, label="Operating Decision Threshold")
                        preset_dd = gr.Dropdown(
                            choices=[s["label"] for s in samples],
                            value=default_sample["label"],
                            label="Real Unseen Holdout Preset",
                        )
                        with gr.Row():
                            load_btn = gr.Button("Load Preset", variant="secondary")
                            score_btn = gr.Button("Score Transaction", variant="primary")

                        gr.Markdown("**Primary Risk Drivers (Editable What-If Feature Overrides)**")
                        key_inputs = []
                        for row_start in range(0, len(KEY_FEATURES), 3):
                            with gr.Row():
                                for feat in KEY_FEATURES[row_start:row_start + 3]:
                                    key_inputs.append(gr.Number(value=default_sample["features"][feat], label=feat))

                        with gr.Accordion("Complete 30-Feature JSON Vector", open=False):
                            full_json_box = gr.Code(value=init_json, language="json", label="Transaction Feature Payload")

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

            # TAB 2: BATCH CSV SCANNER
            with gr.Tab("Batch CSV Scanner"):
                with gr.Row():
                    csv_in = gr.File(label="Upload Transaction CSV (Time, V1-V28, Amount)", file_types=[".csv"])
                    batch_model = gr.Dropdown(choices=model_names, value=best_name, label="Scoring Model")
                    batch_thresh = gr.Slider(0.01, 0.99, value=round(default_thresh, 3), step=0.01, label="Decision Threshold")
                batch_btn = gr.Button("Execute Batch Screening", variant="primary")
                batch_summary = gr.HTML("<div class='verdict-box'>Ready for CSV batch screening.</div>")
                batch_plot = gr.Plot()
                batch_table = gr.Dataframe(label="Top 100 Highest-Risk Transactions", interactive=False)
                batch_btn.click(score_batch_csv, inputs=[csv_in, batch_model, batch_thresh], outputs=[batch_summary, batch_plot, batch_table])

            # TAB 3: 30-MODEL BENCHMARK LEDGER
            with gr.Tab("30-Model Benchmark"):
                with gr.Row():
                    gr.Plot(value=make_prauc_heatmap(basic_df))
                    gr.Plot(value=make_f1_calibration_fig(basic_df))
                with gr.Row():
                    gr.Plot(value=make_curves_fig(basic_df, curves_npz, "pr"))
                    gr.Plot(value=make_curves_fig(basic_df, curves_npz, "roc"))
                gr.Plot(value=make_cost_fig(basic_df, eda))

                with gr.Row():
                    samp_filter = gr.Radio(["All", "Original", "SMOTE", "ADASYN"], value="All", label="Sampling Regime Filter")
                    sort_dd = gr.Dropdown(
                        ["PR_AUC", "Best_F1", "F1", "ROC_AUC", "Precision", "Recall", "MCC", "Opt_Total_Cost_USD", "Train_Time_Sec"],
                        value="PR_AUC",
                        label="Sort Metric",
                    )
                basic_tbl = gr.Dataframe(value=filter_basic_table("All", "PR_AUC"), interactive=False, label="30 Basic Algorithm Variations")
                samp_filter.change(filter_basic_table, inputs=[samp_filter, sort_dd], outputs=[basic_tbl])
                sort_dd.change(filter_basic_table, inputs=[samp_filter, sort_dd], outputs=[basic_tbl])

            # TAB 4: ADVANCED DIMENSIONALITY REDUCTION
            with gr.Tab("PCA / t-SNE / UMAP Manifolds"):
                with gr.Row():
                    with gr.Column(scale=1):
                        manifold_dd = gr.Dropdown(
                            choices=[
                                ("UMAP-2D (Non-Linear Manifold)", "umap_2d"),
                                ("Parametric t-SNE-2D (Out-of-Sample MLP Encoder)", "tsne_2d"),
                                ("PCA-2D (Linear Projection)", "pca_2d"),
                            ],
                            value="umap_2d",
                            label="2D Manifold Projection Engine",
                        )
                        manifold_plot = gr.Plot(value=make_manifold_fig(emb_npz, "umap_2d"))
                    with gr.Column(scale=1):
                        gr.Plot(value=make_dr_comparison_fig(adv_df, basic_df))
                manifold_dd.change(lambda k: make_manifold_fig(emb_npz, k), inputs=[manifold_dd], outputs=[manifold_plot])

                if not adv_df.empty:
                    adv_cols = ["Pipeline", "DR_Method", "Dimensions", "Algorithm", "PR_AUC", "Delta_PR_AUC", "ROC_AUC", "F1", "Best_F1", "Opt_Total_Cost_USD", "Train_Time_Sec"]
                    gr.Dataframe(value=adv_df[adv_cols], interactive=False, label="Advanced Dimensionality Reduction Ledger (24 Pipelines)")

            # TAB 5: ALGORITHM DOCS & FASTAPI
            with gr.Tab("Algorithm Specs & FastAPI"):
                doc_dd = gr.Dropdown(choices=doc_files, value=doc_files[0] if doc_files else None, label="Algorithm Specification File (algorithms/)")
                doc_viewer = gr.Markdown(value=read_algorithm_doc(doc_files[0]) if doc_files else "")
                doc_dd.change(read_algorithm_doc, inputs=[doc_dd], outputs=[doc_viewer])

                gr.Markdown(
                    "---\n### FastAPI REST Microservice Quickstart (`api.py`)\n"
                    "```bash\n"
                    "uvicorn api:app --host 127.0.0.1 --port 8000\n"
                    "# OpenAPI / Swagger UI: http://127.0.0.1:8000/docs\n"
                    "curl http://127.0.0.1:8000/health\n"
                    "curl http://127.0.0.1:8000/models\n"
                    "```"
                )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False, css=RISK_DESK_CSS)
