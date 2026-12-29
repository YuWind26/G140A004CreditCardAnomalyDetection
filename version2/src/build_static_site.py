"""Build handcrafted Fintech Risk-Desk static web deployment (docs/) for GitHub Pages / Cloudflare / Firebase."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.data_utils import CHARTS_DIR, MODELS_DIR, PROJECT_ROOT, RESULTS_DIR, load_and_prepare_data

DOCS_DIR = PROJECT_ROOT / "docs"
ALGORITHMS_DIR = PROJECT_ROOT / "algorithms"


def export_client_logistic_model() -> dict:
    """Export exact trained Logistic Regression weights & RobustScaler stats for client-side scoring."""
    data = load_and_prepare_data(save_eda=False)
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", random_state=42)
    lr.fit(data["X_train"], data["y_train"])
    scaler = data["scaler"]
    return {
        "feature_cols": data["feature_cols"],
        "weights": [round(float(w), 6) for w in lr.coef_[0]],
        "intercept": round(float(lr.intercept_[0]), 6),
        "time_center": round(float(scaler.center_[0]), 6),
        "time_scale": round(float(scaler.scale_[0]), 6),
        "amount_center": round(float(scaler.center_[1]), 6),
        "amount_scale": round(float(scaler.scale_[1]), 6),
    }


def export_compact_curves(basic_30: list) -> dict:
    """Export downsampled ROC & PR curves for the top 6 distinct algorithms for interactive Plotly.js charts."""
    npz = np.load(RESULTS_DIR / "basic_30_curves.npz")
    curves = []
    seen = set()
    for row in basic_30:
        alg = row["Algorithm"]
        if alg in seen:
            continue
        seen.add(alg)
        key = f"{alg}__{row['Sampling']}".replace(" ", "_")
        curves.append({
            "label": row["Variation"],
            "pr_auc": row["PR_AUC"],
            "roc_auc": row["ROC_AUC"],
            "fpr": [round(float(v), 4) for v in npz[f"{key}__fpr"][::2]],
            "tpr": [round(float(v), 4) for v in npz[f"{key}__tpr"][::2]],
            "pr_recall": [round(float(v), 4) for v in npz[f"{key}__pr_recall"][::2]],
            "pr_precision": [round(float(v), 4) for v in npz[f"{key}__pr_precision"][::2]],
        })
        if len(curves) == 6:
            break
    return curves


def export_compact_manifolds() -> dict:
    """Export compact 2D holdout manifold coordinates (all 95 frauds + 1,200 legit points) for fast interactive Plotly scatter."""
    npz = np.load(RESULTS_DIR / "dr_embeddings_2d.npz")
    y = npz["y_vis"]
    fraud_idx = np.where(y == 1)[0]
    legit_idx = np.where(y == 0)[0][:1200]

    def pack(arr):
        return {
            "legit_x": [round(float(v), 3) for v in arr[legit_idx, 0]],
            "legit_y": [round(float(v), 3) for v in arr[legit_idx, 1]],
            "fraud_x": [round(float(v), 3) for v in arr[fraud_idx, 0]],
            "fraud_y": [round(float(v), 3) for v in arr[fraud_idx, 1]],
        }

    return {
        "pca_2d": pack(npz["pca_2d"]),
        "tsne_2d": pack(npz["tsne_2d"]),
        "umap_2d": pack(npz["umap_2d"]),
    }


def build_static_site():
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    charts_dst = DOCS_DIR / "charts"
    charts_dst.mkdir(parents=True, exist_ok=True)

    for png in CHARTS_DIR.glob("*.png"):
        shutil.copy2(png, charts_dst / png.name)

    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    basic_30 = json.loads((RESULTS_DIR / "basic_30_results.json").read_text(encoding="utf-8"))
    advanced_dr = json.loads((RESULTS_DIR / "advanced_dr_results.json").read_text(encoding="utf-8"))
    dr_meta = json.loads((RESULTS_DIR / "dr_metadata.json").read_text(encoding="utf-8"))
    feat_imp = json.loads((RESULTS_DIR / "feature_importances.json").read_text(encoding="utf-8"))
    samples = json.loads((MODELS_DIR / "sample_transactions.json").read_text(encoding="utf-8"))
    client_model = export_client_logistic_model()
    top_curves = export_compact_curves(basic_30)
    manifolds = export_compact_manifolds()

    alg_docs = {}
    for md_file in sorted(ALGORITHMS_DIR.glob("*.md")):
        alg_docs[md_file.name] = md_file.read_text(encoding="utf-8")

    site_data = {
        "project_id": "G140A004_CreditCardAnomalyDetection_122926_AGY",
        "eda": eda,
        "basic_30": basic_30,
        "advanced_dr": advanced_dr,
        "dr_meta": dr_meta,
        "feature_importances": feat_imp,
        "samples": samples,
        "client_model": client_model,
        "top_curves": top_curves,
        "manifolds": manifolds,
        "alg_docs": alg_docs,
    }
    (DOCS_DIR / "site_data.json").write_text(json.dumps(site_data), encoding="utf-8")

    index_html = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Risk Desk | G140A004 Credit Card Anomaly Detection</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      --obsidian: #0b1220;
      --obsidian-2: #111b2e;
      --canvas: #f4f6f9;
      --surface: #ffffff;
      --surface-alt: #f8fafc;
      --ink: #0f172a;
      --ink-muted: #475569;
      --ink-faint: #64748b;
      --rule: #dde3ec;
      --rule-strong: #cbd5e1;
      --teal: #0f766e;
      --teal-soft: #f0fdfa;
      --blue: #1d4ed8;
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --crimson: #b91c1c;
      --crimson-soft: #fef2f2;
      --mono: "IBM Plex Mono", "SFMono-Regular", Consolas, "Liberation Mono", Menlo, monospace;
      --sans: "Inter", "IBM Plex Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    html, body { margin: 0; padding: 0; background: var(--canvas); color: var(--ink); font-family: var(--sans); font-size: 14px; line-height: 1.48; -webkit-font-smoothing: antialiased; }
    .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

    /* Top Risk-Desk Command Bar */
    .topbar { background: var(--obsidian); color: #f8fafc; border-bottom: 1px solid #1e293b; }
    .topbar-inner { max-width: 1360px; margin: 0 auto; padding: 14px 24px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 14px; }
    .brand { display: flex; align-items: center; gap: 12px; }
    .brand-mark { width: 10px; height: 32px; background: var(--teal); border-radius: 2px; }
    .brand h1 { margin: 0; font-size: 1.08rem; font-weight: 700; letter-spacing: 0.01em; color: #ffffff; }
    .brand-sub { font-size: 0.76rem; color: #94a3b8; font-family: var(--mono); margin-top: 2px; }
    .topbar-meta { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
    .status-chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 10px; border-radius: 4px; background: var(--obsidian-2); border: 1px solid #263449; font-size: 0.74rem; font-family: var(--mono); color: #cbd5e1; }
    .status-dot { width: 7px; height: 7px; border-radius: 50%; background: #14b8a6; }
    .nav-link { display: inline-flex; align-items: center; padding: 6px 12px; border-radius: 4px; background: var(--teal); color: #ffffff; text-decoration: none; font-size: 0.76rem; font-weight: 600; letter-spacing: 0.02em; transition: background 0.15s; }
    .nav-link:hover { background: #115e59; }

    /* Container & Metric Tape */
    .shell { max-width: 1360px; margin: 0 auto; padding: 18px 24px 48px; }
    .kpi-strip { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }
    @media (max-width: 980px) { .kpi-strip { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 560px) { .kpi-strip { grid-template-columns: 1fr; } }
    .kpi-tile { background: var(--surface); border: 1px solid var(--rule); border-left: 3px solid var(--teal); border-radius: 6px; padding: 12px 14px; }
    .kpi-tile.warn { border-left-color: var(--amber); }
    .kpi-tile.info { border-left-color: var(--blue); }
    .kpi-tile.dark { border-left-color: var(--obsidian); }
    .kpi-label { font-size: 0.70rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: var(--ink-faint); }
    .kpi-value { font-family: var(--mono); font-variant-numeric: tabular-nums; font-size: 1.38rem; font-weight: 700; color: var(--ink); margin: 4px 0 2px; }
    .kpi-foot { font-size: 0.76rem; color: var(--ink-muted); }

    /* Navigation Tabs */
    .tab-bar { display: flex; gap: 4px; border-bottom: 1px solid var(--rule-strong); margin-bottom: 18px; overflow-x: auto; }
    .tab-btn { background: transparent; border: none; border-bottom: 2px solid transparent; padding: 10px 16px; font-size: 0.84rem; font-weight: 600; color: var(--ink-muted); cursor: pointer; white-space: nowrap; transition: color 0.15s, border-color 0.15s; }
    .tab-btn:hover { color: var(--ink); }
    .tab-btn.active { color: var(--teal); border-bottom-color: var(--teal); }
    .tab-pane { display: none; }
    .tab-pane.active { display: block; }

    /* Panels & Grids */
    .panel { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 16px 18px; margin-bottom: 16px; }
    .panel-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; padding-bottom: 10px; margin-bottom: 14px; border-bottom: 1px solid var(--rule); }
    .panel-title { margin: 0; font-size: 0.94rem; font-weight: 700; letter-spacing: 0.01em; color: var(--ink); text-transform: uppercase; }
    .panel-sub { font-size: 0.78rem; color: var(--ink-faint); }
    .grid-desk { display: grid; grid-template-columns: 440px 1fr; gap: 16px; align-items: start; }
    .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
    @media (max-width: 1060px) { .grid-desk, .grid-2 { grid-template-columns: 1fr; } }

    /* Controls */
    .field-row { margin-bottom: 12px; }
    label.fld { display: block; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--ink-muted); margin-bottom: 4px; }
    select, input[type="number"] { width: 100%; padding: 7px 9px; border: 1px solid var(--rule-strong); border-radius: 4px; background: var(--surface); color: var(--ink); font-size: 0.84rem; font-family: var(--mono); }
    select { font-family: var(--sans); }
    select:focus, input[type="number"]:focus { outline: none; border-color: var(--teal); box-shadow: 0 0 0 2px rgba(15,118,110,0.12); }
    input[type="range"] { width: 100%; accent-color: var(--teal); cursor: pointer; }
    .feat-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
    .btn-group { display: flex; gap: 8px; margin-top: 12px; }
    .btn { padding: 8px 14px; border-radius: 4px; font-size: 0.80rem; font-weight: 600; letter-spacing: 0.02em; cursor: pointer; border: 1px solid transparent; transition: all 0.15s; }
    .btn-primary { background: var(--obsidian); color: #ffffff; }
    .btn-primary:hover { background: #1e293b; }
    .btn-ghost { background: var(--surface-alt); color: var(--ink); border-color: var(--rule-strong); }
    .btn-ghost:hover { background: #e2e8f0; }

    /* Decision Verdict Card */
    .verdict-card { border: 1px solid var(--rule); border-left: 4px solid var(--teal); background: var(--teal-soft); border-radius: 6px; padding: 14px 16px; margin-bottom: 14px; }
    .verdict-card.fraud { border-left-color: var(--crimson); background: var(--crimson-soft); border-color: #fecaca; }
    .verdict-top { display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
    .tier-badge { display: inline-block; padding: 3px 9px; border-radius: 3px; font-family: var(--mono); font-size: 0.72rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; }
    .tier-LOW { background: #dcfce7; color: #166534; }
    .tier-MODERATE { background: #fef3c7; color: #92400e; }
    .tier-HIGH { background: #fee2e2; color: #991b1b; }
    .tier-CRITICAL { background: #991b1b; color: #ffffff; }
    .verdict-prob { font-family: var(--mono); font-size: 2.0rem; font-weight: 700; line-height: 1.1; margin: 8px 0 4px; color: var(--ink); }
    .gauge-track { width: 100%; height: 8px; background: #e2e8f0; border-radius: 4px; position: relative; margin: 10px 0 8px; overflow: visible; }
    .gauge-fill { height: 100%; border-radius: 4px; transition: width 0.25s ease; }
    .gauge-thresh { position: absolute; top: -4px; width: 2px; height: 16px; background: var(--obsidian); }
    .verdict-meta { display: flex; gap: 16px; flex-wrap: wrap; font-size: 0.78rem; color: var(--ink-muted); font-family: var(--mono); }

    /* Data Tables */
    .controls-bar { display: flex; gap: 12px; flex-wrap: wrap; align-items: end; margin-bottom: 12px; }
    .controls-bar > div { min-width: 190px; }
    .tbl-wrap { overflow-x: auto; max-height: 520px; border: 1px solid var(--rule); border-radius: 4px; }
    table { width: 100%; border-collapse: collapse; font-size: 0.80rem; }
    thead th { background: var(--obsidian); color: #f1f5f9; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; font-size: 0.70rem; padding: 9px 10px; text-align: left; position: sticky; top: 0; z-index: 2; }
    tbody td { padding: 7px 10px; border-bottom: 1px solid var(--rule); color: var(--ink); }
    tbody tr:nth-child(even) td { background: var(--surface-alt); }
    tbody tr:hover td { background: #eef6f6; }
    th.num, td.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }
    .regime-tag { display: inline-block; padding: 2px 7px; border-radius: 3px; font-size: 0.70rem; font-family: var(--mono); font-weight: 600; }
    .reg-Original { background: #e2e8f0; color: #0f172a; }
    .reg-SMOTE { background: #ccfbf1; color: #115e59; }
    .reg-ADASYN { background: #fef3c7; color: #92400e; }
    .delta-pos { color: var(--teal); font-weight: 700; }
    .delta-neg { color: var(--crimson); font-weight: 700; }

    /* Interactive Plot Containers */
    .plot-box { width: 100%; min-height: 360px; }
    .plot-box-tall { width: 100%; min-height: 430px; }
    .chart-gallery { display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr)); gap: 14px; }
    .fig-card { background: var(--surface); border: 1px solid var(--rule); border-radius: 6px; padding: 12px; }
    .fig-card img { width: 100%; height: auto; display: block; border: 1px solid var(--rule); border-radius: 3px; }
    .fig-cap { font-size: 0.76rem; font-family: var(--mono); color: var(--ink-muted); margin-top: 8px; }

    /* Docs & Code */
    pre.code-pane { margin: 0; background: var(--obsidian); color: #e2e8f0; padding: 16px; border-radius: 4px; font-family: var(--mono); font-size: 0.78rem; line-height: 1.55; white-space: pre-wrap; overflow-x: auto; max-height: 580px; }
  </style>
</head>
<body>

<header class="topbar">
  <div class="topbar-inner">
    <div class="brand">
      <div class="brand-mark"></div>
      <div>
        <h1>CARD ANOMALY RISK DESK</h1>
        <div class="brand-sub">G140A004_CreditCardAnomalyDetection_122926_AGY &nbsp;/&nbsp; 30 BASIC + 24 DR BENCHMARK</div>
      </div>
    </div>
    <div class="topbar-meta">
      <span class="status-chip"><span class="status-dot"></span><span id="hdr-model">INITIALIZING</span></span>
      <span class="status-chip" id="hdr-scope">HOLDOUT: 56,746 TXNS</span>
      <a class="nav-link" href="gradio-lite.html">GRADIO-LITE WASM</a>
    </div>
  </div>
</header>

<main class="shell">
  <section class="kpi-strip" id="kpi-strip"></section>

  <nav class="tab-bar" role="tablist">
    <button class="tab-btn active" onclick="openTab('tab-desk', this)">Transaction Risk Desk</button>
    <button class="tab-btn" onclick="openTab('tab-basic30', this)">30-Model Benchmark</button>
    <button class="tab-btn" onclick="openTab('tab-dr', this)">PCA / t-SNE / UMAP Manifolds</button>
    <button class="tab-btn" onclick="openTab('tab-curves', this)">Interactive ROC / PR &amp; Cost</button>
    <button class="tab-btn" onclick="openTab('tab-docs', this)">Algorithm Specs &amp; FastAPI</button>
  </nav>

  <!-- TAB 1: TRANSACTION RISK DESK -->
  <section id="tab-desk" class="tab-pane active">
    <div class="grid-desk">
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">Transaction Inspector</h2>
          <span class="panel-sub">Real Holdout Presets &amp; What-If Inputs</span>
        </div>
        <div class="field-row">
          <label class="fld" for="preset-select">Holdout Sample Transaction</label>
          <select id="preset-select"></select>
        </div>
        <div class="field-row">
          <label class="fld" for="thresh-range">Operating Decision Threshold: <span class="mono" id="thresh-val">0.50</span></label>
          <input type="range" id="thresh-range" min="0.01" max="0.99" step="0.01" value="0.50" />
        </div>
        <div class="field-row">
          <label class="fld">Primary Risk Drivers (Editable Feature Overrides)</label>
          <div class="feat-grid" id="feat-grid"></div>
        </div>
        <div class="btn-group">
          <button class="btn btn-primary" onclick="scoreCurrent()">SCORE TRANSACTION</button>
          <button class="btn btn-ghost" onclick="resetPreset()">RESET PRESET</button>
        </div>
      </div>

      <div>
        <div class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Authorization Decision &amp; Signal Decomposition</h2>
            <span class="panel-sub">Client-Side Calibrated Linear Scorer + Offline Ensemble Reference</span>
          </div>
          <div id="verdict-card" class="verdict-card"></div>
          <div id="plot-feature-profile" class="plot-box" style="min-height:290px;"></div>
        </div>

        <div class="panel">
          <div class="panel-head">
            <h2 class="panel-title">Served Top-5 Model Reference</h2>
            <span class="panel-sub">Holdout Test Performance (56,746 Unseen Transactions)</span>
          </div>
          <div class="tbl-wrap"><table id="top5-mini"></table></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: 30 BASIC ALGORITHMS -->
  <section id="tab-basic30" class="tab-pane">
    <div class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">PR-AUC Matrix (10 Algorithms &times; 3 Regimes)</h2>
          <span class="panel-sub">Hover cells for exact holdout PR-AUC</span>
        </div>
        <div id="plot-prauc-heatmap" class="plot-box-tall"></div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">Prior-Shift Effect: Default vs. Calibrated F1</h2>
          <span class="panel-sub">Threshold recalibration recovers SMOTE/ADASYN F1</span>
        </div>
        <div id="plot-f1-shift" class="plot-box-tall"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Complete 30-Model Benchmark Ledger</h2>
        <span class="panel-sub">Leakage-Free Stratified Split (Original / SMOTE / ADASYN)</span>
      </div>
      <div class="controls-bar">
        <div>
          <label class="fld" for="filter-sampling">Sampling Regime</label>
          <select id="filter-sampling" onchange="renderBasicTable()">
            <option value="All">All Regimes (30)</option>
            <option value="Original">Original (10)</option>
            <option value="SMOTE">SMOTE (10)</option>
            <option value="ADASYN">ADASYN (10)</option>
          </select>
        </div>
        <div>
          <label class="fld" for="sort-basic">Sort Criterion</label>
          <select id="sort-basic" onchange="renderBasicTable()">
            <option value="PR_AUC">PR-AUC (Primary)</option>
            <option value="Best_F1">Calibrated Optimal F1</option>
            <option value="F1">Default F1 (0.50)</option>
            <option value="ROC_AUC">ROC-AUC</option>
            <option value="MCC">Matthews Correlation (MCC)</option>
            <option value="Opt_Total_Cost_USD">Lowest Financial Cost ($)</option>
            <option value="Train_Time_Sec">Fastest Training (s)</option>
          </select>
        </div>
      </div>
      <div class="tbl-wrap"><table id="basic-table"></table></div>
    </div>
  </section>

  <!-- TAB 3: PCA / t-SNE / UMAP -->
  <section id="tab-dr" class="tab-pane">
    <div class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">Interactive Holdout 2D Manifold Explorer</h2>
          <span class="panel-sub">All 95 Unseen Holdout Frauds vs. 1,200 Legitimate Sample</span>
        </div>
        <div class="controls-bar" style="margin-bottom:8px;">
          <div>
            <label class="fld" for="manifold-select">Projection Engine</label>
            <select id="manifold-select" onchange="renderManifoldPlot()">
              <option value="umap_2d">UMAP-2D (Non-Linear Manifold)</option>
              <option value="tsne_2d">Parametric t-SNE-2D (Out-of-Sample MLP Encoder)</option>
              <option value="pca_2d">PCA-2D (Linear Projection)</option>
            </select>
          </div>
        </div>
        <div id="plot-manifold" class="plot-box-tall"></div>
      </div>

      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">30D Baseline vs. Dimensionality Reduction PR-AUC</h2>
          <span class="panel-sub">Top 4 Ensembles Across PCA, UMAP, and Parametric t-SNE</span>
        </div>
        <div id="plot-dr-bars" class="plot-box-tall"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Advanced Dimensionality Reduction Ledger (24 Pipelines)</h2>
        <span class="panel-sub">&Delta; PR-AUC measured directly against each classifier's Full 30D baseline</span>
      </div>
      <div class="tbl-wrap"><table id="dr-table"></table></div>
    </div>
  </section>

  <!-- TAB 4: INTERACTIVE CURVES & COST -->
  <section id="tab-curves" class="tab-pane">
    <div class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">Precision-Recall Curves (Top 6 Algorithms)</h2>
          <span class="panel-sub">Primary discrimination diagnostic at 0.167% fraud rate</span>
        </div>
        <div id="plot-pr-curves" class="plot-box-tall"></div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <h2 class="panel-title">ROC Curves (Top 6 Algorithms)</h2>
          <span class="panel-sub">False positive rate vs. true positive rate across thresholds</span>
        </div>
        <div id="plot-roc-curves" class="plot-box-tall"></div>
      </div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Banking Financial Cost Simulation (Top 12 Models)</h2>
        <span class="panel-sub">Holdout Total Cost = Missed Fraud Amount ($) + $10 Investigation Cost per False Positive</span>
      </div>
      <div id="plot-cost-bars" class="plot-box-tall"></div>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">300-DPI Report Figures Archive</h2>
        <span class="panel-sub">Identical publication figures embedded in PPTX and DOCX deliverables</span>
      </div>
      <div class="chart-gallery" id="charts-gallery"></div>
    </div>
  </section>

  <!-- TAB 5: ALGORITHM DOCS & FASTAPI -->
  <section id="tab-docs" class="tab-pane">
    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Algorithm Documentation (algorithms/*.md)</h2>
        <span class="panel-sub">Mathematical formulations and runnable Python implementations</span>
      </div>
      <div class="controls-bar">
        <div>
          <label class="fld" for="doc-select">Document File</label>
          <select id="doc-select" onchange="renderDoc()"></select>
        </div>
      </div>
      <pre id="doc-content" class="code-pane"></pre>
    </div>

    <div class="panel">
      <div class="panel-head">
        <h2 class="panel-title">Local Gradio Risk Desk &amp; FastAPI Service Commands</h2>
        <span class="panel-sub">Reproducible local execution endpoints</span>
      </div>
      <pre class="code-pane"># Launch local Gradio Risk Desk (full top-5 ensemble bundle + CSV batch scanner)
python app.py                              # http://127.0.0.1:7860

# Launch local FastAPI REST Microservice
uvicorn api:app --host 127.0.0.1 --port 8000   # OpenAPI Docs: http://127.0.0.1:8000/docs

# Verify FastAPI health & model registry
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/models</pre>
    </div>
  </section>
</main>

<script>
let DATA = null;
let CURRENT_FEATS = {};
const KEY_FEATS = ["Time","Amount","V17","V14","V12","V10","V16","V11","V4","V7","V3","V2"];
const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d"] };
const PLOT_FONT = { family: "IBM Plex Sans, Inter, sans-serif", size: 11.5, color: "#0f172a" };
const PALETTE = ["#0f766e", "#1d4ed8", "#b91c1c", "#b45309", "#6d28d9", "#0f172a"];

const CHART_LIST = [
  ["01_eda_class_imbalance_amount.png", "FIG 01 // CLASS IMBALANCE (599:1) & AMOUNT SKEW"],
  ["02_eda_feature_correlations.png", "FIG 02 // FEATURE-TARGET PEARSON CORRELATIONS"],
  ["03_eda_time_fraud_pattern.png", "FIG 03 // CIRCADIAN VOLUME VS. HOURLY FRAUD SPIKE"],
  ["06_basic30_precision_recall_shift.png", "FIG 06 // PRECISION-RECALL SHIFT UNDER SMOTE & ADASYN"],
  ["09_basic30_confusion_matrices.png", "FIG 09 // TOP-2 ENSEMBLE CONFUSION MATRICES"],
  ["11_basic30_speed_vs_prauc.png", "FIG 11 // TRAINING LATENCY VS. PR-AUC PARETO FRONTIER"],
  ["12_feature_importance_consensus.png", "FIG 12 // MULTI-ENSEMBLE FEATURE IMPORTANCE CONSENSUS"],
  ["13_dr_pca_scree.png", "FIG 13 // PCA SCREE PLOT (PRE-ORTHOGONALIZED V1-V28)"],
  ["16_dr_delta_heatmap.png", "FIG 16 // DELTA PR-AUC HEATMAP VS. FULL 30D BASELINE"]
];

function openTab(id, btn) {
  document.querySelectorAll(".tab-pane").forEach(p => p.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  btn.classList.add("active");
  // Trigger Plotly resize when switching tabs
  setTimeout(() => {
    document.querySelectorAll("#" + id + " .js-plotly-plot").forEach(el => {
      if (window.Plotly) Plotly.Plots.resize(el);
    });
  }, 40);
}

function sigmoid(z) { return 1.0 / (1.0 + Math.exp(-Math.max(-35, Math.min(35, z)))); }

function predictClientLR(feats) {
  const m = DATA.client_model;
  let z = m.intercept;
  const contribs = {};
  for (let i = 0; i < m.feature_cols.length; i++) {
    const col = m.feature_cols[i];
    let v = Number(feats[col] || 0);
    if (col === "Time") v = (v - m.time_center) / m.time_scale;
    if (col === "Amount") v = (v - m.amount_center) / m.amount_scale;
    const c = m.weights[i] * v;
    z += c;
    contribs[col] = c;
  }
  return { prob: sigmoid(z), logit: z, contribs };
}

function tier(p) { return p >= 0.85 ? "CRITICAL" : p >= 0.50 ? "HIGH" : p >= 0.15 ? "MODERATE" : "LOW"; }

function loadPreset(idx) {
  const s = DATA.samples[idx];
  CURRENT_FEATS = Object.assign({}, s.features);
  KEY_FEATS.forEach(k => {
    const el = document.getElementById("feat_" + k);
    if (el) el.value = Number(CURRENT_FEATS[k]).toFixed(4);
  });
  scoreCurrent(s);
}

function resetPreset() {
  loadPreset(Number(document.getElementById("preset-select").value));
}

function scoreCurrent(presetMeta) {
  KEY_FEATS.forEach(k => {
    const el = document.getElementById("feat_" + k);
    if (el) CURRENT_FEATS[k] = Number(el.value || 0);
  });
  const thresh = Number(document.getElementById("thresh-range").value);
  const res = predictClientLR(CURRENT_FEATS);
  const prob = res.prob;
  const pred = prob >= thresh ? 1 : 0;
  const riskTier = tier(prob);

  const card = document.getElementById("verdict-card");
  card.className = "verdict-card" + (pred === 1 ? " fraud" : "");
  const fillCol = pred === 1 ? "#b91c1c" : "#0f766e";
  const refBlock = presetMeta
    ? `<span>GROUND TRUTH: <strong>${presetMeta.true_class === 1 ? "FRAUD (1)" : "LEGIT (0)"}</strong></span><span>BEST ENSEMBLE SCORE: <strong>${(presetMeta.best_model_prob * 100).toFixed(2)}%</strong></span>`
    : `<span>MODE: <strong>CUSTOM WHAT-IF VECTOR</strong></span>`;

  card.innerHTML = `
    <div class="verdict-top">
      <strong style="font-size:0.80rem;letter-spacing:0.06em;color:${fillCol};">${pred === 1 ? "ALERT // FLAG FOR BLOCK OR STEP-UP" : "CLEARED // APPROVE AUTHORIZATION"}</strong>
      <span class="tier-badge tier-${riskTier}">TIER: ${riskTier}</span>
    </div>
    <div class="verdict-prob">${(prob * 100).toFixed(2)}% <span style="font-size:0.86rem;font-weight:500;color:#475569;">fraud probability (logit ${res.logit.toFixed(2)})</span></div>
    <div class="gauge-track">
      <div class="gauge-fill" style="width:${Math.min(100, prob * 100).toFixed(1)}%;background:${fillCol};"></div>
      <div class="gauge-thresh" style="left:${(thresh * 100).toFixed(1)}%;" title="Decision Threshold ${thresh.toFixed(2)}"></div>
    </div>
    <div class="verdict-meta">
      <span>THRESHOLD: <strong>${thresh.toFixed(2)}</strong></span>
      <span>AMOUNT: <strong>$${Number(CURRENT_FEATS.Amount || 0).toFixed(2)}</strong></span>
      ${refBlock}
    </div>
  `;

  // Interactive Log-Odds Contribution Decomposition Bar Chart
  if (window.Plotly) {
    const entries = Object.entries(res.contribs)
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 10)
      .reverse();
    Plotly.react("plot-feature-profile", [{
      type: "bar",
      orientation: "h",
      y: entries.map(e => e[0]),
      x: entries.map(e => Number(e[1].toFixed(4))),
      marker: { color: entries.map(e => e[1] >= 0 ? "#b91c1c" : "#0f766e") },
      hovertemplate: "<b>%{y}</b><br>Log-Odds Contribution: %{x:+.4f}<extra></extra>"
    }], {
      margin: { t: 28, r: 18, b: 38, l: 60 },
      title: { text: "Top 10 Feature Contributions to Fraud Log-Odds (+ Increases Risk, - Decreases Risk)", font: { size: 12, color: "#0f172a" }, x: 0 },
      xaxis: { title: "Log-Odds Contribution (w_i * x_i)", zeroline: true, zerolinecolor: "#0f172a", gridcolor: "#e2e8f0" },
      yaxis: { automargin: true },
      font: PLOT_FONT,
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff"
    }, PLOT_CFG);
  }
}

function renderBasicTable() {
  const filt = document.getElementById("filter-sampling").value;
  const sortKey = document.getElementById("sort-basic").value;
  let rows = DATA.basic_30.slice();
  if (filt !== "All") rows = rows.filter(r => r.Sampling === filt);
  const asc = (sortKey === "Opt_Total_Cost_USD" || sortKey === "Train_Time_Sec");
  rows.sort((a, b) => asc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]);

  let html = `<thead><tr><th>#</th><th>Model Variation</th><th>Regime</th><th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">F1 (0.5)</th><th class="num">Opt-F1</th><th class="num">Prec</th><th class="num">Rec</th><th class="num">MCC</th><th class="num">Opt Cost ($)</th><th class="num">Train (s)</th></tr></thead><tbody>`;
  rows.forEach((r, i) => {
    html += `<tr><td class="mono">${i + 1}</td><td><strong>${r.Variation}</strong></td><td><span class="regime-tag reg-${r.Sampling}">${r.Sampling}</span></td><td class="num"><strong>${r.PR_AUC.toFixed(4)}</strong></td><td class="num">${r.ROC_AUC.toFixed(4)}</td><td class="num">${r.F1.toFixed(4)}</td><td class="num">${r.Best_F1.toFixed(4)}</td><td class="num">${r.Precision.toFixed(3)}</td><td class="num">${r.Recall.toFixed(3)}</td><td class="num">${r.MCC.toFixed(3)}</td><td class="num">$${Math.round(r.Opt_Total_Cost_USD).toLocaleString()}</td><td class="num">${r.Train_Time_Sec.toFixed(1)}</td></tr>`;
  });
  html += "</tbody>";
  document.getElementById("basic-table").innerHTML = html;
}

function renderBasicPlots() {
  if (!window.Plotly) return;
  const regimes = ["Original", "SMOTE", "ADASYN"];
  const maxByAlg = {};
  DATA.basic_30.forEach(r => { maxByAlg[r.Algorithm] = Math.max(maxByAlg[r.Algorithm] || 0, r.PR_AUC); });
  const algs = Object.keys(maxByAlg).sort((a, b) => maxByAlg[a] - maxByAlg[b]);

  const z = algs.map(alg => regimes.map(reg => {
    const m = DATA.basic_30.find(r => r.Algorithm === alg && r.Sampling === reg);
    return m ? Number(m.PR_AUC.toFixed(4)) : 0;
  }));

  Plotly.newPlot("plot-prauc-heatmap", [{
    type: "heatmap",
    x: regimes,
    y: algs,
    z: z,
    colorscale: [[0, "#f8fafc"], [0.45, "#99f6e4"], [0.8, "#0f766e"], [1, "#0b1220"]],
    zmin: 0, zmax: 0.90,
    text: z.map(row => row.map(v => v.toFixed(4))),
    texttemplate: "%{text}",
    hovertemplate: "<b>%{y}</b> (%{x})<br>PR-AUC: %{z:.4f}<extra></extra>"
  }], {
    margin: { t: 18, r: 16, b: 42, l: 150 },
    font: PLOT_FONT,
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff"
  }, PLOT_CFG);

  // Prior-Shift F1 Dumbbell/Grouped Comparison for SMOTE
  const smoteRows = algs.map(a => DATA.basic_30.find(r => r.Algorithm === a && r.Sampling === "SMOTE"));
  Plotly.newPlot("plot-f1-shift", [
    {
      type: "bar", orientation: "h", name: "Default F1 (p >= 0.50)",
      y: algs, x: smoteRows.map(r => r.F1),
      marker: { color: "#94a3b8" }
    },
    {
      type: "bar", orientation: "h", name: "Calibrated Optimal F1",
      y: algs, x: smoteRows.map(r => r.Best_F1),
      marker: { color: "#0f766e" }
    }
  ], {
    barmode: "group",
    margin: { t: 36, r: 16, b: 42, l: 150 },
    xaxis: { title: "F1-Score (SMOTE Regime)", range: [0, 0.96], gridcolor: "#e2e8f0" },
    legend: { orientation: "h", y: 1.12 },
    font: PLOT_FONT,
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff"
  }, PLOT_CFG);
}

function renderDRTableAndPlots() {
  let html = `<thead><tr><th>#</th><th>DR Pipeline</th><th>Method</th><th class="num">Dims</th><th class="num">PR-AUC</th><th class="num">&Delta; vs 30D</th><th class="num">ROC-AUC</th><th class="num">F1 (0.5)</th><th class="num">Opt-F1</th><th class="num">Opt Cost ($)</th><th class="num">Train (s)</th></tr></thead><tbody>`;
  DATA.advanced_dr.forEach((r, i) => {
    const cls = r.Delta_PR_AUC >= 0 ? "delta-pos" : "delta-neg";
    html += `<tr><td class="mono">${i + 1}</td><td><strong>${r.Pipeline}</strong></td><td>${r.DR_Method}</td><td class="num">${r.Dimensions}D</td><td class="num"><strong>${r.PR_AUC.toFixed(4)}</strong></td><td class="num ${cls}">${r.Delta_PR_AUC >= 0 ? "+" : ""}${r.Delta_PR_AUC.toFixed(4)}</td><td class="num">${r.ROC_AUC.toFixed(4)}</td><td class="num">${r.F1.toFixed(4)}</td><td class="num">${r.Best_F1.toFixed(4)}</td><td class="num">$${Math.round(r.Opt_Total_Cost_USD).toLocaleString()}</td><td class="num">${r.Train_Time_Sec.toFixed(1)}</td></tr>`;
  });
  html += "</tbody>";
  document.getElementById("dr-table").innerHTML = html;

  renderManifoldPlot();

  if (window.Plotly) {
    const topAlgs = [...new Set(DATA.advanced_dr.map(r => r.Algorithm))];
    const drOrder = ["30D Original", "PCA-15D", "PCA-10D", "UMAP-10D", "UMAP-2D", "t-SNE-2D (Parametric)", "PCA-2D"];
    const traces = topAlgs.map((alg, idx) => ({
      type: "bar",
      name: alg,
      x: drOrder,
      y: drOrder.map(dr => {
        if (dr === "30D Original") {
          const b = DATA.basic_30.find(r => r.Algorithm === alg && r.Sampling === "Original");
          return b ? b.PR_AUC : 0;
        }
        const m = DATA.advanced_dr.find(r => r.Algorithm === alg && r.DR_Method === dr);
        return m ? m.PR_AUC : 0;
      }),
      marker: { color: PALETTE[idx % PALETTE.length] }
    }));
    Plotly.newPlot("plot-dr-bars", traces, {
      barmode: "group",
      margin: { t: 36, r: 16, b: 80, l: 54 },
      yaxis: { title: "PR-AUC", range: [0, 0.96], gridcolor: "#e2e8f0" },
      xaxis: { tickangle: -20 },
      legend: { orientation: "h", y: 1.12 },
      font: PLOT_FONT,
      paper_bgcolor: "#ffffff",
      plot_bgcolor: "#ffffff"
    }, PLOT_CFG);
  }
}

function renderManifoldPlot() {
  if (!window.Plotly) return;
  const key = document.getElementById("manifold-select").value;
  const m = DATA.manifolds[key];
  Plotly.react("plot-manifold", [
    {
      type: "scattergl", mode: "markers", name: "Legitimate (1,200 holdout sample)",
      x: m.legit_x, y: m.legit_y,
      marker: { color: "#94a3b8", size: 4.5, opacity: 0.42 }
    },
    {
      type: "scattergl", mode: "markers", name: "Fraud (All 95 holdout cases)",
      x: m.fraud_x, y: m.fraud_y,
      marker: { color: "#b91c1c", size: 7.5, line: { color: "#ffffff", width: 0.8 } }
    }
  ], {
    margin: { t: 20, r: 16, b: 44, l: 50 },
    xaxis: { title: "Component 1", gridcolor: "#e2e8f0", zeroline: false },
    yaxis: { title: "Component 2", gridcolor: "#e2e8f0", zeroline: false },
    legend: { orientation: "h", y: 1.10 },
    font: PLOT_FONT,
    paper_bgcolor: "#ffffff",
    plot_bgcolor: "#ffffff"
  }, PLOT_CFG);
}

function renderCurveAndCostPlots() {
  if (!window.Plotly) return;
  const prTraces = DATA.top_curves.map((c, i) => ({
    type: "scatter", mode: "lines", name: `${c.label} (${c.pr_auc.toFixed(4)})`,
    x: c.pr_recall, y: c.pr_precision, line: { color: PALETTE[i % PALETTE.length], width: 2.2 }
  }));
  Plotly.newPlot("plot-pr-curves", prTraces, {
    margin: { t: 18, r: 16, b: 46, l: 54 },
    xaxis: { title: "Recall", range: [0, 1.02], gridcolor: "#e2e8f0" },
    yaxis: { title: "Precision", range: [0, 1.02], gridcolor: "#e2e8f0" },
    legend: { x: 0.02, y: 0.05, bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#dde3ec", borderwidth: 1 },
    font: PLOT_FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
  }, PLOT_CFG);

  const rocTraces = DATA.top_curves.map((c, i) => ({
    type: "scatter", mode: "lines", name: `${c.label} (${c.roc_auc.toFixed(4)})`,
    x: c.fpr, y: c.tpr, line: { color: PALETTE[i % PALETTE.length], width: 2.2 }
  }));
  rocTraces.push({
    type: "scatter", mode: "lines", name: "Random Baseline",
    x: [0, 1], y: [0, 1], line: { color: "#94a3b8", dash: "dash", width: 1.2 }
  });
  Plotly.newPlot("plot-roc-curves", rocTraces, {
    margin: { t: 18, r: 16, b: 46, l: 54 },
    xaxis: { title: "False Positive Rate", range: [0, 1.01], gridcolor: "#e2e8f0" },
    yaxis: { title: "True Positive Rate", range: [0, 1.02], gridcolor: "#e2e8f0" },
    legend: { x: 0.42, y: 0.06, bgcolor: "rgba(255,255,255,0.88)", bordercolor: "#dde3ec", borderwidth: 1 },
    font: PLOT_FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
  }, PLOT_CFG);

  const top12 = DATA.basic_30.slice().sort((a, b) => a.Opt_Total_Cost_USD - b.Opt_Total_Cost_USD).slice(0, 12).reverse();
  Plotly.newPlot("plot-cost-bars", [
    {
      type: "bar", orientation: "h", name: "Default Threshold (0.50) Cost",
      y: top12.map(r => r.Variation), x: top12.map(r => r.Total_Cost_USD),
      marker: { color: "#cbd5e1" }
    },
    {
      type: "bar", orientation: "h", name: "Calibrated Optimal Cost ($)",
      y: top12.map(r => r.Variation), x: top12.map(r => r.Opt_Total_Cost_USD),
      marker: { color: "#0f766e" }
    }
  ], {
    barmode: "group",
    margin: { t: 36, r: 24, b: 48, l: 210 },
    xaxis: { title: "Total Holdout Financial Cost (USD)", gridcolor: "#e2e8f0" },
    shapes: [{
      type: "line", x0: DATA.eda.test_total_fraud_usd, x1: DATA.eda.test_total_fraud_usd,
      y0: -0.5, y1: 11.5, line: { color: "#b91c1c", width: 2, dash: "dash" }
    }],
    annotations: [{
      x: DATA.eda.test_total_fraud_usd, y: 11.2, text: `No-Model Loss ($${Math.round(DATA.eda.test_total_fraud_usd).toLocaleString()})`,
      showarrow: false, xanchor: "right", font: { color: "#b91c1c", size: 11 }
    }],
    legend: { orientation: "h", y: 1.12 },
    font: PLOT_FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
  }, PLOT_CFG);
}

function renderDoc() {
  const k = document.getElementById("doc-select").value;
  document.getElementById("doc-content").textContent = DATA.alg_docs[k] || "";
}

fetch("site_data.json").then(r => r.json()).then(d => {
  DATA = d;
  const best = d.basic_30[0];
  const bestDr = d.advanced_dr[0];
  const bestCost = d.basic_30.slice().sort((a, b) => a.Opt_Total_Cost_USD - b.Opt_Total_Cost_USD)[0];
  const savingsPct = (1 - bestCost.Opt_Total_Cost_USD / d.eda.test_total_fraud_usd) * 100;

  document.getElementById("hdr-model").textContent = `CHAMPION: ${best.Variation.toUpperCase()} (${best.PR_AUC.toFixed(4)})`;
  document.getElementById("hdr-scope").textContent = `HOLDOUT: ${d.eda.test_rows.toLocaleString()} TXNS / ${d.eda.test_fraud} FRAUDS`;

  document.getElementById("kpi-strip").innerHTML = `
    <div class="kpi-tile"><div class="kpi-label">Champion 30D PR-AUC</div><div class="kpi-value">${best.PR_AUC.toFixed(4)}</div><div class="kpi-foot">${best.Variation} | Opt-F1 ${best.Best_F1.toFixed(4)}</div></div>
    <div class="kpi-tile info"><div class="kpi-label">Holdout Loss Saved</div><div class="kpi-value">${savingsPct.toFixed(1)}%</div><div class="kpi-foot">$${Math.round(bestCost.Opt_Total_Cost_USD).toLocaleString()} vs $${Math.round(d.eda.test_total_fraud_usd).toLocaleString()} exposure</div></div>
    <div class="kpi-tile warn"><div class="kpi-label">Deduplicated Corpus</div><div class="kpi-value">${d.eda.dedup_rows.toLocaleString()}</div><div class="kpi-foot">${d.eda.dedup_fraud} fraud (${d.eda.dedup_fraud_pct}%) | ${d.eda.duplicates_removed.toLocaleString()} dups purged</div></div>
    <div class="kpi-tile dark"><div class="kpi-label">Top DR Pipeline</div><div class="kpi-value">${bestDr.PR_AUC.toFixed(4)}</div><div class="kpi-foot">${bestDr.Pipeline} (${bestDr.Dimensions}D)</div></div>
  `;

  document.getElementById("feat-grid").innerHTML = KEY_FEATS.map(k =>
    `<div><label class="fld" for="feat_${k}">${k}</label><input type="number" step="0.01" id="feat_${k}" onchange="scoreCurrent()" /></div>`
  ).join("");
  const ps = document.getElementById("preset-select");
  ps.innerHTML = d.samples.map((s, i) => `<option value="${i}">${s.label} — True: ${s.true_class === 1 ? "FRAUD" : "LEGIT"}</option>`).join("");
  ps.onchange = () => loadPreset(Number(ps.value));
  document.getElementById("thresh-range").oninput = e => {
    document.getElementById("thresh-val").textContent = Number(e.target.value).toFixed(2);
    scoreCurrent();
  };
  loadPreset(0);

  const top5 = d.basic_30.slice(0, 5);
  document.getElementById("top5-mini").innerHTML =
    `<thead><tr><th>Model Variation</th><th>Regime</th><th class="num">PR-AUC</th><th class="num">Opt-F1</th><th class="num">Opt Thresh</th><th class="num">Opt Cost ($)</th></tr></thead><tbody>` +
    top5.map(r => `<tr><td><strong>${r.Variation}</strong></td><td><span class="regime-tag reg-${r.Sampling}">${r.Sampling}</span></td><td class="num"><strong>${r.PR_AUC.toFixed(4)}</strong></td><td class="num">${r.Best_F1.toFixed(4)}</td><td class="num">${r.Optimal_Threshold.toFixed(3)}</td><td class="num">$${Math.round(r.Opt_Total_Cost_USD).toLocaleString()}</td></tr>`).join("") +
    "</tbody>";

  renderBasicTable();
  renderBasicPlots();
  renderDRTableAndPlots();
  renderCurveAndCostPlots();

  document.getElementById("charts-gallery").innerHTML = CHART_LIST.map(([f, cap]) =>
    `<div class="fig-card"><img src="charts/${f}" loading="lazy" alt="${cap}" /><div class="fig-cap">${cap}</div></div>`
  ).join("");

  const ds = document.getElementById("doc-select");
  ds.innerHTML = Object.keys(d.alg_docs).map(k => `<option value="${k}">${k}</option>`).join("");
  renderDoc();
});
</script>
</body>
</html>
"""
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")

    # Clean Fintech Risk-Desk @gradio/lite companion page (zero emojis)
    weights_json = json.dumps(client_model)
    samples_json = json.dumps(samples)
    gradio_lite_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Gradio Lite Risk Desk | G140A004 Credit Card Anomaly Detection</title>
  <script type="module" crossorigin src="https://cdn.jsdelivr.net/npm/@gradio/lite/dist/lite.js"></script>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@gradio/lite/dist/lite.css" />
  <style>
    body {{ margin: 0; background: #f4f6f9; font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .hdr {{ background: #0b1220; color: #f8fafc; padding: 12px 22px; display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #0f766e; font-size: 0.84rem; }}
    .hdr a {{ color: #5eead4; text-decoration: none; font-weight: 600; font-family: monospace; }}
  </style>
</head>
<body>
  <div class="hdr">
    <span><strong>CARD ANOMALY RISK DESK</strong> &nbsp;//&nbsp; G140A004_CreditCardAnomalyDetection_122926_AGY (GRADIO-LITE WASM)</span>
    <a href="index.html">&larr; RETURN TO FULL RISK DESK</a>
  </div>
  <gradio-lite>
import json
import math
import gradio as gr

MODEL = json.loads(r'''{weights_json}''')
SAMPLES = json.loads(r'''{samples_json}''')
SAMPLE_MAP = {{s["label"]: s for s in SAMPLES}}

def score_tx(preset_label, amount, v17, v14, v12, v10, v11, v4, threshold):
    base = dict(SAMPLE_MAP[preset_label]["features"])
    base["Amount"] = float(amount)
    base["V17"] = float(v17)
    base["V14"] = float(v14)
    base["V12"] = float(v12)
    base["V10"] = float(v10)
    base["V11"] = float(v11)
    base["V4"] = float(v4)
    z = MODEL["intercept"]
    for col, w in zip(MODEL["feature_cols"], MODEL["weights"]):
        v = float(base.get(col, 0.0))
        if col == "Time":
            v = (v - MODEL["time_center"]) / MODEL["time_scale"]
        elif col == "Amount":
            v = (v - MODEL["amount_center"]) / MODEL["amount_scale"]
        z += w * v
    prob = 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, z))))
    verdict = "FRAUD ALERT" if prob >= threshold else "CLEARED (LEGITIMATE)"
    tier = "CRITICAL" if prob >= 0.85 else ("HIGH" if prob >= 0.50 else ("MODERATE" if prob >= 0.15 else "LOW"))
    return f"### {{verdict}} | Fraud Probability: `{{prob*100:.2f}}%` | Risk Tier: `{{tier}}` | Threshold: `{{threshold:.2f}}`"

def load_p(label):
    f = SAMPLE_MAP[label]["features"]
    return f["Amount"], f["V17"], f["V14"], f["V12"], f["V10"], f["V11"], f["V4"]

d0 = SAMPLES[0]["features"]
with gr.Blocks(title="G140A004 Risk Desk — Gradio Lite") as demo:
    gr.Markdown("## Credit Card Anomaly Risk Desk (Browser-Side Gradio Lite)")
    preset = gr.Dropdown(list(SAMPLE_MAP.keys()), value=SAMPLES[0]["label"], label="Holdout Sample Preset")
    with gr.Row():
        amt = gr.Number(value=d0["Amount"], label="Amount (USD)")
        v17 = gr.Number(value=d0["V17"], label="V17")
        v14 = gr.Number(value=d0["V14"], label="V14")
        v12 = gr.Number(value=d0["V12"], label="V12")
    with gr.Row():
        v10 = gr.Number(value=d0["V10"], label="V10")
        v11 = gr.Number(value=d0["V11"], label="V11")
        v4 = gr.Number(value=d0["V4"], label="V4")
        th = gr.Slider(0.01, 0.99, value=0.50, step=0.01, label="Decision Threshold")
    btn = gr.Button("Score Transaction", variant="primary")
    out = gr.Markdown()
    preset.change(load_p, [preset], [amt, v17, v14, v12, v10, v11, v4])
    btn.click(score_tx, [preset, amt, v17, v14, v12, v10, v11, v4, th], [out])

demo.launch()
  </gradio-lite>
</body>
</html>
"""
    (DOCS_DIR / "gradio-lite.html").write_text(gradio_lite_html, encoding="utf-8")

    firebase_cfg = {
        "hosting": {
            "site": "g140a004-creditcardanomalydetection-122926-agy",
            "public": "docs",
            "ignore": ["firebase.json", "**/.*", "**/node_modules/**"],
        }
    }
    (PROJECT_ROOT / "firebase.json").write_text(json.dumps(firebase_cfg, indent=2), encoding="utf-8")
    print(f"Built Fintech Risk-Desk static site in {DOCS_DIR} (index.html, gradio-lite.html, site_data.json, charts) + firebase.json")


if __name__ == "__main__":
    build_static_site()
