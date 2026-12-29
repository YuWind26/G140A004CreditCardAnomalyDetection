"""Build a bespoke editorial Fintech Risk-Desk static website (docs/) — warm stone, deep pine & oxblood palette, zero AI slop."""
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
    """Export trained Logistic Regression weights & RobustScaler parameters for live browser scoring."""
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


def export_compact_curves(basic_30: list) -> list:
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
  <title>Credit Card Anomaly Detection — Empirical Risk Desk (G140A004)</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet" />
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {
      color-scheme: light;
      --paper: #f7f5f0;
      --paper-deep: #ebe6dc;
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
      --ochre-soft: #faf3e4;
      --slate-accent: #224066;
      --serif: "Newsreader", Georgia, "Times New Roman", serif;
      --sans: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --mono: "JetBrains Mono", "SFMono-Regular", Consolas, monospace;
    }

    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      padding: 0;
      background: var(--paper);
      color: var(--ink);
      font-family: var(--sans);
      font-size: 14px;
      line-height: 1.55;
      -webkit-font-smoothing: antialiased;
    }

    .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }

    /* Editorial Masthead */
    .masthead {
      background: var(--surface);
      border-bottom: 1px solid var(--rule-strong);
      position: sticky;
      top: 0;
      z-index: 40;
    }
    .masthead-inner {
      max-width: 1320px;
      margin: 0 auto;
      padding: 14px 28px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 24px;
      flex-wrap: wrap;
    }
    .brand-block { display: flex; flex-direction: column; gap: 2px; }
    .brand-eyebrow {
      font-family: var(--mono);
      font-size: 11px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      color: var(--pine);
      font-weight: 600;
    }
    .brand-title {
      font-family: var(--serif);
      font-size: 23px;
      font-weight: 500;
      letter-spacing: -0.015em;
      color: var(--ink);
      margin: 0;
      line-height: 1.15;
    }
    .nav-links {
      display: flex;
      align-items: center;
      gap: 4px;
      flex-wrap: wrap;
    }
    .nav-tab {
      background: transparent;
      border: none;
      padding: 8px 13px;
      border-radius: 5px;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 500;
      color: var(--ink-2);
      cursor: pointer;
      transition: background 0.15s, color 0.15s;
    }
    .nav-tab:hover { background: var(--paper); color: var(--ink); }
    .nav-tab.active {
      background: var(--ink);
      color: #ffffff;
      font-weight: 600;
    }
    .nav-sep { width: 1px; height: 18px; background: var(--rule-strong); margin: 0 6px; }
    .nav-ext {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--pine);
      text-decoration: none;
      padding: 7px 11px;
      border: 1px solid var(--pine);
      border-radius: 5px;
      font-weight: 500;
      transition: background 0.15s, color 0.15s;
    }
    .nav-ext:hover { background: var(--pine); color: #ffffff; }

    /* Main Canvas */
    .page { max-width: 1320px; margin: 0 auto; padding: 24px 28px 64px; }

    /* Unified Architectural Market Ledger Strip */
    .ledger-strip {
      display: grid;
      grid-template-columns: repeat(4, 1fr);
      background: var(--surface);
      border: 1px solid var(--rule-strong);
      border-radius: 8px;
      margin-bottom: 24px;
      overflow: hidden;
    }
    @media (max-width: 960px) { .ledger-strip { grid-template-columns: repeat(2, 1fr); } }
    @media (max-width: 560px) { .ledger-strip { grid-template-columns: 1fr; } }
    .ledger-cell {
      padding: 16px 20px;
      border-right: 1px solid var(--rule);
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .ledger-cell:last-child { border-right: none; }
    .ledger-lbl {
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.06em;
      color: var(--ink-3);
    }
    .ledger-num {
      font-family: var(--serif);
      font-size: 30px;
      font-weight: 500;
      letter-spacing: -0.02em;
      color: var(--ink);
      line-height: 1.1;
      font-variant-numeric: tabular-nums;
    }
    .ledger-num.pine { color: var(--pine); }
    .ledger-meta {
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-2);
    }

    /* Views */
    .view { display: none; }
    .view.active { display: block; animation: fadeIn 0.18s ease-out; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: none; } }

    /* Section Header */
    .section-intro {
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 20px;
      flex-wrap: wrap;
      margin-bottom: 18px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--rule-strong);
    }
    .section-intro h2 {
      font-family: var(--serif);
      font-size: 26px;
      font-weight: 500;
      margin: 0 0 4px;
      letter-spacing: -0.015em;
      color: var(--ink);
    }
    .section-intro p {
      margin: 0;
      color: var(--ink-2);
      max-width: 720px;
      font-size: 13.5px;
    }

    /* Surfaces */
    .card {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 8px;
      padding: 20px 22px;
      margin-bottom: 18px;
    }
    .card-hd {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .card-hd h3 {
      margin: 0;
      font-size: 14.5px;
      font-weight: 600;
      color: var(--ink);
      letter-spacing: -0.005em;
    }
    .card-hd .hint { font-size: 12px; color: var(--ink-3); }

    .layout-desk { display: grid; grid-template-columns: 430px 1fr; gap: 20px; align-items: start; }
    .layout-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; align-items: start; }
    .layout-manifold { display: grid; grid-template-columns: 1.55fr 1fr; gap: 20px; align-items: start; }
    .layout-docs { display: grid; grid-template-columns: 270px 1fr; gap: 20px; align-items: start; }
    @media (max-width: 1020px) {
      .layout-desk, .layout-2, .layout-manifold, .layout-docs { grid-template-columns: 1fr; }
    }

    /* Preset Pills */
    .preset-stack { display: flex; flex-direction: column; gap: 6px; margin-bottom: 16px; }
    .preset-btn {
      width: 100%;
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 9px 12px;
      border: 1px solid var(--rule);
      border-radius: 6px;
      background: var(--paper);
      color: var(--ink);
      cursor: pointer;
      text-align: left;
      font-family: var(--sans);
      font-size: 13px;
      transition: border-color 0.15s, background 0.15s;
    }
    .preset-btn:hover { border-color: var(--rule-strong); background: var(--surface); }
    .preset-btn.active {
      background: var(--surface);
      border-color: var(--ink);
      box-shadow: inset 3px 0 0 var(--ink);
      font-weight: 600;
    }
    .tag-fraud { font-family: var(--mono); font-size: 10.5px; color: var(--oxblood); background: var(--oxblood-soft); padding: 2px 7px; border-radius: 3px; font-weight: 600; }
    .tag-legit { font-family: var(--mono); font-size: 10.5px; color: var(--pine); background: var(--pine-soft); padding: 2px 7px; border-radius: 3px; font-weight: 600; }

    /* Threshold & Feature Inputs */
    .ctl-label {
      display: flex;
      justify-content: space-between;
      font-size: 12px;
      font-weight: 600;
      color: var(--ink-2);
      margin-bottom: 6px;
    }
    input[type="range"] {
      width: 100%;
      accent-color: var(--pine);
      cursor: pointer;
      margin-bottom: 16px;
    }
    .feat-list { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 14px; }
    .feat-item {
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 7px 9px;
      background: var(--paper);
    }
    .feat-item label {
      display: flex;
      justify-content: space-between;
      font-family: var(--mono);
      font-size: 11px;
      color: var(--ink-3);
      margin-bottom: 4px;
    }
    .feat-item input[type="number"] {
      width: 100%;
      border: 1px solid var(--rule);
      border-radius: 4px;
      padding: 5px 7px;
      background: var(--surface);
      font-family: var(--mono);
      font-size: 12.5px;
      color: var(--ink);
    }
    .feat-item input[type="number"]:focus { outline: none; border-color: var(--pine); }

    .action-row { display: flex; gap: 8px; }
    .btn-ink {
      flex: 1;
      padding: 10px 14px;
      background: var(--ink);
      color: #ffffff;
      border: 1px solid var(--ink);
      border-radius: 6px;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }
    .btn-ink:hover { background: #2c2a27; }
    .btn-outline {
      padding: 10px 14px;
      background: var(--surface);
      color: var(--ink-2);
      border: 1px solid var(--rule-strong);
      border-radius: 6px;
      font-family: var(--sans);
      font-size: 13px;
      font-weight: 500;
      cursor: pointer;
    }
    .btn-outline:hover { background: var(--paper); color: var(--ink); }

    /* Decision Verdict Ledger */
    .verdict-panel {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 16px;
      align-items: center;
      padding: 18px 20px;
      border-radius: 7px;
      border: 1px solid var(--rule-strong);
      background: var(--pine-soft);
      margin-bottom: 18px;
    }
    .verdict-panel.is-fraud { background: var(--oxblood-soft); border-color: #e6beb9; }
    .verdict-kicker {
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 600;
      letter-spacing: 0.06em;
      text-transform: uppercase;
      color: var(--pine);
    }
    .verdict-panel.is-fraud .verdict-kicker { color: var(--oxblood); }
    .verdict-headline {
      font-family: var(--serif);
      font-size: 26px;
      font-weight: 500;
      margin: 2px 0 6px;
      color: var(--ink);
    }
    .verdict-prob-col { text-align: right; }
    .verdict-prob {
      font-family: var(--serif);
      font-size: 40px;
      font-weight: 500;
      line-height: 1;
      color: var(--ink);
      font-variant-numeric: tabular-nums;
    }
    .verdict-tier {
      display: inline-block;
      margin-top: 6px;
      font-family: var(--mono);
      font-size: 11px;
      font-weight: 600;
      padding: 3px 8px;
      border-radius: 4px;
      border: 1px solid currentColor;
    }
    .tier-LOW { color: var(--pine); background: #ffffff; }
    .tier-MODERATE { color: var(--ochre); background: #ffffff; }
    .tier-HIGH, .tier-CRITICAL { color: var(--oxblood); background: #ffffff; }

    .meter-wrap { grid-column: 1 / -1; }
    .meter-track { height: 7px; background: rgba(22, 21, 19, 0.1); border-radius: 4px; position: relative; }
    .meter-bar { height: 100%; border-radius: 4px; transition: width 0.22s ease; }
    .meter-notch { position: absolute; top: -5px; width: 2px; height: 17px; background: var(--ink); }
    .verdict-foot {
      grid-column: 1 / -1;
      display: flex;
      gap: 20px;
      flex-wrap: wrap;
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-2);
      padding-top: 6px;
      border-top: 1px solid rgba(22, 21, 19, 0.08);
    }

    /* Segmented Filter Controls */
    .filter-bar {
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 14px;
    }
    .seg-group {
      display: inline-flex;
      background: var(--paper);
      border: 1px solid var(--rule);
      border-radius: 6px;
      padding: 3px;
      gap: 2px;
    }
    .seg-btn {
      border: none;
      background: transparent;
      padding: 6px 12px;
      border-radius: 4px;
      font-family: var(--sans);
      font-size: 12.5px;
      font-weight: 500;
      color: var(--ink-2);
      cursor: pointer;
    }
    .seg-btn.active { background: var(--surface); color: var(--ink); font-weight: 600; box-shadow: 0 1px 2px rgba(0,0,0,0.06); }
    select.clean-select {
      padding: 7px 12px;
      border: 1px solid var(--rule-strong);
      border-radius: 6px;
      background: var(--surface);
      font-family: var(--sans);
      font-size: 12.5px;
      color: var(--ink);
    }
    select.clean-select option {
      background: var(--surface);
      color: var(--ink);
    }

    /* Financial Statement Tables */
    .tbl-scroll { overflow-x: auto; max-height: 540px; }
    table.ledger { width: 100%; border-collapse: collapse; font-size: 12.5px; }
    table.ledger thead th {
      text-align: left;
      font-size: 11px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--ink-3);
      padding: 10px 10px;
      border-top: 1.5px solid var(--ink);
      border-bottom: 1px solid var(--rule-strong);
      background: var(--surface);
      position: sticky;
      top: 0;
      z-index: 2;
    }
    table.ledger tbody td {
      padding: 9px 10px;
      border-bottom: 1px solid var(--rule);
      color: var(--ink);
      vertical-align: middle;
    }
    table.ledger tbody tr:hover td { background: var(--paper); }
    table.ledger tbody tr.top-row td { background: var(--pine-soft); }
    table.ledger th.num, table.ledger td.num { text-align: right; font-family: var(--mono); font-variant-numeric: tabular-nums; }

    .regime-pill {
      display: inline-block;
      font-family: var(--mono);
      font-size: 10.5px;
      padding: 2px 7px;
      border-radius: 3px;
      border: 1px solid var(--rule-strong);
      background: var(--paper);
      color: var(--ink-2);
    }
    .regime-pill.SMOTE { border-color: #9dc5b8; background: var(--pine-soft); color: var(--pine); }
    .regime-pill.ADASYN { border-color: #dfbe8f; background: var(--ochre-soft); color: var(--ochre); }

    .bar-cell { display: inline-flex; align-items: center; gap: 8px; justify-content: flex-end; }
    .micro-bar { width: 54px; height: 5px; background: var(--paper-deep); border-radius: 3px; overflow: hidden; display: inline-block; }
    .micro-bar > span { display: block; height: 100%; background: var(--pine); }

    .pos { color: var(--pine); font-weight: 600; }
    .neg { color: var(--oxblood); font-weight: 600; }

    /* Insight Notes Rail */
    .note-item { padding: 12px 0; border-bottom: 1px solid var(--rule); }
    .note-item:last-child { border-bottom: none; padding-bottom: 0; }
    .note-item h4 { margin: 0 0 4px; font-size: 13px; font-weight: 600; color: var(--ink); }
    .note-item p { margin: 0; font-size: 12.8px; color: var(--ink-2); }

    /* Plots & Figures */
    .plot-area { width: 100%; min-height: 350px; }
    .plot-tall { width: 100%; min-height: 430px; }
    .fig-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 18px; }
    @media (max-width: 820px) { .fig-grid { grid-template-columns: 1fr; } }
    .fig-tile {
      background: var(--surface);
      border: 1px solid var(--rule);
      border-radius: 8px;
      padding: 12px;
      cursor: zoom-in;
      transition: border-color 0.15s;
    }
    .fig-tile:hover { border-color: var(--ink); }
    .fig-tile img { width: 100%; height: auto; display: block; border-radius: 4px; }
    .fig-tile figcaption { margin-top: 8px; font-size: 12px; color: var(--ink-2); }

    /* Docs Reader */
    .doc-nav { display: flex; flex-direction: column; gap: 4px; }
    .doc-nav-btn {
      text-align: left;
      padding: 9px 12px;
      border: 1px solid transparent;
      border-radius: 6px;
      background: transparent;
      font-family: var(--mono);
      font-size: 12px;
      color: var(--ink-2);
      cursor: pointer;
    }
    .doc-nav-btn:hover { background: var(--paper-deep); color: var(--ink); }
    .doc-nav-btn.active { background: var(--surface); border-color: var(--rule-strong); color: var(--pine); font-weight: 600; }

    .prose { font-size: 13.8px; color: var(--ink); line-height: 1.65; }
    .prose h1, .prose h2, .prose h3 { font-family: var(--serif); font-weight: 500; color: var(--ink); margin: 18px 0 8px; }
    .prose h1 { font-size: 24px; margin-top: 0; border-bottom: 1px solid var(--rule); padding-bottom: 8px; }
    .prose h2 { font-size: 19px; }
    .prose h3 { font-size: 15.5px; }
    .prose pre {
      background: #1a1917;
      color: #e9e6df;
      padding: 14px 16px;
      border-radius: 6px;
      overflow-x: auto;
      font-family: var(--mono);
      font-size: 12px;
      line-height: 1.5;
    }
    .prose code { font-family: var(--mono); font-size: 12.2px; background: var(--paper-deep); color: var(--ink); padding: 1px 5px; border-radius: 3px; }
    .prose pre code { background: transparent; padding: 0; color: #f3efe8; }
    .prose blockquote { margin: 12px 0; padding: 10px 14px; border-left: 3px solid var(--pine); background: var(--pine-soft); color: var(--ink-2); border-radius: 0 5px 5px 0; }
    .prose ul { padding-left: 20px; }

    /* Lightbox */
    .lightbox {
      display: none;
      position: fixed;
      inset: 0;
      background: rgba(22, 21, 19, 0.84);
      z-index: 100;
      align-items: center;
      justify-content: center;
      padding: 28px;
      cursor: zoom-out;
    }
    .lightbox.open { display: flex; }
    .lightbox img { max-width: 94vw; max-height: 90vh; border-radius: 6px; background: #fff; padding: 8px; }

    footer.site-foot {
      max-width: 1320px;
      margin: 0 auto;
      padding: 20px 28px 40px;
      border-top: 1px solid var(--rule-strong);
      display: flex;
      justify-content: space-between;
      flex-wrap: wrap;
      gap: 10px;
      font-family: var(--mono);
      font-size: 11.5px;
      color: var(--ink-3);
    }
  </style>
</head>
<body>

<header class="masthead">
  <div class="masthead-inner">
    <div class="brand-block">
      <span class="brand-eyebrow">G140A004 · Empirical Fraud Research &amp; Risk Desk</span>
      <h1 class="brand-title">Credit Card Anomaly Detection</h1>
    </div>
    <nav class="nav-links" role="tablist">
      <button class="nav-tab active" onclick="showView('v-workbench', this)">Risk Workbench</button>
      <button class="nav-tab" onclick="showView('v-basic30', this)">30-Model Study</button>
      <button class="nav-tab" onclick="showView('v-manifolds', this)">PCA · t-SNE · UMAP</button>
      <button class="nav-tab" onclick="showView('v-economics', this)">Curves &amp; Cost</button>
      <button class="nav-tab" onclick="showView('v-docs', this)">Specs &amp; API</button>
      <span class="nav-sep"></span>
      <a class="nav-ext" href="gradio-lite.html">Gradio Lite</a>
    </nav>
  </div>
</header>

<main class="page">
  <section class="ledger-strip" id="ledger-strip"></section>

  <!-- VIEW 1: RISK WORKBENCH -->
  <section id="v-workbench" class="view active">
    <div class="section-intro">
      <div>
        <h2>Transaction Risk Workbench</h2>
        <p>Inspect real unseen holdout transactions from <code>creditcard.csv</code>, adjust operating decision cutoffs, and perturb key principal components to observe live log-odds sensitivity.</p>
      </div>
    </div>

    <div class="layout-desk">
      <div class="card">
        <div class="card-hd">
          <h3>Holdout Case Presets</h3>
          <span class="hint">Unseen 20% test split</span>
        </div>
        <div class="preset-stack" id="preset-stack"></div>

        <div class="ctl-label">
          <span>Decision Threshold</span>
          <span class="mono" id="thresh-readout">0.50</span>
        </div>
        <input type="range" id="thresh-slider" min="0.01" max="0.99" step="0.01" value="0.50" />

        <div class="card-hd" style="margin-top:4px; margin-bottom:10px;">
          <h3>Key Signal Overrides</h3>
          <span class="hint">Edit any value to simulate</span>
        </div>
        <div class="feat-list" id="feat-list"></div>

        <div class="action-row">
          <button class="btn-ink" onclick="runScoring()">Re-score transaction</button>
          <button class="btn-outline" onclick="selectPreset(ACTIVE_PRESET)">Reset</button>
        </div>
      </div>

      <div>
        <div class="card">
          <div class="card-hd">
            <h3>Authorization Verdict &amp; Feature Attribution</h3>
            <span class="hint">Calibrated client scorer + offline champion reference</span>
          </div>
          <div id="verdict-panel" class="verdict-panel"></div>
          <div id="plot-contrib" class="plot-area" style="min-height:300px;"></div>
        </div>

        <div class="card">
          <div class="card-hd">
            <h3>Top 5 Production Ensemble Benchmarks</h3>
            <span class="hint">Evaluated on 56,746 unseen holdout transactions</span>
          </div>
          <div class="tbl-scroll"><table class="ledger" id="mini-top5"></table></div>
        </div>
      </div>
    </div>
  </section>

  <!-- VIEW 2: 30-MODEL STUDY -->
  <section id="v-basic30" class="view">
    <div class="section-intro">
      <div>
        <h2>30 Basic Algorithm Variations</h2>
        <p>Ten diverse model families evaluated across unmodified Original, SMOTE, and ADASYN training regimes with strict train-only resampling and post-split deduplication.</p>
      </div>
    </div>

    <div class="layout-2">
      <div class="card">
        <div class="card-hd">
          <h3>PR-AUC Across Regimes (10 &times; 3 Matrix)</h3>
          <span class="hint">Primary ranking metric at 0.167% fraud rate</span>
        </div>
        <div id="plot-heatmap" class="plot-tall"></div>
      </div>
      <div class="card">
        <div class="card-hd">
          <h3>Prior-Shift Calibration Recovery (SMOTE)</h3>
          <span class="hint">Default p &ge; 0.50 F1 vs. calibrated Optimal F1</span>
        </div>
        <div id="plot-dumbbell" class="plot-tall"></div>
      </div>
    </div>

    <div class="card">
      <div class="filter-bar">
        <div class="seg-group" id="regime-pills">
          <button class="seg-btn active" onclick="setRegimeFilter('All', this)">All (30)</button>
          <button class="seg-btn" onclick="setRegimeFilter('Original', this)">Original (10)</button>
          <button class="seg-btn" onclick="setRegimeFilter('SMOTE', this)">SMOTE (10)</button>
          <button class="seg-btn" onclick="setRegimeFilter('ADASYN', this)">ADASYN (10)</button>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <span style="font-size:12px; color:var(--ink-3);">Sort by</span>
          <select id="sort-basic" class="clean-select" onchange="renderBasicTable()">
            <option value="PR_AUC">PR-AUC (Primary)</option>
            <option value="Best_F1">Calibrated Optimal F1</option>
            <option value="F1">Default F1 (0.50)</option>
            <option value="ROC_AUC">ROC-AUC</option>
            <option value="MCC">Matthews Correlation</option>
            <option value="Opt_Total_Cost_USD">Lowest Holdout Cost ($)</option>
            <option value="Train_Time_Sec">Fastest Training (s)</option>
          </select>
        </div>
      </div>
      <div class="tbl-scroll"><table class="ledger" id="basic-table"></table></div>
    </div>
  </section>

  <!-- VIEW 3: MANIFOLDS -->
  <section id="v-manifolds" class="view">
    <div class="section-intro">
      <div>
        <h2>Dimensionality Reduction: PCA, Parametric t-SNE &amp; UMAP</h2>
        <p>Evaluating linear and non-linear embeddings paired with the Top 4 classifiers (XGBoost, CatBoost, MLP Neural Net, Extra Trees). Parametric t-SNE uses a train-only MLP out-of-sample encoder to prevent transductive leakage.</p>
      </div>
    </div>

    <div class="layout-manifold">
      <div class="card">
        <div class="filter-bar" style="margin-bottom:10px;">
          <h3 style="margin:0; font-size:14.5px;">Unseen Holdout 2D Manifold</h3>
          <div class="seg-group">
            <button class="seg-btn active" onclick="switchManifold('umap_2d', this)">UMAP 2D</button>
            <button class="seg-btn" onclick="switchManifold('tsne_2d', this)">Parametric t-SNE 2D</button>
            <button class="seg-btn" onclick="switchManifold('pca_2d', this)">PCA 2D</button>
          </div>
        </div>
        <div id="plot-manifold" class="plot-tall"></div>
      </div>

      <div class="card">
        <div class="card-hd">
          <h3>Empirical Geometry Notes</h3>
          <span class="hint">Verified on holdout test set</span>
        </div>
        <div class="note-item">
          <h4>Flat PCA Eigenspectrum</h4>
          <p>Because V1–V28 are already pre-orthogonalized PCA components, 10 components capture only 39.5% of total variance (15D captures 56.3%). Linear PCA-2D collapses fraud into the normal cloud (PR-AUC &le; 0.028).</p>
        </div>
        <div class="note-item">
          <h4>22.4&times; Non-Linear Gain at 2D</h4>
          <p>UMAP-2D + Extra Trees reaches <strong>0.6377 PR-AUC</strong> (Opt-F1 0.7296), outperforming Parametric t-SNE-2D (0.4885) and beating linear PCA-2D by more than twenty-fold.</p>
        </div>
        <div class="note-item">
          <h4>Leakage-Free Out-of-Sample t-SNE</h4>
          <p>Fitted strictly on an 8,378-row training anchor preserving 100% of training frauds, then mapped to unseen test rows via a neural MLP encoder (<strong>R&sup2; = 0.9688</strong>).</p>
        </div>
        <div class="note-item">
          <h4>Production Role</h4>
          <p>Keep full 30D features for primary scoring (PCA-10D + CatBoost trails 30D by &minus;0.094 PR-AUC), and deploy UMAP-2D / Parametric t-SNE-2D for analyst triage maps and latent drift monitoring.</p>
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-hd">
        <h3>Full 30D Baseline vs. Compressed Representations</h3>
        <span class="hint">PR-AUC across Top 4 classifiers</span>
      </div>
      <div id="plot-dr-compare" class="plot-area"></div>
    </div>

    <div class="card">
      <div class="card-hd">
        <h3>Complete 24-Pipeline Dimensionality Reduction Ledger</h3>
        <span class="hint">&Delta; PR-AUC measured relative to each algorithm's 30D Original baseline</span>
      </div>
      <div class="tbl-scroll"><table class="ledger" id="dr-table"></table></div>
    </div>
  </section>

  <!-- VIEW 4: CURVES & ECONOMICS -->
  <section id="v-economics" class="view">
    <div class="section-intro">
      <div>
        <h2>Discrimination Curves &amp; Banking Cost Simulation</h2>
        <p>Evaluating every model against real holdout transaction exposure ($14,766.31 in missed fraud value plus $10 investigation cost per false positive alert).</p>
      </div>
    </div>

    <div class="layout-2">
      <div class="card">
        <div class="card-hd">
          <h3>Precision–Recall Curves (Top 6 Algorithms)</h3>
          <span class="hint">Reveals precision retention above 70% recall</span>
        </div>
        <div id="plot-pr" class="plot-tall"></div>
      </div>
      <div class="card">
        <div class="card-hd">
          <h3>ROC Curves (Top 6 Algorithms)</h3>
          <span class="hint">True positive rate vs. false positive rate</span>
        </div>
        <div id="plot-roc" class="plot-tall"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-hd">
        <h3>Total Holdout Economic Loss (Top 12 Most Cost-Effective Models)</h3>
        <span class="hint">Default cutoff vs. calibrated operating threshold against no-model baseline</span>
      </div>
      <div id="plot-cost" class="plot-tall"></div>
    </div>

    <div class="card">
      <div class="card-hd">
        <h3>300-DPI Report Figures</h3>
        <span class="hint">Click any figure to inspect full resolution</span>
      </div>
      <div class="fig-grid" id="fig-grid"></div>
    </div>
  </section>

  <!-- VIEW 5: SPECS & API -->
  <section id="v-docs" class="view">
    <div class="section-intro">
      <div>
        <h2>Algorithm Specifications &amp; Serving Interfaces</h2>
        <p>Mathematical foundations and runnable Python implementations stored in <code>algorithms/</code>, alongside the local Gradio app and FastAPI REST service contract.</p>
      </div>
    </div>

    <div class="layout-docs">
      <div class="card" style="padding:14px;">
        <div class="card-hd" style="margin-bottom:8px;">
          <h3>algorithms/</h3>
        </div>
        <div class="doc-nav" id="doc-nav"></div>
      </div>

      <div class="card">
        <article id="doc-prose" class="prose"></article>
      </div>
    </div>

    <div class="card">
      <div class="card-hd">
        <h3>Local Execution &amp; FastAPI Service Contract</h3>
        <span class="hint">Run directly from repository root</span>
      </div>
      <div class="prose">
        <pre><code># 1. Start the full Python Gradio Risk Desk (top-5 ensemble bundle + CSV batch scanner)
python app.py                                 # http://127.0.0.1:7860

# 2. Start the typed FastAPI REST microservice
uvicorn api:app --host 127.0.0.1 --port 8000  # OpenAPI Docs: http://127.0.0.1:8000/docs

# 3. Verify health, model registry, and single-transaction prediction
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/models</code></pre>
      </div>
    </div>
  </section>
</main>

<footer class="site-foot">
  <span>G140A004_CreditCardAnomalyDetection_122926_AGY · ULB Credit Card Fraud Empirical Benchmark</span>
  <span>54 Verified Pipelines (30 Basic + 24 DR) · Built without heavy frontend frameworks</span>
</footer>

<div id="lightbox" class="lightbox" onclick="this.classList.remove('open')">
  <img id="lightbox-img" src="" alt="Expanded chart" />
</div>

<script>
let DATA = null;
let ACTIVE_PRESET = 0;
let ACTIVE_REGIME = "All";
let CURRENT_FEATS = {};
const EDIT_FEATS = ["Amount", "Time", "V17", "V14", "V12", "V10", "V11", "V4", "V16", "V7"];
const PLOT_CFG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"] };
const FONT = { family: "Plus Jakarta Sans, -apple-system, sans-serif", size: 11.5, color: "#161513" };
const SERIES = ["#1b4d3e", "#2c4a6e", "#9f2b23", "#965a14", "#5c4d7d", "#4a4640"];

const FIGURES = [
  ["01_eda_class_imbalance_amount.png", "Figure 1 — Extreme 599:1 class imbalance and bimodal transaction amount distribution."],
  ["02_eda_feature_correlations.png", "Figure 2 — Pearson correlation of all 30 features with the fraud label."],
  ["03_eda_time_fraud_pattern.png", "Figure 3 — 48-hour circadian transaction volume versus overnight fraud prevalence spikes."],
  ["06_basic30_precision_recall_shift.png", "Figure 4 — Precision–recall operating trajectories induced by SMOTE and ADASYN at cutoff 0.50."],
  ["09_basic30_confusion_matrices.png", "Figure 5 — Confusion matrices of top 2 ensemble families across Original, SMOTE, and ADASYN."],
  ["11_basic30_speed_vs_prauc.png", "Figure 6 — Training latency versus PR-AUC Pareto frontier."],
  ["12_feature_importance_consensus.png", "Figure 7 — Multi-ensemble feature importance consensus across V14, V17, V12, V10, and V11."],
  ["13_dr_pca_scree.png", "Figure 8 — PCA scree plot confirming V1–V28 are pre-orthogonalized components."]
];

function showView(id, btn) {
  document.querySelectorAll(".view").forEach(v => v.classList.remove("active"));
  document.querySelectorAll(".nav-tab").forEach(b => b.classList.remove("active"));
  document.getElementById(id).classList.add("active");
  btn.classList.add("active");
  setTimeout(() => {
    document.querySelectorAll("#" + id + " .js-plotly-plot").forEach(el => {
      if (window.Plotly) Plotly.Plots.resize(el);
    });
  }, 40);
}

function sigmoid(z) { return 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, z)))); }

function scoreClientModel(feats) {
  const m = DATA.client_model;
  let z = m.intercept;
  const contribs = {};
  for (let i = 0; i < m.feature_cols.length; i++) {
    const c = m.feature_cols[i];
    let v = Number(feats[c] || 0);
    if (c === "Time") v = (v - m.time_center) / m.time_scale;
    if (c === "Amount") v = (v - m.amount_center) / m.amount_scale;
    const part = m.weights[i] * v;
    z += part;
    contribs[c] = part;
  }
  return { prob: sigmoid(z), logit: z, contribs };
}

function riskTier(p) { return p >= 0.85 ? "CRITICAL" : p >= 0.50 ? "HIGH" : p >= 0.15 ? "MODERATE" : "LOW"; }

function selectPreset(idx) {
  ACTIVE_PRESET = idx;
  document.querySelectorAll(".preset-btn").forEach((b, i) => b.classList.toggle("active", i === idx));
  const s = DATA.samples[idx];
  CURRENT_FEATS = Object.assign({}, s.features);
  EDIT_FEATS.forEach(k => {
    const el = document.getElementById("in_" + k);
    if (el) el.value = Number(CURRENT_FEATS[k]).toFixed(k === "Amount" || k === "Time" ? 2 : 4);
  });
  runScoring(s);
}

function runScoring(presetMeta) {
  EDIT_FEATS.forEach(k => {
    const el = document.getElementById("in_" + k);
    if (el) CURRENT_FEATS[k] = Number(el.value || 0);
  });
  const thresh = Number(document.getElementById("thresh-slider").value);
  const res = scoreClientModel(CURRENT_FEATS);
  const isFraud = res.prob >= thresh;
  const tier = riskTier(res.prob);

  const vp = document.getElementById("verdict-panel");
  vp.className = "verdict-panel" + (isFraud ? " is-fraud" : "");
  const barCol = isFraud ? "#9f2b23" : "#1b4d3e";
  const refText = presetMeta
    ? `<span>Ground Truth: <strong>${presetMeta.true_class === 1 ? "Fraud" : "Legitimate"}</strong></span><span>Champion XGBoost: <strong>${(presetMeta.best_model_prob * 100).toFixed(2)}%</strong></span>`
    : `<span>Mode: <strong>Modified What-If Input</strong></span>`;

  vp.innerHTML = `
    <div>
      <div class="verdict-kicker">${isFraud ? "Flagged for Intervention" : "Authorization Cleared"}</div>
      <div class="verdict-headline">${isFraud ? "Decline or Step-Up Challenge" : "Approve Transaction"}</div>
      <div style="font-size:12.5px; color:var(--ink-2);">Evaluated against operating threshold <span class="mono">${thresh.toFixed(2)}</span> (log-odds <span class="mono">${res.logit.toFixed(2)}</span>).</div>
    </div>
    <div class="verdict-prob-col">
      <div class="verdict-prob">${(res.prob * 100).toFixed(2)}%</div>
      <span class="verdict-tier tier-${tier}">${tier} RISK</span>
    </div>
    <div class="meter-wrap">
      <div class="meter-track">
        <div class="meter-bar" style="width:${Math.min(100, res.prob * 100).toFixed(1)}%; background:${barCol};"></div>
        <div class="meter-notch" style="left:${(thresh * 100).toFixed(1)}%;" title="Cutoff ${thresh.toFixed(2)}"></div>
      </div>
    </div>
    <div class="verdict-foot">
      <span>Amount: <strong>$${Number(CURRENT_FEATS.Amount || 0).toLocaleString(undefined, {minimumFractionDigits:2, maximumFractionDigits:2})}</strong></span>
      <span>Elapsed: <strong>${(Number(CURRENT_FEATS.Time || 0) / 3600).toFixed(1)}h</strong></span>
      ${refText}
    </div>
  `;

  if (window.Plotly) {
    const top = Object.entries(res.contribs).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 10).reverse();
    Plotly.react("plot-contrib", [{
      type: "bar",
      orientation: "h",
      y: top.map(e => e[0]),
      x: top.map(e => Number(e[1].toFixed(4))),
      marker: { color: top.map(e => e[1] >= 0 ? "#9f2b23" : "#1b4d3e") },
      hovertemplate: "<b>%{y}</b><br>Log-odds contribution: %{x:+.4f}<extra></extra>"
    }], {
      margin: { t: 26, r: 18, b: 40, l: 54 },
      title: { text: "Top 10 Log-Odds Drivers (+ Raises Fraud Risk, − Lowers Risk)", font: { size: 12.5, color: "#4a4640" }, x: 0 },
      xaxis: { title: "Contribution (wᵢ · xᵢ)", zeroline: true, zerolinecolor: "#161513", gridcolor: "#efece4" },
      yaxis: { automargin: true },
      font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
    }, PLOT_CFG);
  }
}

function setRegimeFilter(val, btn) {
  ACTIVE_REGIME = val;
  document.querySelectorAll("#regime-pills .seg-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderBasicTable();
}

function renderBasicTable() {
  const sortKey = document.getElementById("sort-basic").value;
  let rows = DATA.basic_30.slice();
  if (ACTIVE_REGIME !== "All") rows = rows.filter(r => r.Sampling === ACTIVE_REGIME);
  const asc = (sortKey === "Opt_Total_Cost_USD" || sortKey === "Train_Time_Sec");
  rows.sort((a, b) => asc ? a[sortKey] - b[sortKey] : b[sortKey] - a[sortKey]);

  let html = `<thead><tr><th>#</th><th>Model Variation</th><th>Regime</th><th class="num">PR-AUC</th><th class="num">ROC-AUC</th><th class="num">F1 (0.5)</th><th class="num">Opt F1</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">MCC</th><th class="num">Opt Cost</th><th class="num">Train</th></tr></thead><tbody>`;
  rows.forEach((r, i) => {
    const pct = Math.min(100, Math.max(2, r.PR_AUC * 100));
    html += `<tr class="${i === 0 ? 'top-row' : ''}">
      <td class="mono">${i + 1}</td>
      <td><strong>${r.Variation}</strong></td>
      <td><span class="regime-pill ${r.Sampling}">${r.Sampling}</span></td>
      <td class="num"><span class="bar-cell"><span class="micro-bar"><span style="width:${pct.toFixed(1)}%"></span></span><strong>${r.PR_AUC.toFixed(4)}</strong></span></td>
      <td class="num">${r.ROC_AUC.toFixed(4)}</td>
      <td class="num">${r.F1.toFixed(4)}</td>
      <td class="num">${r.Best_F1.toFixed(4)}</td>
      <td class="num">${r.Precision.toFixed(3)}</td>
      <td class="num">${r.Recall.toFixed(3)}</td>
      <td class="num">${r.MCC.toFixed(3)}</td>
      <td class="num">$${Math.round(r.Opt_Total_Cost_USD).toLocaleString()}</td>
      <td class="num">${r.Train_Time_Sec.toFixed(1)}s</td>
    </tr>`;
  });
  html += "</tbody>";
  document.getElementById("basic-table").innerHTML = html;
}

function renderBasicCharts() {
  if (!window.Plotly) return;
  const regimes = ["Original", "SMOTE", "ADASYN"];
  const maxAlg = {};
  DATA.basic_30.forEach(r => { maxAlg[r.Algorithm] = Math.max(maxAlg[r.Algorithm] || 0, r.PR_AUC); });
  const algs = Object.keys(maxAlg).sort((a, b) => maxAlg[a] - maxAlg[b]);

  const z = algs.map(alg => regimes.map(reg => {
    const m = DATA.basic_30.find(r => r.Algorithm === alg && r.Sampling === reg);
    return m ? Number(m.PR_AUC.toFixed(4)) : 0;
  }));

  Plotly.newPlot("plot-heatmap", [{
    type: "heatmap", x: regimes, y: algs, z,
    colorscale: [[0, "#f7f5f0"], [0.45, "#b7d3c6"], [0.8, "#2e6f5b"], [1, "#12352a"]],
    zmin: 0, zmax: 0.90,
    text: z.map(row => row.map(v => v.toFixed(4))),
    texttemplate: "%{text}",
    hovertemplate: "<b>%{y}</b> (%{x})<br>PR-AUC: %{z:.4f}<extra></extra>"
  }], {
    margin: { t: 16, r: 16, b: 40, l: 148 },
    font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
  }, PLOT_CFG);

  // Bespoke Dumbbell / Connected Dot Plot for SMOTE Prior-Shift Calibration Recovery
  const sm = algs.map(a => DATA.basic_30.find(r => r.Algorithm === a && r.Sampling === "SMOTE"));
  const shapes = algs.map((a, i) => ({
    type: "line", x0: sm[i].F1, x1: sm[i].Best_F1, y0: a, y1: a,
    line: { color: "#cfc8bc", width: 2.5 }
  }));
  Plotly.newPlot("plot-dumbbell", [
    {
      type: "scatter", mode: "markers", name: "Default F1 (p ≥ 0.50)",
      y: algs, x: sm.map(r => r.F1),
      marker: { color: "#9f2b23", size: 10, line: { color: "#ffffff", width: 1.5 } }
    },
    {
      type: "scatter", mode: "markers", name: "Calibrated Optimal F1",
      y: algs, x: sm.map(r => r.Best_F1),
      marker: { color: "#1b4d3e", size: 11, symbol: "diamond", line: { color: "#ffffff", width: 1.5 } }
    }
  ], {
    shapes,
    margin: { t: 38, r: 18, b: 44, l: 148 },
    xaxis: { title: "F1-Score (SMOTE Regime)", range: [0, 0.95], gridcolor: "#efece4" },
    yaxis: { gridcolor: "#f7f5f0" },
    legend: { orientation: "h", y: 1.11 },
    font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
  }, PLOT_CFG);
}

function switchManifold(key, btn) {
  document.querySelectorAll("#v-manifolds .seg-btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  renderManifold(key);
}

function renderManifold(key) {
  if (!window.Plotly) return;
  const m = DATA.manifolds[key];
  Plotly.react("plot-manifold", [
    {
      type: "scattergl", mode: "markers", name: "Legitimate (1,200 sample)",
      x: m.legit_x, y: m.legit_y,
      marker: { color: "#b5aea2", size: 4.5, opacity: 0.45 }
    },
    {
      type: "scattergl", mode: "markers", name: "Fraud (All 95 holdout)",
      x: m.fraud_x, y: m.fraud_y,
      marker: { color: "#9f2b23", size: 8, line: { color: "#ffffff", width: 1 } }
    }
  ], {
    margin: { t: 24, r: 16, b: 44, l: 48 },
    xaxis: { title: "Embedding Axis 1", gridcolor: "#efece4", zeroline: false },
    yaxis: { title: "Embedding Axis 2", gridcolor: "#efece4", zeroline: false },
    legend: { orientation: "h", y: 1.09 },
    font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
  }, PLOT_CFG);
}

function renderDRSection() {
  renderManifold("umap_2d");

  let html = `<thead><tr><th>#</th><th>Pipeline</th><th>Method</th><th class="num">Dims</th><th class="num">PR-AUC</th><th class="num">&Delta; vs 30D</th><th class="num">ROC-AUC</th><th class="num">F1 (0.5)</th><th class="num">Opt F1</th><th class="num">Opt Cost</th><th class="num">Train</th></tr></thead><tbody>`;
  DATA.advanced_dr.forEach((r, i) => {
    const cls = r.Delta_PR_AUC >= 0 ? "pos" : "neg";
    html += `<tr class="${i === 0 ? 'top-row' : ''}">
      <td class="mono">${i + 1}</td>
      <td><strong>${r.Pipeline}</strong></td>
      <td>${r.DR_Method}</td>
      <td class="num">${r.Dimensions}D</td>
      <td class="num"><strong>${r.PR_AUC.toFixed(4)}</strong></td>
      <td class="num ${cls}">${r.Delta_PR_AUC >= 0 ? "+" : ""}${r.Delta_PR_AUC.toFixed(4)}</td>
      <td class="num">${r.ROC_AUC.toFixed(4)}</td>
      <td class="num">${r.F1.toFixed(4)}</td>
      <td class="num">${r.Best_F1.toFixed(4)}</td>
      <td class="num">$${Math.round(r.Opt_Total_Cost_USD).toLocaleString()}</td>
      <td class="num">${r.Train_Time_Sec.toFixed(1)}s</td>
    </tr>`;
  });
  html += "</tbody>";
  document.getElementById("dr-table").innerHTML = html;

  if (window.Plotly) {
    const algs = [...new Set(DATA.advanced_dr.map(r => r.Algorithm))];
    const order = ["30D Original", "PCA-15D", "PCA-10D", "UMAP-10D", "UMAP-2D", "t-SNE-2D (Parametric)", "PCA-2D"];
    const traces = algs.map((alg, idx) => ({
      type: "bar", name: alg, x: order,
      y: order.map(dr => {
        if (dr === "30D Original") {
          const b = DATA.basic_30.find(r => r.Algorithm === alg && r.Sampling === "Original");
          return b ? b.PR_AUC : 0;
        }
        const m = DATA.advanced_dr.find(r => r.Algorithm === alg && r.DR_Method === dr);
        return m ? m.PR_AUC : 0;
      }),
      marker: { color: SERIES[idx % SERIES.length] }
    }));
    Plotly.newPlot("plot-dr-compare", traces, {
      barmode: "group",
      margin: { t: 36, r: 18, b: 68, l: 52 },
      yaxis: { title: "PR-AUC", range: [0, 0.94], gridcolor: "#efece4" },
      xaxis: { tickangle: -14 },
      legend: { orientation: "h", y: 1.12 },
      font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
    }, PLOT_CFG);
  }
}

function renderEconomics() {
  if (window.Plotly) {
    Plotly.newPlot("plot-pr", DATA.top_curves.map((c, i) => ({
      type: "scatter", mode: "lines", name: `${c.label} (${c.pr_auc.toFixed(4)})`,
      x: c.pr_recall, y: c.pr_precision, line: { color: SERIES[i % SERIES.length], width: 2.2 }
    })), {
      margin: { t: 16, r: 16, b: 46, l: 52 },
      xaxis: { title: "Recall", range: [0, 1.02], gridcolor: "#efece4" },
      yaxis: { title: "Precision", range: [0, 1.02], gridcolor: "#efece4" },
      legend: { x: 0.02, y: 0.04, bgcolor: "rgba(255,255,255,0.92)", bordercolor: "#e4dfd5", borderwidth: 1 },
      font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
    }, PLOT_CFG);

    const rocTraces = DATA.top_curves.map((c, i) => ({
      type: "scatter", mode: "lines", name: `${c.label} (${c.roc_auc.toFixed(4)})`,
      x: c.fpr, y: c.tpr, line: { color: SERIES[i % SERIES.length], width: 2.2 }
    }));
    rocTraces.push({ type: "scatter", mode: "lines", name: "No-Skill", x: [0, 1], y: [0, 1], line: { color: "#cfc8bc", dash: "dash", width: 1.3 } });
    Plotly.newPlot("plot-roc", rocTraces, {
      margin: { t: 16, r: 16, b: 46, l: 52 },
      xaxis: { title: "False Positive Rate", range: [0, 1.01], gridcolor: "#efece4" },
      yaxis: { title: "True Positive Rate", range: [0, 1.02], gridcolor: "#efece4" },
      legend: { x: 0.42, y: 0.05, bgcolor: "rgba(255,255,255,0.92)", bordercolor: "#e4dfd5", borderwidth: 1 },
      font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
    }, PLOT_CFG);

    const top12 = DATA.basic_30.slice().sort((a, b) => a.Opt_Total_Cost_USD - b.Opt_Total_Cost_USD).slice(0, 12).reverse();
    Plotly.newPlot("plot-cost", [
      { type: "bar", orientation: "h", name: "Default 0.50 Cost ($)", y: top12.map(r => r.Variation), x: top12.map(r => r.Total_Cost_USD), marker: { color: "#d8d2c7" } },
      { type: "bar", orientation: "h", name: "Calibrated Optimal Cost ($)", y: top12.map(r => r.Variation), x: top12.map(r => r.Opt_Total_Cost_USD), marker: { color: "#1b4d3e" } }
    ], {
      barmode: "group",
      margin: { t: 38, r: 24, b: 46, l: 205 },
      xaxis: { title: "Total Holdout Financial Cost (USD)", gridcolor: "#efece4" },
      shapes: [{ type: "line", x0: DATA.eda.test_total_fraud_usd, x1: DATA.eda.test_total_fraud_usd, y0: -0.5, y1: 11.5, line: { color: "#9f2b23", width: 1.8, dash: "dash" } }],
      annotations: [{ x: DATA.eda.test_total_fraud_usd, y: 11.3, text: `No-model exposure ($${Math.round(DATA.eda.test_total_fraud_usd).toLocaleString()})`, showarrow: false, xanchor: "right", font: { color: "#9f2b23", size: 11 } }],
      legend: { orientation: "h", y: 1.11 },
      font: FONT, paper_bgcolor: "#ffffff", plot_bgcolor: "#ffffff"
    }, PLOT_CFG);
  }

  document.getElementById("fig-grid").innerHTML = FIGURES.map(([file, cap]) => `
    <figure class="fig-tile" style="margin:0;" onclick="openLightbox('charts/${file}')">
      <img src="charts/${file}" loading="lazy" alt="${cap}" />
      <figcaption>${cap}</figcaption>
    </figure>
  `).join("");
}

function openLightbox(src) {
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox").classList.add("open");
}

/* Lightweight clean Markdown-to-HTML formatter for algorithms/*.md */
function renderMarkdown(md) {
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const blocks = md.split(/```(\w*)\n([\s\S]*?)```/g);
  let out = "";
  for (let i = 0; i < blocks.length; i++) {
    if (i % 3 === 0) {
      const lines = blocks[i].split("\n");
      let inList = false;
      for (const raw of lines) {
        const line = raw.trimEnd();
        if (!line.trim()) { if (inList) { out += "</ul>"; inList = false; } continue; }
        if (line.startsWith("### ")) { if (inList) { out += "</ul>"; inList = false; } out += `<h3>${inlineFmt(esc(line.slice(4)))}</h3>`; }
        else if (line.startsWith("## ")) { if (inList) { out += "</ul>"; inList = false; } out += `<h2>${inlineFmt(esc(line.slice(3)))}</h2>`; }
        else if (line.startsWith("# ")) { if (inList) { out += "</ul>"; inList = false; } out += `<h1>${inlineFmt(esc(line.slice(2)))}</h1>`; }
        else if (line.startsWith("> ")) { out += `<blockquote>${inlineFmt(esc(line.slice(2)))}</blockquote>`; }
        else if (line.startsWith("- ")) { if (!inList) { out += "<ul>"; inList = true; } out += `<li>${inlineFmt(esc(line.slice(2)))}</li>`; }
        else if (line === "---") { out += `<hr style="border:none;border-top:1px solid var(--rule);margin:14px 0;" />`; }
        else { if (inList) { out += "</ul>"; inList = false; } out += `<p>${inlineFmt(esc(line))}</p>`; }
      }
      if (inList) out += "</ul>";
    } else if (i % 3 === 2) {
      out += `<pre><code>${esc(blocks[i])}</code></pre>`;
    }
  }
  return out;
}
function inlineFmt(s) {
  return s
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}

function selectDoc(name, btn) {
  document.querySelectorAll(".doc-nav-btn").forEach(b => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  document.getElementById("doc-prose").innerHTML = renderMarkdown(DATA.alg_docs[name] || "");
}

fetch("site_data.json").then(r => r.json()).then(d => {
  DATA = d;
  const best = d.basic_30[0];
  const bestDr = d.advanced_dr[0];
  const bestCost = d.basic_30.slice().sort((a, b) => a.Opt_Total_Cost_USD - b.Opt_Total_Cost_USD)[0];
  const savingsPct = (1 - bestCost.Opt_Total_Cost_USD / d.eda.test_total_fraud_usd) * 100;

  document.getElementById("ledger-strip").innerHTML = `
    <div class="ledger-cell">
      <span class="ledger-lbl">Champion 30D PR-AUC</span>
      <span class="ledger-num pine">${best.PR_AUC.toFixed(4)}</span>
      <span class="ledger-meta">${best.Variation} · Opt F1 ${best.Best_F1.toFixed(4)}</span>
    </div>
    <div class="ledger-cell">
      <span class="ledger-lbl">Holdout Loss Reduced</span>
      <span class="ledger-num">${savingsPct.toFixed(1)}%</span>
      <span class="ledger-meta">$${Math.round(bestCost.Opt_Total_Cost_USD).toLocaleString()} vs $${Math.round(d.eda.test_total_fraud_usd).toLocaleString()} exposure</span>
    </div>
    <div class="ledger-cell">
      <span class="ledger-lbl">Deduplicated Corpus</span>
      <span class="ledger-num">${d.eda.dedup_rows.toLocaleString()}</span>
      <span class="ledger-meta">${d.eda.dedup_fraud} frauds (${d.eda.dedup_fraud_pct}%) · ${d.eda.duplicates_removed.toLocaleString()} dups removed</span>
    </div>
    <div class="ledger-cell">
      <span class="ledger-lbl">Top Compressed Pipeline</span>
      <span class="ledger-num">${bestDr.PR_AUC.toFixed(4)}</span>
      <span class="ledger-meta">${bestDr.Pipeline} (${bestDr.Dimensions}D)</span>
    </div>
  `;

  // Workbench presets & inputs
  document.getElementById("preset-stack").innerHTML = d.samples.map((s, i) => `
    <button class="preset-btn ${i === 0 ? 'active' : ''}" onclick="selectPreset(${i})">
      <span>${s.label}</span>
      <span class="${s.true_class === 1 ? 'tag-fraud' : 'tag-legit'}">${s.true_class === 1 ? 'Fraud' : 'Legit'}</span>
    </button>
  `).join("");

  document.getElementById("feat-list").innerHTML = EDIT_FEATS.map(k => `
    <div class="feat-item">
      <label for="in_${k}"><span>${k}</span><span>${k === 'Amount' ? 'USD' : k === 'Time' ? 'sec' : 'PC'}</span></label>
      <input type="number" step="${k === 'Amount' || k === 'Time' ? '1' : '0.05'}" id="in_${k}" onchange="runScoring()" />
    </div>
  `).join("");

  document.getElementById("thresh-slider").oninput = e => {
    document.getElementById("thresh-readout").textContent = Number(e.target.value).toFixed(2);
    runScoring();
  };
  selectPreset(0);

  // Mini top 5
  const top5 = d.basic_30.slice(0, 5);
  document.getElementById("mini-top5").innerHTML = `<thead><tr><th>Model Variation</th><th>Regime</th><th class="num">PR-AUC</th><th class="num">Opt F1</th><th class="num">Cutoff</th><th class="num">Holdout Cost</th></tr></thead><tbody>` +
    top5.map((r, i) => `<tr class="${i === 0 ? 'top-row' : ''}"><td><strong>${r.Variation}</strong></td><td><span class="regime-pill ${r.Sampling}">${r.Sampling}</span></td><td class="num"><strong>${r.PR_AUC.toFixed(4)}</strong></td><td class="num">${r.Best_F1.toFixed(4)}</td><td class="num">${r.Optimal_Threshold.toFixed(3)}</td><td class="num">$${Math.round(r.Opt_Total_Cost_USD).toLocaleString()}</td></tr>`).join("") +
    "</tbody>";

  renderBasicTable();
  renderBasicCharts();
  renderDRSection();
  renderEconomics();

  const docNames = Object.keys(d.alg_docs);
  document.getElementById("doc-nav").innerHTML = docNames.map((name, i) =>
    `<button class="doc-nav-btn ${i === 0 ? 'active' : ''}" onclick="selectDoc('${name}', this)">${name}</button>`
  ).join("");
  selectDoc(docNames[0]);
});
</script>
</body>
</html>
"""
    (DOCS_DIR / "index.html").write_text(index_html, encoding="utf-8")

    # Matching warm editorial @gradio/lite companion page
    weights_json = json.dumps(client_model)
    samples_json = json.dumps(samples)
    gradio_lite_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Gradio Lite — Credit Card Anomaly Detection (G140A004)</title>
  <link href="https://fonts.googleapis.com/css2?family=Newsreader:wght@500&family=Plus+Jakarta+Sans:wght@500;600&family=JetBrains+Mono:wght@500&display=swap" rel="stylesheet" />
  <script type="module" crossorigin src="https://cdn.jsdelivr.net/npm/@gradio/lite/dist/lite.js"></script>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@gradio/lite/dist/lite.css" />
  <style>
    body {{ margin: 0; color-scheme: light; background: #f7f5f0; color: #111110; font-family: "Plus Jakarta Sans", -apple-system, sans-serif; }}
    .bar {{ background: #ffffff; border-bottom: 1px solid #c4bdb0; padding: 14px 26px; display: flex; justify-content: space-between; align-items: center; }}
    .bar-title {{ font-family: "Newsreader", Georgia, serif; font-size: 20px; font-weight: 500; color: #111110; }}
    .bar a {{ font-family: "JetBrains Mono", monospace; font-size: 12px; color: #164436; text-decoration: none; border: 1px solid #164436; padding: 6px 11px; border-radius: 5px; font-weight: 600; }}
    .bar a:hover {{ background: #164436; color: #ffffff; }}
    gradio-lite, .gradio-container, .dark {{
      color-scheme: light !important;
      --body-background-fill: #f7f5f0 !important;
      --body-text-color: #111110 !important;
      --background-fill-primary: #ffffff !important;
      --block-background-fill: #ffffff !important;
      --block-label-text-color: #111110 !important;
      --input-background-fill: #ffffff !important;
      --input-text-color: #111110 !important;
    }}
  </style>
</head>
<body>
  <div class="bar">
    <span class="bar-title">Credit Card Anomaly Detection · Gradio Lite</span>
    <a href="index.html">Back to Risk Workbench</a>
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
    verdict = "Decline / Step-Up Challenge" if prob >= threshold else "Approve Transaction"
    tier = "Critical" if prob >= 0.85 else ("High" if prob >= 0.50 else ("Moderate" if prob >= 0.15 else "Low"))
    return f"### {{verdict}}\\n**Fraud Probability:** `{{prob*100:.2f}}%` · **Risk Tier:** `{{tier}}` · **Cutoff:** `{{threshold:.2f}}`"

def load_p(label):
    f = SAMPLE_MAP[label]["features"]
    return f["Amount"], f["V17"], f["V14"], f["V12"], f["V10"], f["V11"], f["V4"]

d0 = SAMPLES[0]["features"]
with gr.Blocks(title="Credit Card Anomaly Detection — Gradio Lite") as demo:
    gr.Markdown("## Interactive Browser Scoring (Gradio Lite WebAssembly)")
    preset = gr.Dropdown(list(SAMPLE_MAP.keys()), value=SAMPLES[0]["label"], label="Holdout Case Preset")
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
    print(f"Built editorial Fintech Risk-Desk static site in {DOCS_DIR}")


if __name__ == "__main__":
    build_static_site()
