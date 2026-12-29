"""Generate a comprehensive, Version-2-only Technical Word Report (.docx) aligned section-by-section with the 37-slide PPT."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.data_utils import CHARTS_DIR, PROJECT_ROOT, RESULTS_DIR

REPORTS_DIR = PROJECT_ROOT / "reports"

HEX_INK = "161513"
HEX_PINE = "164436"
HEX_OXBLOOD = "8E1F18"
HEX_STONE = "ECE8DF"
HEX_PAPER = "F8F6F1"
HEX_PINE_BG = "EAF3EF"
HEX_OXBLOOD_BG = "FBEFED"
HEX_BORDER = "CFC8BC"

RGB_INK = RGBColor(22, 21, 19)
RGB_INK2 = RGBColor(58, 54, 49)
RGB_MUTED = RGBColor(107, 100, 91)
RGB_PINE = RGBColor(22, 68, 54)
RGB_OXBLOOD = RGBColor(142, 31, 24)


def set_cell_shading(cell, fill_hex: str):
    cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=52, bottom=52, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_fin_borders(table):
    table._tbl.tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{HEX_INK}"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="{HEX_INK}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    ))


def add_callout(doc: Document, title: str, body: str, fill_hex=HEX_PINE_BG, accent_hex=HEX_PINE):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=105, bottom=105, left=155, right=140)
    cell._tc.get_or_add_tcPr().append(parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    ))
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.18
    r1 = p.add_run(title + "\n")
    r1.bold = True
    r1.font.name = "Georgia"
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = RGB_INK
    r2 = p.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(9.8)
    r2.font.color.rgb = RGB_INK2
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def add_fin_table(doc: Document, headers: List[str], rows: List[List[str]], highlight_rows=None, font_size: float = 8.2):
    highlight_rows = set(highlight_rows or [])
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_fin_borders(tbl)

    def _is_num(c_idx):
        if c_idx <= 1:
            return False
        sample = [str(r[c_idx]).strip() for r in rows[:6] if len(r) > c_idx]
        hits = sum(1 for v in sample if v and (v[0].isdigit() or v[0] in "$+-−<" or v in ("PASS", "Present", "Installed")))
        return hits >= max(1, len(sample) // 2 + 1)

    col_num = [_is_num(c) for c in range(len(headers))]

    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for c, h in enumerate(headers):
        cell = hdr_row.cells[c]
        set_cell_shading(cell, HEX_STONE)
        set_cell_margins(cell, top=60, bottom=60, left=68, right=68)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if col_num[c] else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Consolas"
        r.font.size = Pt(font_size - 0.3)
        r.font.color.rgb = RGB_INK

    for r_i, row in enumerate(rows, start=1):
        is_hi = r_i in highlight_rows
        fill = HEX_PINE_BG if is_hi else ("FFFFFF" if r_i % 2 == 1 else HEX_PAPER)
        tr = tbl.rows[r_i]
        for c, val in enumerate(row):
            cell = tr.cells[c]
            set_cell_shading(cell, fill)
            set_cell_margins(cell, top=42, bottom=42, left=68, right=68)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if col_num[c] else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            sval = str(val)
            r = p.add_run(sval)
            r.font.name = "Consolas" if col_num[c] else "Calibri"
            r.font.size = Pt(font_size)
            r.bold = is_hi and c in (0, 1, 2, 3)
            if col_num[c] and sval.startswith("+"):
                r.font.color.rgb = RGB_PINE
            elif col_num[c] and (sval.startswith("-") or sval.startswith("−")):
                r.font.color.rgb = RGB_OXBLOOD
            else:
                r.font.color.rgb = RGB_INK
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def add_figure(doc: Document, chart_name: str, caption: str, width_in: float = 6.35):
    p_path = CHARTS_DIR / chart_name
    if not p_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(p_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(9)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(8.9)
    r.font.color.rgb = RGB_MUTED


def add_h1(doc: Document, num: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="4" w:color="{HEX_PINE}"/></w:pBdr>')
    )
    rn = p.add_run(f"{num}  ")
    rn.bold = True
    rn.font.name = "Georgia"
    rn.font.size = Pt(14.5)
    rn.font.color.rgb = RGB_OXBLOOD
    rt = p.add_run(title)
    rt.bold = True
    rt.font.name = "Georgia"
    rt.font.size = Pt(14.5)
    rt.font.color.rgb = RGB_INK


def add_h2(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Georgia"
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGB_PINE


def add_p(doc: Document, text: str, bold_prefix: str = ""):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        rp = p.add_run(bold_prefix + " ")
        rp.bold = True
        rp.font.name = "Calibri"
        rp.font.size = Pt(10.1)
        rp.font.color.rgb = RGB_INK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.1)
    r.font.color.rgb = RGB_INK2
    return p


def add_bullet(doc: Document, prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.16
    rp = p.add_run(prefix + " ")
    rp.bold = True
    rp.font.name = "Calibri"
    rp.font.size = Pt(9.9)
    rp.font.color.rgb = RGB_INK
    rt = p.add_run(text)
    rt.font.name = "Calibri"
    rt.font.size = Pt(9.9)
    rt.font.color.rgb = RGB_INK2


def add_code_block(doc: Document, code_text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, HEX_INK)
    set_cell_margins(cell, top=85, bottom=85, left=125, right=115)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(code_text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.5)
    r.font.color.rgb = RGBColor(236, 232, 223)
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def _family_table(doc: Document, df_b: pd.DataFrame, algs: List[str]):
    sub = df_b[df_b["Algorithm"].isin(algs)].copy()
    sub["_o"] = sub["Sampling"].map({"Original": 0, "SMOTE": 1, "ADASYN": 2})
    sub = sub.sort_values(["Algorithm", "_o"]).reset_index(drop=True)
    best_pr = sub["PR_AUC"].max()
    hi = {i + 1 for i, (_, r) in enumerate(sub.iterrows()) if r["PR_AUC"] == best_pr}
    rows = [
        [r["Algorithm"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
         f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Optimal_Threshold']:.3f}",
         f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
         f"{int(r['TP'])}/{int(r['FP']):,}/{int(r['FN'])}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
        for _, r in sub.iterrows()
    ]
    add_fin_table(
        doc,
        ["Algorithm", "Regime", "PR-AUC", "ROC", "F1(0.5)", "Opt-F1", "τ*", "Prec", "Rec", "TP/FP/FN", "Opt Cost", "Train"],
        rows, highlight_rows=hi, font_size=7.4,
    )


def generate_docx_report():
    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    dr_meta = json.loads((RESULTS_DIR / "dr_metadata.json").read_text(encoding="utf-8"))

    best_row = df_b.iloc[0]
    best_cost_row = df_b.sort_values("Opt_Total_Cost_USD").iloc[0]
    best_dr = df_adv.iloc[0]
    reg_mean = df_b.groupby("Sampling")[["PR_AUC", "ROC_AUC", "F1", "Best_F1", "Precision", "Recall", "Opt_Total_Cost_USD"]].mean()
    savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0
    dollars_saved = eda["test_total_fraud_usd"] - best_cost_row["Opt_Total_Cost_USD"]
    top4 = df_adv["Algorithm"].unique().tolist()

    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.78)
        section.bottom_margin = Inches(0.78)
        section.left_margin = Inches(0.78)
        section.right_margin = Inches(0.78)
        section.different_first_page_header_footer = True

        hp = section.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("G140A004_CreditCardAnomalyDetection_122926_AGY  ·  Technical Project Report")
        hr.font.name = "Consolas"
        hr.font.size = Pt(8.0)
        hr.font.color.rgb = RGB_MUTED

        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Credit Card Anomaly Detection — 30 Resampling Variations, PCA / Parametric t-SNE / UMAP & Production Stack")
        fr.font.name = "Calibri"
        fr.font.size = Pt(8.2)
        fr.font.color.rgb = RGB_MUTED

    # ---------------- COVER PAGE ----------------
    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_before = Pt(28)
    r_tag = p_tag.add_run("TECHNICAL PROJECT RESULTS REPORT  ·  DECEMBER 29, 2026")
    r_tag.bold = True
    r_tag.font.name = "Consolas"
    r_tag.font.size = Pt(10)
    r_tag.font.color.rgb = RGB_OXBLOOD

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(6)
    p_title.paragraph_format.space_after = Pt(10)
    p_title._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="16" w:space="8" w:color="{HEX_INK}"/></w:pBdr>')
    )
    r_title = p_title.add_run("Credit Card Anomaly Detection:\nEmpirical Analysis of 30 Resampling Variations,\nManifold Dimensionality Reduction & Production Serving")
    r_title.bold = True
    r_title.font.name = "Georgia"
    r_title.font.size = Pt(22.5)
    r_title.font.color.rgb = RGB_INK

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(6)
    p_sub.paragraph_format.space_after = Pt(16)
    r_sub = p_sub.add_run(
        "Detailed companion technical monograph aligned section-by-section with the 37-slide project presentation. "
        "Documents dataset auditing, leakage-free SMOTE/ADASYN resampling across 10 supervised algorithms (30 variations), "
        "PCA / Parametric t-SNE / UMAP compression paired with the Top 4 algorithms (24 pipelines), holdout banking cost "
        "simulation, and production deployment across Gradio, FastAPI, and GitHub Pages."
    )
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(11.0)
    r_sub.font.color.rgb = RGB_INK2

    add_fin_table(
        doc,
        headers=["Project Specification", "Verified Result / Deliverable"],
        rows=[
            ["Deployment Identifier", "G140A004_CreditCardAnomalyDetection_122926_AGY"],
            ["Live Website (GitHub Pages)", "https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/"],
            ["Interactive CSV Scorer URL", "https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/gradio-lite.html"],
            ["Google Drive Backup Folder", "CreditCardAnomalyDetection_G140A004"],
            ["Dataset & Deduplication", f"creditcard.csv ({eda['raw_rows']:,} raw → {eda['dedup_rows']:,} unique; {eda['duplicates_removed']:,} dups removed)"],
            ["Holdout Evaluation Split", f"Stratified 80/20: {eda['train_rows']:,} train (378 frauds) / {eda['test_rows']:,} holdout (95 frauds; ${eda['test_total_fraud_usd']:,.2f})"],
            ["Total Pipelines Evaluated", "54 Verified Models (30 Basic Resampling + 24 Advanced DR)"],
            ["Champion 30D Model", f"{best_row['Variation']} — PR-AUC {best_row['PR_AUC']:.4f}, ROC-AUC {best_row['ROC_AUC']:.4f}, Opt-F1 {best_row['Best_F1']:.4f}"],
            ["Holdout Economic Savings", f"${dollars_saved:,.2f} saved ({savings_pct:.1f}% reduction: ${best_cost_row['Opt_Total_Cost_USD']:,.2f} vs ${eda['test_total_fraud_usd']:,.2f})"],
            ["Top Compressed DR Pipeline", f"{best_dr['Pipeline']} — PR-AUC {best_dr['PR_AUC']:.4f} (Δ {best_dr['Delta_PR_AUC']:+.4f} vs 30D)"],
            ["Best 2D Manifold Pipeline", "UMAP-2D + Extra Trees — PR-AUC 0.6377 (22.4× higher than linear PCA-2D at 0.0284)"],
            ["Verified FastAPI Latency", "4.61 – 5.25 ms per transaction (<11% of 50 ms payment authorization SLA)"],
        ],
        highlight_rows={8, 9},
        font_size=9.0,
    )

    doc.add_page_break()

    # ---------------- SECTION 1: EXECUTIVE SUMMARY & PIPELINE ARCHITECTURE ----------------
    add_h1(doc, "1.", "Executive Summary & Leakage-Free Pipeline Architecture")
    add_p(
        doc,
        f"This report details the complete experimental design, empirical findings, and production serving architecture "
        f"for our Credit Card Anomaly Detection project built on creditcard.csv. Detecting fraudulent card payments at "
        f"{eda['dedup_fraud_pct']}% prevalence ({eda['imbalance_ratio']:.1f} : 1 imbalance) creates severe pitfalls for standard "
        f"machine learning workflows: accuracy is trivially 99.83% for a constant predictor, duplicate rows silently leak fraud "
        f"signatures across train/test splits, and 1:1 synthetic oversampling introduces a +6.39 log-odds Bayes prior shift that "
        f"devastates default-0.50 precision unless decision thresholds are explicitly calibrated."
    )
    add_callout(
        doc,
        "Core Empirical Verdict (54 Verified Pipelines)",
        f"1) Champion Model: {best_row['Variation']} ranked #1 across all 30 basic variations (PR-AUC = {best_row['PR_AUC']:.4f}, ROC-AUC = {best_row['ROC_AUC']:.4f}, Opt-F1 = {best_row['Best_F1']:.4f}, Precision = 95.9%), flagging only 3 false alarms among 56,651 legitimate holdout transactions and slashing total holdout economic loss by {savings_pct:.1f}% (${best_cost_row['Opt_Total_Cost_USD']:,.2f} vs ${eda['test_total_fraud_usd']:,.2f}).\n"
        f"2) Resampling Regime Dynamics: SMOTE lifted randomized bagging ensembles (Extra Trees 0.8085 → 0.8121; Random Forest 0.7941 → 0.8114) and rescued default leaf-wise LightGBM (+0.424 PR-AUC under ADASYN), while threshold calibration recovered +0.239 mean F1 (SMOTE) and +0.322 mean F1 (ADASYN).\n"
        f"3) Dimensionality Reduction Geometry: Because V1–V28 are pre-orthogonalized PCA components, linear PCA-2D collapsed (0.0284 PR-AUC), whereas UMAP-2D (0.6377, 22.4× higher) and leakage-free Parametric t-SNE-2D (0.4885, MLP encoder R² = 0.9688) revealed vivid fraud islands ideal for visual triage.",
    )

    add_h2(doc, "1.1 Five-Stage Anti-Leakage Experimental Protocol")
    add_bullet(doc, "Stage 1 — Pre-Split Deduplication:", f"Removed all {eda['duplicates_removed']:,} exact duplicate rows (including {eda['duplicate_fraud_rows']} duplicated fraud transactions) from {eda['raw_rows']:,} raw records, producing {eda['dedup_rows']:,} unique transactions so identical vectors never straddle train and test splits.")
    add_bullet(doc, "Stage 2 — Stratified 80 / 20 Holdout Split:", f"Partitioned with random_state=42 into {eda['train_rows']:,} training rows (378 frauds, 0.1665%) and {eda['test_rows']:,} unseen holdout rows (95 frauds, 0.1674%, totaling ${eda['test_total_fraud_usd']:,.2f} exposure).")
    add_bullet(doc, "Stage 3 — Train-Only Robust Scaling:", "Fitted RobustScaler (median & IQR) strictly on training Time and Amount to prevent $25,691 legitimate outliers from compressing low-dollar fraud resolution; transformed test rows verbatim.")
    add_bullet(doc, "Stage 4 — Train-Only Resampling & Manifold Fitting:", "Applied SMOTE (453,204 rows) and ADASYN (453,169 rows) strictly inside X_train. Fitted PCA, Parametric t-SNE (8,378-row training anchor + MLP encoder), and UMAP (12,378-row anchor) exclusively on training splits.")
    add_bullet(doc, "Stage 5 — Multi-Metric & Financial Holdout Audit:", "Evaluated all 54 models on the untouched holdout set using PR-AUC, ROC-AUC, Default F1 (0.50), Calibrated Optimal F1, Precision, Recall, Specificity, MCC, Brier Score, exact TN/FP/FN/TP counts, training/inference latency, and real USD financial loss.")

    # ---------------- SECTION 2: DATASET AUDIT & EDA ----------------
    add_h1(doc, "2.", "Dataset Integrity Audit & Exploratory Data Analysis")
    add_p(
        doc,
        f"Features V1–V28 in creditcard.csv are anonymized principal components from an upstream PCA performed by the dataset publisher, "
        f"leaving only Time (elapsed seconds across a 48.0-hour window) and Amount (transaction value) in raw physical units. "
        f"The corpus contains zero missing values across all 31 columns."
    )
    add_fin_table(
        doc,
        headers=["Class", "Unique Count", "Share (%)", "Median Amount", "Mean Amount", "Max Amount", "Holdout Exposure"],
        rows=[
            ["Legitimate (0)", f"{eda['dedup_legit']:,}", "99.833%", f"${eda['amount_legit_median']:.2f}", f"${eda['amount_legit_mean']:.2f}", "$25,691.16", "56,651 txns"],
            ["Fraudulent (1)", f"{eda['dedup_fraud']:,}", "0.167%", f"${eda['amount_fraud_median']:.2f}", f"${eda['amount_fraud_mean']:.2f}", f"${eda['amount_fraud_max']:,.2f}", f"95 txns (${eda['test_total_fraud_usd']:,.2f})"],
        ],
        highlight_rows={2},
        font_size=8.6,
    )
    add_p(
        doc,
        "Three domain patterns govern model behavior on this dataset: "
        "(1) Bimodal fraud amounts reflect automated $1–$10 card-testing probes (pulling fraud median down to $9.82 vs. $22.00 legitimate) paired with larger cash-out attempts up to $2,125.87 (pulling fraud mean 40% higher to $123.87). "
        "(2) Strongest linear correlations concentrate in mid-index components V17 (−0.3135), V14 (−0.2934), V12 (−0.2507), V10 (−0.2070), V16 (−0.1872), and V11 (+0.1491), while over half of all predictors have |r| < 0.04 linearly. "
        "(3) Hourly fraud prevalence surges >8× above baseline (>1.4% vs. 0.167%) during overnight European hours (01:00–05:00) when legitimate traffic drops below 1,500 txns/hr while automated fraud persists."
    )
    add_figure(doc, "01_eda_class_imbalance_amount.png", "Figure 1: Extreme 599:1 class imbalance and bimodal log(1+Amount) density curves by class.")
    add_figure(doc, "02_eda_feature_correlations.png", "Figure 2: Feature-target Pearson correlations across all 30 numerical predictors.")
    add_figure(doc, "03_eda_time_fraud_pattern.png", "Figure 3: 48-hour circadian transaction volume versus hourly fraud rate spikes.")

    # ---------------- SECTION 3: RESAMPLING THEORY, CALIBRATION & ENVIRONMENT ----------------
    add_h1(doc, "3.", "Resampling Mechanics, Threshold Calibration & Environment Audit")
    add_h2(doc, "3.1 SMOTE vs. ADASYN & The Bayes Prior-Shift Equation")
    add_p(
        doc,
        "Both SMOTE and ADASYN oversample the 378 training fraud examples to ~226,602 examples (1:1 class balance). "
        "SMOTE draws uniform linear interpolations x_syn = x_i + λ(x_nn − x_i) with λ ~ U(0,1) across k=5 minority neighbors. "
        "ADASYN allocates synthetic volume g_i ∝ Δ_i / K proportionally to each minority sample's local majority-neighbor ratio, concentrating samples along ambiguous boundaries. "
        "Under Bayes' theorem, shifting the training prior from π_orig = 0.001665 to π_bal = 0.50 adds Δ_logit = ln((0.50/0.50) / (0.001665/0.998335)) = +6.396 to predicted log-odds. "
        "Consequently, a raw probability of 0.50 from a SMOTE/ADASYN classifier corresponds to a true real-world fraud probability of only ~0.17%, causing severe false-positive floods until decision thresholds are recalibrated."
    )
    reg_rows = [
        [reg,
         "226,980 (0.17%)" if reg == "Original" else ("453,204 (50.0%)" if reg == "SMOTE" else "453,169 (50.0%)"),
         f"{reg_mean.loc[reg,'PR_AUC']:.4f}", f"{reg_mean.loc[reg,'F1']:.4f}", f"{reg_mean.loc[reg,'Best_F1']:.4f}",
         f"{reg_mean.loc[reg,'Precision']:.3f}", f"{reg_mean.loc[reg,'Recall']:.3f}", f"${reg_mean.loc[reg,'Opt_Total_Cost_USD']:,.0f}"]
        for reg in ["Original", "SMOTE", "ADASYN"]
    ]
    add_fin_table(
        doc,
        ["Regime", "Train Rows (Fraud %)", "Mean PR-AUC", "Mean F1(0.5)", "Mean Opt-F1", "Mean Prec", "Mean Rec", "Mean Opt Cost"],
        reg_rows, highlight_rows={1}, font_size=8.4,
    )
    add_figure(doc, "18_v2_regime_summary_bars.png", "Figure 4: 10-algorithm regime averages contrasting Original, SMOTE, and ADASYN on PR-AUC, F1 calibration recovery, and Precision–Recall shift.")
    add_figure(doc, "25_v2_threshold_shift_map.png", "Figure 5: Calibrated optimal-F1 probability thresholds (τ*) shifting from ~0.40 on Original data toward 0.85–0.99 under SMOTE and ADASYN.")

    add_h2(doc, "3.2 Environment & 25-Package Verification Audit")
    add_p(
        doc,
        "Running scripts/check_env.py on Python 3.11.0 (Windows 64-bit, 8 logical CPU cores, 17.1 GB RAM, NVIDIA GPU with CUDA 11.8) verified 20 pre-installed libraries "
        "(scikit-learn 1.8.0, imbalanced-learn 0.14.2, xgboost 3.1.3, lightgbm 4.7.0, catboost 1.2.10, plotly 6.5.1, python-pptx 1.0.2, python-docx 1.2.0, Google API SDK) "
        "and installed the 5 missing packages: umap-learn 0.6.1, gradio 6.34.0, fastapi 0.170.1, uvicorn 0.58.0, and python-multipart 0.0.37. "
        "Total compute wall-clock time was 20m 15s for all 30 basic variations and 8m 33s for all 24 advanced DR pipelines."
    )

    # ---------------- SECTION 4: 30 BASIC ALGORITHM VARIATIONS ----------------
    add_h1(doc, "4.", "30 Basic Algorithm Variations: Complete Leaderboard & Curves")
    add_p(
        doc,
        "All 10 algorithms were trained under Original, SMOTE, and ADASYN regimes (30 models total) and scored on the untouched 56,746-row holdout test set. "
        "Table below presents the complete 30-row leaderboard ranked by PR-AUC (Primary Metric), including exact TP / FP / FN counts and calibrated holdout dollar cost."
    )
    t_rows = [
        [str(i + 1), r["Variation"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
         f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
         f"{int(r['TP'])}/{int(r['FP']):,}/{int(r['FN'])}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
        for i, (_, r) in enumerate(df_b.iterrows())
    ]
    add_fin_table(
        doc,
        ["#", "Model Variation", "Regime", "PR-AUC", "ROC", "F1(0.5)", "Opt-F1", "Prec", "Rec", "TP/FP/FN", "Opt Cost", "Train"],
        t_rows, highlight_rows={1, 2, 3, 4, 5}, font_size=7.2,
    )
    add_figure(doc, "04_basic30_prauc_heatmap.png", "Figure 6: Complete 10 × 3 PR-AUC matrix across all 30 basic algorithm variations.")
    add_figure(doc, "05_basic30_f1_vs_bestf1_heatmap.png", "Figure 7: Default-cutoff (0.50) F1 versus threshold-calibrated Optimal F1 across all 30 variations.")
    add_figure(doc, "06_basic30_precision_recall_shift.png", "Figure 8: Precision–Recall operating trajectories from Original to SMOTE (solid) and ADASYN (dashed).")
    add_figure(doc, "08_basic30_roc_pr_curves.png", "Figure 9: ROC and Precision–Recall curves for the best variation of each of the Top 6 distinct algorithms.")
    add_figure(doc, "09_basic30_confusion_matrices.png", "Figure 10: Raw holdout confusion matrices for XGBoost (#1) and CatBoost (#2) across all 3 sampling regimes.")

    # ---------------- SECTION 5: PER-FAMILY DEEP-DIVE ANALYSIS ----------------
    add_h1(doc, "5.", "Per-Family Empirical Deep Dives (All 10 Algorithms)")

    add_h2(doc, "5.1 XGBoost (#1 Overall Champion)")
    _family_table(doc, df_b, ["XGBoost"])
    add_p(
        doc,
        "XGBoost with L2-regularized histogram depth-wise trees (n_estimators=200, max_depth=6, lr=0.08) leads the entire 54-pipeline study on Original data "
        "(PR-AUC 0.8305, ROC-AUC 0.9777, Optimal F1 0.8538 at τ* = 0.455). At default cutoff 0.50 it catches 71 of 95 frauds with only 3 false alarms across 56,651 legitimate rows (0.005% FPR), "
        "minimizing total holdout economic loss to $3,822.56 (74.1% below the $14,766.31 no-model exposure) in just 6.2s training time."
    )
    add_figure(doc, "19_v2_xgboost_scorecard.png", "Figure 11: XGBoost multi-metric performance and calibrated holdout cost across Original, SMOTE, and ADASYN.")

    add_h2(doc, "5.2 CatBoost (#2 Overall) & Multi-Layer Perceptron (#3 Overall)")
    _family_table(doc, df_b, ["CatBoost", "MLP Neural Net"])
    add_p(
        doc,
        "CatBoost's oblivious symmetric trees act as powerful implicit regularizers: CatBoost (Original) reaches 0.8248 PR-AUC and ties for the highest default F1 (0.8452) with only 2 false positives. "
        "Under ADASYN, CatBoost outperforms every other algorithm (0.7994 PR-AUC, $3,879 calibrated cost — second-lowest cost of all 30 models). "
        "Meanwhile, our StandardScaler + 2-layer (64→32) ReLU MLP Neural Network reaches #3 overall on Original data (0.8199 PR-AUC, 94.3% precision, 4 FP in 8.2s), providing smooth diagonal-hyperplane diversity."
    )
    add_figure(doc, "20_v2_catboost_mlp_scorecard.png", "Figure 12: CatBoost and MLP Neural Network PR-AUC and default false-positive comparison across regimes.")

    add_h2(doc, "5.3 Bagging Ensembles: Extra Trees & Random Forest")
    _family_table(doc, df_b, ["Extra Trees", "Random Forest"])
    add_p(
        doc,
        "Bagging ensembles are the only model family where SMOTE consistently increases PR-AUC (Extra Trees: 0.8085 → 0.8121; Random Forest: 0.7941 → 0.8114) while lifting Recall to 79–80%. "
        "Because parallel randomized trees average out synthetic interpolation noise instead of sequentially chasing residuals, they retain >82% precision even at default 0.50. "
        "Extra Trees strictly dominates Random Forest across all 3 regimes on PR-AUC while training 3.7× to 7.1× faster (7.7s vs. 54.7s on Original), and achieves the highest precision of all 30 models on Original data (98.6% — just 1 false positive!)."
    )
    add_figure(doc, "21_v2_bagging_smote_lift.png", "Figure 13: SMOTE PR-AUC lift and training speedup advantage of Extra Trees over Random Forest.")

    add_h2(doc, "5.4 LightGBM Leaf-Wise Instability Case Study")
    _family_table(doc, df_b, ["LightGBM"])
    add_p(
        doc,
        "Without explicit class weighting or heavy L2 leaf penalties, LightGBM's greedy leaf-wise best-first growth suffered gradient instability on the 599:1 Original distribution "
        "(PR-AUC 0.3317, 228 FP, Rank #27). Balancing class gradients via SMOTE (PR-AUC 0.7499, Opt-F1 0.8324) and ADASYN (PR-AUC 0.7556, Opt-F1 0.8256, Cost $4,154) completely rescued convergence (+0.424 PR-AUC gain in 7.3s). "
        "This demonstrates empirically that default GBDT libraries are not interchangeable under extreme imbalance."
    )
    add_figure(doc, "22_v2_lightgbm_rescue_story.png", "Figure 14: LightGBM PR-AUC and calibrated F1 recovery when balanced via SMOTE and ADASYN.")

    add_h2(doc, "5.5 AdaBoost & Decision Tree (CART)")
    _family_table(doc, df_b, ["AdaBoost", "Decision Tree"])
    add_p(
        doc,
        "AdaBoost (ADASYN) achieves the highest Recall of all 30 models (90.5%, catching 86 of 95 unseen frauds), yet exponential reweighting of borderline synthetic noise causes 3,663 false positives at default 0.50 ($38,739 uncalibrated cost) — threshold calibration slashes cost by 89% to $4,241. "
        "Single CART trees (max_depth=12) deliver readable rules on Original data (0.7904 F1, 6 FP) but overfit synthetic boundary points heavily on SMOTE (0.3628 PR-AUC) and ADASYN (0.3998)."
    )
    add_figure(doc, "23_v2_adaboost_cart_tradeoff.png", "Figure 15: AdaBoost peak recall vs. default precision collapse and 89% cost reduction via threshold calibration.")

    add_h2(doc, "5.6 Logistic Regression & Gaussian Naive Bayes")
    _family_table(doc, df_b, ["Logistic Regression", "Gaussian Naive Bayes"])
    add_p(
        doc,
        "Logistic Regression trains in 0.9–3.0s and delivers 0.802–0.811 calibrated Optimal F1 across all three regimes (SMOTE calibrated cost: $3,902), making it ideal as a lightweight browser-side and fallback scorer. "
        "Its ADASYN variation provides a textbook prior-shift proof: PR-AUC rises over Original (0.7080 vs. 0.6949), yet default-0.50 F1 plunges to 0.0331 (5,038 FP = $52,132 cost) before calibration restores 0.8090 F1 (+0.776). "
        "Gaussian Naive Bayes illustrates the ROC-AUC illusion: despite ~0.95 ROC-AUC, heavy non-Gaussian fraud tails violate conditional Gaussianity and trigger 1,250–2,400+ false alarms (PR-AUC < 0.062)."
    )
    add_figure(doc, "24_v2_lr_gnb_paradox.png", "Figure 16: Gaussian Naive Bayes ROC-vs-PR paradox and Logistic Regression +0.776 F1 calibration recovery.")

    # ---------------- SECTION 6: INTERPRETABILITY, ECONOMICS & EFFICIENCY ----------------
    add_h1(doc, "6.", "Feature Consensus, Banking Cost ROI & Compute Efficiency")
    add_p(
        doc,
        f"All five tree ensembles independently converge on V14, V17, V12, V10, and V11 as the primary structural fraud drivers, simplifying regulatory explainability and Population Stability Index (PSI) drift tracking. "
        f"Under our explicit holdout financial cost simulation (Missed Fraud Amount + $10 × False Positives), {best_cost_row['Variation']} reduces total 48-hour holdout loss from ${eda['test_total_fraud_usd']:,.2f} to ${best_cost_row['Opt_Total_Cost_USD']:,.2f} "
        f"(${dollars_saved:,.2f} saved, {savings_pct:.1f}% reduction) while training in 6.2s and scoring 1,000 transactions in 1.4 ms."
    )
    add_figure(doc, "12_feature_importance_consensus.png", "Figure 17: Multi-ensemble normalized feature importance consensus across Top 12 predictors.")
    add_figure(doc, "10_basic30_financial_cost.png", "Figure 18: Holdout banking financial cost comparison across Top 12 models vs. $14,766 no-model exposure.")
    add_figure(doc, "11_basic30_speed_vs_prauc.png", "Figure 19: Compute efficiency Pareto frontier: training latency vs. holdout PR-AUC.")

    # ---------------- SECTION 7: ADVANCED DIMENSIONALITY REDUCTION ----------------
    add_h1(doc, "7.", "Advanced Dimensionality Reduction: PCA, Parametric t-SNE & UMAP")
    add_p(
        doc,
        f"The Top 4 distinct algorithms from Section 4 ({', '.join(top4)}) were paired with linear PCA (15D, 10D, 2D), leakage-free Parametric t-SNE (2D), and UMAP (10D, 2D) — 24 pipelines in total. "
        f"Because standard Barnes-Hut t-SNE lacks an out-of-sample .transform() method, we fitted t-SNE strictly on a stratified {dr_meta['tsne_anchor_size']:,}-row training anchor (preserving 100% of training frauds) "
        f"and trained an MLPRegressor out-of-sample encoder (R² = {dr_meta['tsne_encoder_r2']:.4f}) to project full training and unseen test sets without leakage."
    )
    adv_rows = [
        [str(i + 1), r["Pipeline"], r["DR_Method"], f"{int(r['Dimensions'])}D", f"{r['PR_AUC']:.4f}",
         f"{r['Delta_PR_AUC']:+.4f}", f"{r['ROC_AUC']:.4f}", f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}",
         f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
        for i, (_, r) in enumerate(df_adv.iterrows())
    ]
    add_fin_table(
        doc,
        ["#", "DR Pipeline", "Method", "Dims", "PR-AUC", "Δ vs 30D", "ROC", "F1(0.5)", "Opt-F1", "Opt Cost", "Train"],
        adv_rows, highlight_rows={1, 2, 9}, font_size=7.4,
    )
    cum10 = dr_meta["pca_cumulative_variance"][9] * 100
    cum15 = dr_meta["pca_cumulative_variance"][14] * 100
    add_p(
        doc,
        f"Empirical Discovery 1 — Flat PCA Eigenspectrum: Because V1–V28 are already pre-orthogonalized, 10 components explain only {cum10:.1f}% variance and 15 components explain {cum15:.1f}%. "
        f"PCA-10D + CatBoost leads all compressed pipelines (0.7306 PR-AUC, Δ = −0.0941), whereas PCA-2D collapses completely (PR-AUC 0.0016–0.0284, F1 = 0.000). "
        f"Empirical Discovery 2 — 22.4× Non-Linear 2D Breakthrough: At 2 dimensions, UMAP-2D + Extra Trees reaches 0.6377 PR-AUC (Opt-F1 0.7296), beating Parametric t-SNE-2D (0.4885) and exceeding linear PCA-2D by 22.4×. "
        f"Production Recommendation: Retain full 30D features for real-time tree-ensemble authorization scoring, and deploy UMAP-2D / Parametric t-SNE-2D for visual fraud-ring triage and latent drift monitoring."
    )
    add_figure(doc, "13_dr_pca_scree.png", "Figure 20: PCA variance scree plot confirming pre-orthogonalized V1–V28 geometry.")
    add_figure(doc, "14_dr_2d_manifolds.png", "Figure 21: Held-out test set 2D manifolds comparing PCA-2D, Parametric t-SNE-2D (R²=0.97), and UMAP-2D.")
    add_figure(doc, "26_v2_dr_hierarchy_lollipop.png", "Figure 22: Dimensionality compression hierarchy highlighting UMAP-2D's 22.4× gain over PCA-2D.")
    add_figure(doc, "15_dr_performance_comparison.png", "Figure 23: Full 30D baseline vs. PCA, UMAP, and Parametric t-SNE across Top 4 classifiers.")
    add_figure(doc, "16_dr_delta_heatmap.png", "Figure 24: Δ PR-AUC compression trade-off matrix relative to Full 30D features.")

    # ---------------- SECTION 8: SERVING STACK & VERIFIED ENDPOINTS ----------------
    add_h1(doc, "8.", "Production Serving Stack: Gradio Risk Desk, FastAPI & GitHub Pages")
    add_p(
        doc,
        "To guarantee zero training-serving skew, the Top 5 distinct models, the training-fitted RobustScaler, exact 30-column feature schema, and calibrated optimal thresholds "
        "are serialized into models/model_bundle.joblib. Both user-facing services load this single artifact:"
    )
    add_bullet(doc, "Editorial Gradio Risk Desk (app.py):", "5-tab warm-editorial Gradio Blocks web app with forced light-mode contrast immunity, interactive Plotly charts (cross-model consensus, PCA signal profile, 10×3 heatmap, SMOTE dumbbell, ROC/PR/Cost, switchable 2D manifolds), CSV batch scanner, and algorithms/ documentation reader.")
    add_bullet(doc, "Typed FastAPI REST Microservice (api.py):", "Pydantic v2 validated endpoints (GET /health, GET /models, GET /samples, POST /predict, POST /predict/batch, POST /predict/csv) with OpenAPI Swagger UI at /docs. Verified end-to-end via scripts/verify_services.py at 4.61–5.25 ms single-transaction latency (<11% of 50 ms payment SLA).")
    add_bullet(doc, "Live GitHub Pages Static Web App (docs/):", "Deployed live at https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/ with interactive Plotly.js charts, KaTeX-typeset mathematical documentation, and a zero-server client-side interactive scorer & batch CSV scanner at /gradio-lite.html.")

    add_figure(doc, "27_v2_serving_latency_bar.png", "Figure 25: Measured FastAPI endpoint latencies vs. 50 ms real-time payment authorization SLA budget.")
    add_figure(doc, "17_risk_desk_web_ui.png", "Figure 26: Live editorial Fintech Risk-Desk interface deployed on GitHub Pages.", width_in=6.2)

    add_h2(doc, "8.1 Verified Live FastAPI Response (POST /predict — Unseen Holdout Fraud)")
    add_code_block(
        doc,
        '{\n'
        '  "model_used": "XGBoost (Original)",\n'
        '  "threshold_used": 0.45464,\n'
        '  "fraud_probability": 0.999708,\n'
        '  "prediction": 1,\n'
        '  "label": "FRAUD",\n'
        '  "risk_tier": "CRITICAL",\n'
        '  "latency_ms": 5.251\n'
        '}',
    )

    # ---------------- SECTION 9: PRODUCTION GOVERNANCE & DELIVERABLES ----------------
    add_h1(doc, "9.", "Production Operating Policy & Deliverables Manifest")
    add_fin_table(
        doc,
        headers=["Risk Tier", "Probability Band", "Automated Operational Action"],
        rows=[
            ["CRITICAL", "p >= 0.85", "Hard authorization decline + instant cardholder SMS verification"],
            ["HIGH", "0.455 <= p < 0.85", "Trigger step-up 3DS2 / OTP biometric challenge"],
            ["MODERATE", "0.15 <= p < 0.455", "Approve payment + enqueue for async fraud analyst review"],
            ["LOW", "p < 0.15", "Straight-through approve (<6 ms API SLA)"],
        ],
        highlight_rows={1},
        font_size=8.6,
    )
    add_bullet(doc, "Champion-Challenger Serving:", "Run XGBoost (Original) as real-time Champion alongside CatBoost (Original) in shadow mode; run SMOTE-boosted Extra Trees / LightGBM for recall-heavy offline forensic sweeps.")
    add_bullet(doc, "Monthly Threshold Recalibration:", "Re-optimize operating cutoffs monthly against realized chargeback dollar recovery and analyst queue capacity; never deploy SMOTE/ADASYN at an uncalibrated 0.50 threshold.")
    add_bullet(doc, "Continuous Drift Guardrails:", "Track daily PSI on V14, V17, V12, V10, monitor overnight Hour 2–4 fraud velocity spikes, and visualize daily latent shifts on UMAP-2D / Parametric t-SNE-2D maps.")

    out_path = REPORTS_DIR / "G140A004_CreditCardAnomalyDetection_Report.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(str(out_path))
        print(f"Saved detailed Version-2 Word report to {out_path}")
    except PermissionError:
        alt = out_path.with_name(out_path.stem + "_V2.docx")
        doc.save(str(alt))
        print(f"Primary DOCX locked; saved detailed Version-2 Word report to {alt}")


if __name__ == "__main__":
    generate_docx_report()
