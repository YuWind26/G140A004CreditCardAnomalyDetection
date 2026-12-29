"""Generate an editorial-grade Technical Monograph Word Document (.docx) matching the warm stone, deep pine & oxblood design system."""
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

# Cohesive Editorial Monograph Palette (Georgia headings + Calibri body + Consolas tabular data)
HEX_INK = "161513"
HEX_PINE = "164436"
HEX_OXBLOOD = "8E1F18"
HEX_STONE = "EFECE4"
HEX_PAPER = "F8F6F1"
HEX_PINE_BG = "EAF3EF"
HEX_BORDER = "CFC8BC"

RGB_INK = RGBColor(22, 21, 19)
RGB_INK2 = RGBColor(58, 54, 49)
RGB_MUTED = RGBColor(107, 100, 91)
RGB_PINE = RGBColor(22, 68, 54)
RGB_OXBLOOD = RGBColor(142, 31, 24)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=55, bottom=55, left=85, right=85):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_fin_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="{HEX_INK}"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="{HEX_INK}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{HEX_BORDER}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_callout(doc: Document, title: str, body: str, fill_hex=HEX_PINE_BG, accent_hex=HEX_PINE):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=110, bottom=110, left=160, right=140)
    tcPr = cell._tc.get_or_add_tcPr()
    tcPr.append(parse_xml(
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


def add_fin_table(doc: Document, headers: List[str], rows: List[List[str]], highlight_rows=None, font_size: float = 8.4):
    highlight_rows = set(highlight_rows or [])
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_fin_table_borders(tbl)

    def _is_num_col(c_idx):
        if c_idx <= 1:
            return False
        sample = [str(r[c_idx]).strip() for r in rows[:6] if len(r) > c_idx]
        hits = sum(1 for v in sample if v and (v[0].isdigit() or v[0] in "$+-−"))
        return hits >= max(1, len(sample) // 2 + 1)

    col_is_num = [_is_num_col(c) for c in range(len(headers))]

    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for c_idx, h in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        set_cell_shading(cell, HEX_STONE)
        set_cell_margins(cell, top=65, bottom=65, left=75, right=75)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if col_is_num[c_idx] else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Consolas"
        r.font.size = Pt(font_size - 0.3)
        r.font.color.rgb = RGB_INK

    for r_idx, row in enumerate(rows, start=1):
        is_hi = r_idx in highlight_rows
        fill = HEX_PINE_BG if is_hi else ("FFFFFF" if r_idx % 2 == 1 else HEX_PAPER)
        tr = tbl.rows[r_idx]
        for c_idx, val in enumerate(row):
            cell = tr.cells[c_idx]
            set_cell_shading(cell, fill)
            set_cell_margins(cell, top=44, bottom=44, left=75, right=75)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if col_is_num[c_idx] else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(0)
            sval = str(val)
            r = p.add_run(sval)
            r.font.name = "Consolas" if col_is_num[c_idx] else "Calibri"
            r.font.size = Pt(font_size)
            r.bold = is_hi and c_idx in (0, 1, 2, 3)
            if col_is_num[c_idx] and sval.startswith("+"):
                r.font.color.rgb = RGB_PINE
            elif col_is_num[c_idx] and (sval.startswith("-") or sval.startswith("−")):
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
    p_img.paragraph_format.space_before = Pt(5)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(p_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(9)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.0)
    r.font.color.rgb = RGB_MUTED


def add_h1(doc: Document, num: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    p._p.get_or_add_pPr().append(
        parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="4" w:color="{HEX_PINE}"/></w:pBdr>')
    )
    r_n = p.add_run(f"{num}  ")
    r_n.bold = True
    r_n.font.name = "Georgia"
    r_n.font.size = Pt(14.5)
    r_n.font.color.rgb = RGB_OXBLOOD
    r_t = p.add_run(title)
    r_t.bold = True
    r_t.font.name = "Georgia"
    r_t.font.size = Pt(14.5)
    r_t.font.color.rgb = RGB_INK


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
        rp.font.size = Pt(10.2)
        rp.font.color.rgb = RGB_INK
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.2)
    r.font.color.rgb = RGB_INK2
    return p


def add_bullet(doc: Document, prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.15
    rp = p.add_run(prefix + " ")
    rp.bold = True
    rp.font.name = "Calibri"
    rp.font.size = Pt(10.0)
    rp.font.color.rgb = RGB_INK
    rt = p.add_run(text)
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.0)
    rt.font.color.rgb = RGB_INK2


def add_code_block(doc: Document, code_text: str):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, HEX_INK)
    set_cell_margins(cell, top=90, bottom=90, left=130, right=120)
    p = cell.paragraphs[0]
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(code_text)
    r.font.name = "Consolas"
    r.font.size = Pt(8.6)
    r.font.color.rgb = RGBColor(238, 234, 226)
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def generate_docx_report():
    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    dr_meta = json.loads((RESULTS_DIR / "dr_metadata.json").read_text(encoding="utf-8"))

    best_row = df_b.iloc[0]
    best_cost_row = df_b.sort_values("Opt_Total_Cost_USD").iloc[0]
    best_dr = df_adv.iloc[0]
    regime_stats = df_b.groupby("Sampling")[["PR_AUC", "ROC_AUC", "F1", "Best_F1", "Precision", "Recall", "Opt_Total_Cost_USD"]].mean()
    savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0
    dollars_saved = eda["test_total_fraud_usd"] - best_cost_row["Opt_Total_Cost_USD"]
    top4 = df_adv["Algorithm"].unique().tolist()

    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.80)
        section.bottom_margin = Inches(0.80)
        section.left_margin = Inches(0.82)
        section.right_margin = Inches(0.82)
        section.different_first_page_header_footer = True

        hp = section.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("G140A004_CreditCardAnomalyDetection_122926_AGY  ·  Empirical Research Monograph")
        hr.font.name = "Consolas"
        hr.font.size = Pt(8.0)
        hr.font.color.rgb = RGB_MUTED

        fp = section.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Credit Card Anomaly Detection — 30 Basic Variations, PCA / Parametric t-SNE / UMAP & Production Stack")
        fr.font.name = "Calibri"
        fr.font.size = Pt(8.2)
        fr.font.color.rgb = RGB_MUTED

    # ---------------- EDITORIAL COVER PAGE ----------------
    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_before = Pt(34)
    r_tag = p_tag.add_run("EMPIRICAL RESEARCH MONOGRAPH  ·  DECEMBER 29, 2026")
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
    r_title = p_title.add_run("Credit Card Anomaly Detection:\n54-Pipeline Resampling, Manifold Reduction\n& Production Serving Technical Report")
    r_title.bold = True
    r_title.font.name = "Georgia"
    r_title.font.size = Pt(23)
    r_title.font.color.rgb = RGB_INK

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_before = Pt(6)
    p_sub.paragraph_format.space_after = Pt(18)
    r_sub = p_sub.add_run(
        "A leakage-free empirical investigation on creditcard.csv (283,726 deduplicated transactions; 473 unique frauds) "
        "comparing 10 supervised algorithms across Original, SMOTE, and ADASYN regimes (30 variations) alongside PCA, "
        "leakage-free Parametric t-SNE, and UMAP pipelines (24 advanced combinations), deployed via Gradio, FastAPI, and GitHub Pages."
    )
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(11.2)
    r_sub.font.color.rgb = RGB_INK2

    add_fin_table(
        doc,
        headers=["Project Specification", "Verified Artifact / Value"],
        rows=[
            ["Deployment Identifier", "G140A004_CreditCardAnomalyDetection_122926_AGY"],
            ["Live Website (GitHub Pages)", "https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/"],
            ["GitHub Repository", "https://github.com/YuWind26/G140A004CreditCardAnomalyDetection"],
            ["Google Drive Archive", "CreditCardAnomalyDetection_G140A004"],
            ["Deduplicated Corpus", f"{eda['dedup_rows']:,} unique rows ({eda['dedup_fraud']} frauds = {eda['dedup_fraud_pct']}%; {eda['duplicates_removed']:,} exact dups removed)"],
            ["Holdout Evaluation Set", f"{eda['test_rows']:,} unseen transactions ({eda['test_fraud']} frauds; ${eda['test_total_fraud_usd']:,.2f} direct exposure)"],
            ["Champion 30D Model", f"{best_row['Variation']} — PR-AUC {best_row['PR_AUC']:.4f}, ROC-AUC {best_row['ROC_AUC']:.4f}, Opt-F1 {best_row['Best_F1']:.4f}"],
            ["Holdout Financial Savings", f"${dollars_saved:,.2f} saved ({savings_pct:.1f}% reduction: ${best_cost_row['Opt_Total_Cost_USD']:,.2f} vs ${eda['test_total_fraud_usd']:,.2f})"],
            ["Top Compressed Pipeline", f"{best_dr['Pipeline']} — PR-AUC {best_dr['PR_AUC']:.4f} (Δ {best_dr['Delta_PR_AUC']:+.4f} vs 30D)"],
            ["Best 2D Manifold Pipeline", "UMAP-2D + Extra Trees — PR-AUC 0.6377 (22.4× higher than PCA-2D at 0.0284)"],
        ],
        highlight_rows={7, 8},
        font_size=9.2,
    )

    doc.add_page_break()

    # ---------------- SECTION 1: EXECUTIVE SUMMARY & V1 VS V2 ----------------
    add_h1(doc, "1.", "Executive Summary & Version 1 → Version 2 Evolution")
    add_p(
        doc,
        f"Payment card fraud detection under 599 : 1 class skew exposes two pervasive weaknesses in generic ML tutorials: "
        f"(i) silent train/test leakage from keeping duplicate rows or applying SMOTE before splitting, and "
        f"(ii) evaluating resampled models at a naive p >= 0.50 cutoff without accounting for Bayes prior shift or dollar-weighted error costs. "
        f"This monograph documents our strictly leakage-free benchmark across 54 pipelines on creditcard.csv and translates the top models into an operational serving stack."
    )
    add_callout(
        doc,
        "Principal Empirical Findings",
        f"1. Champion Model: {best_row['Variation']} ranked #1 across all 30 basic variations (PR-AUC = {best_row['PR_AUC']:.4f}, ROC-AUC = {best_row['ROC_AUC']:.4f}, Opt-F1 = {best_row['Best_F1']:.4f}), generating only 3 false alarms in 56,651 legitimate transactions and cutting holdout economic loss by {savings_pct:.1f}% (${best_cost_row['Opt_Total_Cost_USD']:,.2f} vs ${eda['test_total_fraud_usd']:,.2f}).\n"
        f"2. Resampling Nuance: SMOTE modestly boosted randomized bagging (Extra Trees 0.8085 → 0.8121; Random Forest 0.7941 → 0.8114) and rescued default leaf-wise LightGBM (+0.424 PR-AUC under ADASYN), while uncalibrated p >= 0.50 cutoffs penalized mean F1 heavily until threshold recalibration restored +0.24 to +0.32 mean F1.\n"
        f"3. Manifold Geometry: Because V1–V28 are pre-orthogonalized PCA features, linear PCA-2D collapsed (0.0284 PR-AUC), whereas UMAP-2D (0.6377) and leakage-free Parametric t-SNE-2D (0.4885, MLP encoder R² = 0.9688) isolated sharp peripheral fraud clusters.",
    )

    add_h2(doc, "1.1 How Version 2 Extends Version 1")
    add_fin_table(
        doc,
        headers=["Dimension", "Version 1 (version1/)", "Version 2 (version2/ — This Report)"],
        rows=[
            ["Paradigm Focus", "5 Semi-Supervised vs. 5 Supervised (10 models)", "30 Resampling variations + 24 DR pipelines (54 models)"],
            ["Split Protocol", "60 / 20 / 20 Train / Val / Test (Val-tuned F1)", "80 / 20 Holdout + Default vs Calibrated F1 + USD Cost"],
            ["Best Verified Model", "LightGBM: 0.8578 PR-AUC, 0.8636 F1", "XGBoost (Original): 0.8305 PR-AUC, 0.8538 Opt-F1"],
            ["Serving & Deployment", "Offline benchmark scripts + 13-slide PPTX", "Gradio Risk Desk, FastAPI microservice, live GitHub Pages"],
        ],
        highlight_rows={1, 4},
        font_size=8.6,
    )

    # ---------------- SECTION 2: DATA AUDIT & EDA ----------------
    add_h1(doc, "2.", "Dataset Integrity Audit & Exploratory Data Analysis")
    add_p(
        doc,
        f"creditcard.csv contains {eda['raw_rows']:,} raw records across 30 numerical predictors (Time, V1–V28, Amount) and binary target Class with zero missing values. "
        f"Our integrity audit uncovered {eda['duplicates_removed']:,} exact duplicate rows, including {eda['duplicate_fraud_rows']} duplicated fraud transactions (3.86% of all frauds). "
        f"Deduplicating prior to stratified 80/20 splitting leaves {eda['dedup_rows']:,} unique transactions: {eda['train_rows']:,} training rows ({eda['train_fraud']} frauds) and {eda['test_rows']:,} holdout test rows ({eda['test_fraud']} frauds worth ${eda['test_total_fraud_usd']:,.2f})."
    )
    add_p(
        doc,
        f"Fraudulent amounts are bimodal: median fraud (${eda['amount_fraud_median']:.2f}) is less than half of legitimate median (${eda['amount_legit_median']:.2f}) because attackers probe stolen cards with $1–$10 charges, while cash-out spikes up to ${eda['amount_fraud_max']:,.2f} pull mean fraud (${eda['amount_fraud_mean']:.2f}) 40% above legitimate mean (${eda['amount_legit_mean']:.2f}). "
        f"To prevent $25,691 legitimate outliers from compressing resolution, RobustScaler (median/IQR) was fitted strictly on training Time and Amount."
    )
    add_figure(doc, "01_eda_class_imbalance_amount.png", "Figure 1: Log-scale class distribution (599:1 ratio) and log(1+Amount) density curves by class.")
    add_figure(doc, "02_eda_feature_correlations.png", "Figure 2: Feature-target Pearson correlations across all 30 predictors (V17 = −0.314, V14 = −0.293, V12 = −0.251, V10 = −0.207, V11 = +0.149).")
    add_figure(doc, "03_eda_time_fraud_pattern.png", "Figure 3: Circadian transaction volume vs. hourly fraud prevalence across the 48-hour window (>8× overnight risk surge).")

    # ---------------- SECTION 3: RESAMPLING & ENVIRONMENT ----------------
    add_h1(doc, "3.", "Resampling Theory, Banking Cost Model & Environment Audit")
    add_p(
        doc,
        "SMOTE generates synthetic minority samples along linear segments between each fraud instance and its k=5 minority neighbors (x_syn = x_i + λ(x_nn − x_i)), expanding training volume from 226,980 rows to 453,204 balanced rows. "
        "ADASYN weights synthetic allocation proportionally to each fraud sample's local majority-neighbor density (r_i = Δ_i / K), yielding 453,169 training rows focused on hard borderline instances. "
        "Raising the training prior from π = 0.00167 to π = 0.50 shifts predicted log-odds by +6.39, explaining why uncalibrated p >= 0.50 cutoffs inflate false positives across linear and boosting models."
    )
    add_p(
        doc,
        "Economic Cost Model: Every variation is evaluated on Total_Cost_USD = Σ Amount_i · 1[y_i=1 ∧ ŷ_i=0] + $10 × FP, measuring exact holdout dollar losses against the $14,766.31 unmitigated baseline. "
        "Environment Audit: scripts/check_env.py verified 25/25 required libraries on Python 3.11.0 (8 cores, 17.1 GB RAM, NVIDIA GPU) after installing umap-learn 0.6.1, gradio 6.34.0, fastapi 0.170.1, uvicorn 0.58.0, and python-multipart 0.0.37."
    )

    # ---------------- SECTION 4: 30 BASIC VARIATIONS ----------------
    add_h1(doc, "4.", "30 Basic Algorithm Variations: Complete Empirical Results")
    t_headers = ["#", "Model Variation", "Regime", "PR-AUC", "ROC", "F1(0.5)", "Opt-F1", "Prec", "Rec", "TP/FP/FN", "Opt Cost($)"]
    t_rows = [
        [str(i + 1), r["Variation"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
         f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
         f"{int(r['TP'])}/{int(r['FP']):,}/{int(r['FN'])}", f"${r['Opt_Total_Cost_USD']:,.0f}"]
        for i, (_, r) in enumerate(df_b.iterrows())
    ]
    add_fin_table(doc, t_headers, t_rows, highlight_rows={1, 2, 3, 4, 5}, font_size=7.4)

    add_h2(doc, "4.1 Per-Family Diagnostic Takeaways")
    add_bullet(doc, "XGBoost & CatBoost (Top 2 Overall):", "XGBoost (Original: 0.8305 PR-AUC, 71 TP / 3 FP, $3,823 cost) and CatBoost (Original: 0.8248 PR-AUC, 71 TP / 2 FP, $4,072 cost) deliver the cleanest accuracy-latency trade-off (6–12s train). CatBoost also leads all 10 models under ADASYN (0.7994 PR-AUC, $3,879 calibrated cost).")
    add_bullet(doc, "MLP Neural Network (#3 Overall):", "StandardScaler + 2-layer (64→32) ReLU MLP with early stopping hits 0.8199 PR-AUC and 94.3% precision on Original data in 8.2s, providing smooth oblique boundary diversity.")
    add_bullet(doc, "Bagging Ensembles (Extra Trees & Random Forest):", "Only family that consistently improves PR-AUC with SMOTE (Extra Trees: 0.8085 → 0.8121; Random Forest: 0.7941 → 0.8114). Extra Trees is 3.7×–7× faster than Random Forest with higher PR-AUC across all 3 regimes and hits 98.6% precision (only 1 FP!) on Original data.")
    add_bullet(doc, "LightGBM Leaf-Wise Instability Case Study:", "Unregularized leaf-wise LightGBM collapsed on 599:1 Original skew (0.3317 PR-AUC, 228 FP) and jumped +0.424 PR-AUC under SMOTE (0.7499, Opt-F1 0.8324) and ADASYN (0.7556, Opt-F1 0.8256).")
    add_bullet(doc, "Linear, AdaBoost & Naive Bayes Extremes:", "Logistic Regression (SMOTE calibrated) achieves 0.8114 Opt-F1 ($3,902 cost) in 2.8s despite 0.1012 default F1. AdaBoost (ADASYN) hits 90.5% peak Recall yet triggers 3,663 FP uncalibrated. GaussianNB posts ~0.95 ROC-AUC yet <0.062 PR-AUC due to heavy non-Gaussian kurtosis.")

    add_figure(doc, "04_basic30_prauc_heatmap.png", "Figure 4: Complete 10 × 3 PR-AUC matrix across all 30 basic algorithm variations.")
    add_figure(doc, "05_basic30_f1_vs_bestf1_heatmap.png", "Figure 5: Default-threshold (0.50) F1 vs. calibrated Optimal F1 demonstrating Bayes prior-shift recovery.")
    add_figure(doc, "08_basic30_roc_pr_curves.png", "Figure 6: ROC and Precision–Recall curves for the best variation of each of the Top 6 distinct algorithms.")
    add_figure(doc, "09_basic30_confusion_matrices.png", "Figure 7: Holdout confusion matrix counts of XGBoost (#1) and CatBoost (#2) across all 3 regimes.")
    add_figure(doc, "10_basic30_financial_cost.png", "Figure 8: Holdout banking financial cost simulation (up to 74.1% dollar loss reduction vs. no detection).")
    add_figure(doc, "12_feature_importance_consensus.png", "Figure 9: Multi-ensemble feature importance consensus highlighting V14, V17, V12, V10, and V11.")

    # ---------------- SECTION 5: ADVANCED DIMENSIONALITY REDUCTION ----------------
    add_h1(doc, "5.", "Advanced Dimensionality Reduction: PCA, Parametric t-SNE & UMAP")
    add_p(
        doc,
        f"The Top 4 algorithms from Section 4 ({', '.join(top4)}) were paired with PCA (15D, 10D, 2D), Leakage-Free Parametric t-SNE (2D), and UMAP (10D, 2D) — 24 pipelines total. "
        f"To eliminate transductive leakage in t-SNE, we fitted Barnes-Hut t-SNE exclusively on a stratified training anchor ({dr_meta['tsne_anchor_size']:,} points retaining 100% of training frauds) "
        f"and trained an MLPRegressor out-of-sample encoder (R² = {dr_meta['tsne_encoder_r2']:.4f}) to project full training and unseen test splits."
    )
    adv_headers = ["#", "DR Pipeline", "Dims", "PR-AUC", "Δ vs 30D", "ROC", "F1(0.5)", "Opt-F1", "Opt Cost($)", "Train(s)"]
    adv_rows = [
        [str(i + 1), r["Pipeline"], f"{int(r['Dimensions'])}D", f"{r['PR_AUC']:.4f}", f"{r['Delta_PR_AUC']:+.4f}",
         f"{r['ROC_AUC']:.4f}", f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}"]
        for i, (_, r) in enumerate(df_adv.iterrows())
    ]
    add_fin_table(doc, adv_headers, adv_rows, highlight_rows={1, 2, 9}, font_size=7.8)

    cum10 = dr_meta["pca_cumulative_variance"][9] * 100
    cum15 = dr_meta["pca_cumulative_variance"][14] * 100
    add_p(
        doc,
        f"Because V1–V28 are pre-orthogonalized, the standardized PCA eigenspectrum is flat (10D = {cum10:.1f}% variance; 15D = {cum15:.1f}%). "
        f"PCA-10D + CatBoost leads compressed pipelines (0.7306 PR-AUC, Δ = −0.0941), while at 2 dimensions UMAP-2D + Extra Trees (0.6377 PR-AUC, 0.7296 Opt-F1) "
        f"beats Parametric t-SNE-2D (0.4885) and exceeds linear PCA-2D (0.0284) by 22.4×. In production, retain full 30D features for tree-ensemble scoring and use UMAP-2D / Parametric t-SNE-2D for visual fraud-ring triage and latent drift alerts."
    )
    add_figure(doc, "13_dr_pca_scree.png", "Figure 10: PCA scree plot demonstrating the flat eigenspectrum of pre-orthogonalized V1–V28 features.")
    add_figure(doc, "14_dr_2d_manifolds.png", "Figure 11: Held-out test set 2D manifolds comparing PCA-2D, Parametric t-SNE-2D (R²=0.97), and UMAP-2D.")
    add_figure(doc, "15_dr_performance_comparison.png", "Figure 12: PR-AUC comparison of Full 30D baseline against PCA, UMAP, and Parametric t-SNE across Top 4 classifiers.")
    add_figure(doc, "16_dr_delta_heatmap.png", "Figure 13: Exact Δ PR-AUC trade-off matrix relative to Full 30D features.")

    # ---------------- SECTION 6: SERVING STACK & VERIFIED API ----------------
    add_h1(doc, "6.", "Production Serving: Editorial Risk-Desk UI, FastAPI & GitHub Pages")
    add_p(
        doc,
        "Top 5 distinct models, the training-fitted RobustScaler, exact feature ordering, and calibrated optimal thresholds are bundled into models/model_bundle.joblib to guarantee zero training-serving skew across both local services and our static web deployment."
    )
    add_figure(doc, "17_risk_desk_web_ui.png", "Figure 14: Live handcrafted Editorial Fintech Risk-Desk interface deployed on GitHub Pages (yuwind26.github.io/G140A004CreditCardAnomalyDetection/).", width_in=6.2)

    add_h2(doc, "6.1 Verified FastAPI Endpoint Output (scripts/verify_services.py)")
    add_code_block(
        doc,
        '# Real holdout fraud case scored via POST /predict (uvicorn api:app --port 8000)\n'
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

    # ---------------- SECTION 7: RECOMMENDATIONS ----------------
    add_h1(doc, "7.", "Production Operating Policy & Deliverables Inventory")
    add_bullet(doc, "1. Champion-Challenger Serving:", "Deploy XGBoost (Original) as primary real-time scorer (<6 ms SLA) with CatBoost (Original) in shadow mode; reserve SMOTE-boosted Extra Trees / LightGBM for recall-focused async sweeps.")
    add_bullet(doc, "2. Tiered Decision Governance:", "Auto-decline CRITICAL (p >= 0.85), trigger 3DS2/OTP challenge for HIGH (p >= 0.455), queue MODERATE (0.15–0.455) asynchronously, and re-optimize thresholds monthly against chargeback recovery.")
    add_bullet(doc, "3. Continuous Drift Monitoring:", "Monitor daily PSI on V14, V17, V12, V10, overnight Hour 2–4 velocity surges, and UMAP-2D latent cluster shift.")
    add_bullet(doc, "4. Repository & Archive Sync:", "All source code, algorithms/*.md specs, results, static website (gh-pages), 38-slide PPTX, and this monograph are pushed to GitHub (YuWind26/G140A004CreditCardAnomalyDetection) and packaged in CreditCardAnomalyDetection_G140A004.zip.")

    out_path = REPORTS_DIR / "G140A004_CreditCardAnomalyDetection_Report.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.save(str(out_path))
        print(f"Saved editorial monograph Word document to {out_path}")
    except PermissionError:
        alt_path = out_path.with_name(out_path.stem + "_Editorial.docx")
        doc.save(str(alt_path))
        print(f"Primary DOCX is open/locked; saved editorial monograph Word document to {alt_path}")


if __name__ == "__main__":
    generate_docx_report()
