"""Generate an editorial-grade, non-AI-slop Technical Word Document (.docx) explaining the project report."""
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

HEX_NAVY = "0F172A"
HEX_TEAL = "0D9488"
HEX_SLATE = "475569"
HEX_LIGHT = "F8FAFC"
HEX_TEAL_BG = "F0FDFA"
HEX_BORDER = "CBD5E1"

RGB_NAVY = RGBColor(15, 23, 42)
RGB_TEAL = RGBColor(13, 148, 136)
RGB_SLATE = RGBColor(71, 85, 105)
RGB_CRIMSON = RGBColor(220, 38, 38)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, border_hex=HEX_BORDER):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{HEX_NAVY}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_hex}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f'</w:tblBorders>'
    )
    tblPr.append(borders)


def add_callout_box(doc: Document, title: str, body: str, fill_hex=HEX_TEAL_BG, accent_hex=HEX_TEAL):
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, fill_hex)
    set_cell_margins(cell, top=120, bottom=120, left=180, right=160)
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="24" w:space="0" w:color="{accent_hex}"/>'
        f'<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        f'</w:tcBorders>'
    )
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(title + "\n")
    r1.bold = True
    r1.font.name = "Calibri"
    r1.font.size = Pt(10.5)
    r1.font.color.rgb = RGB_NAVY
    r2 = p.add_run(body)
    r2.font.name = "Calibri"
    r2.font.size = Pt(10)
    r2.font.color.rgb = RGB_SLATE
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_styled_table(doc: Document, headers: List[str], rows: List[List[str]], highlight_top: int = 0, font_size: float = 8.5):
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(tbl)

    # Header
    hdr_row = tbl.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    for c_idx, h in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        set_cell_shading(cell, HEX_NAVY)
        set_cell_margins(cell, top=70, bottom=70, left=80, right=80)
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx <= 1 else WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(255, 255, 255)

    for r_idx, row in enumerate(rows, start=1):
        is_top = r_idx <= highlight_top
        fill = HEX_TEAL_BG if is_top else ("FFFFFF" if r_idx % 2 == 1 else HEX_LIGHT)
        tr = tbl.rows[r_idx]
        for c_idx, val in enumerate(row):
            cell = tr.cells[c_idx]
            set_cell_shading(cell, fill)
            set_cell_margins(cell, top=48, bottom=48, left=80, right=80)
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx <= 1 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_after = Pt(0)
            r = p.add_run(str(val))
            r.font.name = "Calibri"
            r.font.size = Pt(font_size)
            r.bold = is_top and c_idx in (0, 1, 2)
            r.font.color.rgb = RGB_NAVY
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_figure(doc: Document, chart_name: str, caption: str, width_in: float = 6.35):
    p_path = CHARTS_DIR / chart_name
    if not p_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(p_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(10)
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.name = "Calibri"
    r.font.size = Pt(9.2)
    r.font.color.rgb = RGB_SLATE


def add_section_heading(doc: Document, num: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="12" w:space="4" w:color="{HEX_TEAL}"/></w:pBdr>')
    pPr.append(pBdr)
    r_num = p.add_run(f"{num}  ")
    r_num.bold = True
    r_num.font.name = "Calibri"
    r_num.font.size = Pt(15)
    r_num.font.color.rgb = RGB_TEAL
    r_t = p.add_run(title)
    r_t.bold = True
    r_t.font.name = "Calibri"
    r_t.font.size = Pt(15)
    r_t.font.color.rgb = RGB_NAVY


def add_sub_heading(doc: Document, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(12)
    r.font.color.rgb = RGB_NAVY


def add_body(doc: Document, text: str, bold_prefix: str = ""):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        rp = p.add_run(bold_prefix + " ")
        rp.bold = True
        rp.font.name = "Calibri"
        rp.font.size = Pt(10.5)
        rp.font.color.rgb = RGB_NAVY
    r = p.add_run(text)
    r.font.name = "Calibri"
    r.font.size = Pt(10.5)
    r.font.color.rgb = RGB_NAVY
    return p


def add_bullet(doc: Document, prefix: str, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.line_spacing = 1.15
    rp = p.add_run(prefix + " ")
    rp.bold = True
    rp.font.name = "Calibri"
    rp.font.size = Pt(10.2)
    rp.font.color.rgb = RGB_NAVY
    rt = p.add_run(text)
    rt.font.name = "Calibri"
    rt.font.size = Pt(10.2)
    rt.font.color.rgb = RGB_SLATE


def generate_docx_report():
    with open(RESULTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda = json.load(f)
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    with open(RESULTS_DIR / "dr_metadata.json", encoding="utf-8") as f:
        dr_meta = json.load(f)

    best_row = df_b.iloc[0]
    best_cost_row = df_b.sort_values("Opt_Total_Cost_USD").iloc[0]
    best_smote = df_b[df_b["Sampling"] == "SMOTE"].iloc[0]
    best_adasyn = df_b[df_b["Sampling"] == "ADASYN"].iloc[0]
    best_dr = df_adv.iloc[0]
    regime_stats = df_b.groupby("Sampling")[["PR_AUC", "ROC_AUC", "F1", "Best_F1", "Precision", "Recall", "Opt_Total_Cost_USD"]].mean()
    savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0
    top4_algs = df_adv["Algorithm"].unique().tolist()

    doc = Document()

    # Page margins
    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.85)
        section.right_margin = Inches(0.85)
        section.different_first_page_header_footer = True

        # Running header
        hdr = section.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hr = hp.add_run("G140A004_CreditCardAnomalyDetection_122926_AGY  |  Technical Project Report")
        hr.font.name = "Calibri"
        hr.font.size = Pt(8.5)
        hr.font.color.rgb = RGB_SLATE

        # Running footer
        ftr = section.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fr = fp.add_run("Credit Card Anomaly Detection — 30 Basic Variations & PCA / t-SNE / UMAP Empirical Study")
        fr.font.name = "Calibri"
        fr.font.size = Pt(8.5)
        fr.font.color.rgb = RGB_SLATE

    # ---------------- COVER PAGE ----------------
    p_tag = doc.add_paragraph()
    p_tag.paragraph_format.space_before = Pt(48)
    r_tag = p_tag.add_run("TECHNICAL ENGINEERING REPORT  |  DECEMBER 29, 2026")
    r_tag.bold = True
    r_tag.font.name = "Calibri"
    r_tag.font.size = Pt(11)
    r_tag.font.color.rgb = RGB_TEAL

    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(8)
    p_title.paragraph_format.space_after = Pt(12)
    r_title = p_title.add_run("Credit Card Anomaly Detection:\nEmpirical Benchmark of 30 Resampling Variations,\nManifold Dimensionality Reduction & Production Serving")
    r_title.bold = True
    r_title.font.name = "Calibri"
    r_title.font.size = Pt(24)
    r_title.font.color.rgb = RGB_NAVY

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(24)
    r_sub = p_sub.add_run(
        "A leakage-free experimental study on creditcard.csv evaluating 10 supervised algorithms across Original, "
        "SMOTE, and ADASYN regimes (30 models), followed by PCA, Parametric t-SNE, and UMAP pipelines paired with "
        "top-performing ensembles (24 advanced pipelines), deployed via Gradio, FastAPI, and static web hosting."
    )
    r_sub.font.name = "Calibri"
    r_sub.font.size = Pt(12)
    r_sub.font.color.rgb = RGB_SLATE

    add_styled_table(
        doc,
        headers=["Project Attribute", "Verified Specification"],
        rows=[
            ["Deployment Identifier", "G140A004_CreditCardAnomalyDetection_122926_AGY"],
            ["Google Drive Backup Folder", "CreditCardAnomalyDetection_G140A004"],
            ["Dataset Evaluated", f"creditcard.csv ({eda['raw_rows']:,} raw → {eda['dedup_rows']:,} deduplicated; {eda['dedup_fraud']} frauds = {eda['dedup_fraud_pct']}%)"],
            ["Experimental Scope", f"30 Basic Variations + {len(df_adv)} Advanced DR Pipelines = {30 + len(df_adv)} Total Models"],
            ["Top Overall Model (PR-AUC)", f"{best_row['Variation']} — PR-AUC {best_row['PR_AUC']:.4f}, ROC-AUC {best_row['ROC_AUC']:.4f}, Opt-F1 {best_row['Best_F1']:.4f}"],
            ["Most Cost-Effective Model", f"{best_cost_row['Variation']} — Reduces holdout loss by {savings_pct:.1f}% (${best_cost_row['Opt_Total_Cost_USD']:,.2f} vs ${eda['test_total_fraud_usd']:,.2f})"],
            ["Top Dimensionality Reduction", f"{best_dr['Pipeline']} — PR-AUC {best_dr['PR_AUC']:.4f} (Δ {best_dr['Delta_PR_AUC']:+.4f} vs 30D)"],
            ["Serving & Engineering Stack", "Python 3.11, scikit-learn, XGBoost, LightGBM, CatBoost, UMAP, Gradio, FastAPI"],
        ],
        highlight_top=0,
        font_size=9.5,
    )

    doc.add_page_break()

    # ---------------- SECTION 1: EXECUTIVE SUMMARY ----------------
    add_section_heading(doc, "1.", "Executive Summary & Key Empirical Findings")
    add_body(
        doc,
        f"Detecting fraudulent card payments in creditcard.csv represents a canonical extreme-imbalance engineering challenge: "
        f"after removing {eda['duplicates_removed']:,} exact duplicate records (including {eda['duplicate_fraud_rows']} duplicated fraud rows) "
        f"to eliminate silent train/test leakage, only {eda['dedup_fraud']} fraudulent transactions exist among {eda['dedup_rows']:,} unique events "
        f"({eda['dedup_fraud_pct']}%, an imbalance ratio of {eda['imbalance_ratio']:.1f} : 1). "
        f"Across our strict stratified 80/20 split, the unseen 56,746-row holdout set contains exactly {eda['test_fraud']} frauds representing "
        f"${eda['test_total_fraud_usd']:,.2f} in direct monetary exposure."
    )
    add_callout_box(
        doc,
        "Core Engineering Verdict",
        f"1) {best_row['Variation']} ranked #1 across all 30 basic variations (PR-AUC = {best_row['PR_AUC']:.4f}, ROC-AUC = {best_row['ROC_AUC']:.4f}, "
        f"Optimal F1 = {best_row['Best_F1']:.4f}).  "
        f"2) Contrary to naive textbook intuition, training modern tree ensembles on the unmodified Original distribution outperformed SMOTE and ADASYN in PR-AUC, "
        f"and default 0.50 cutoffs on resampled models caused severe precision collapse due to Bayes prior shift until thresholds were recalibrated.  "
        f"3) Because V1–V28 are already pre-orthogonalized PCA components, unsupervised linear compression (PCA-10D/15D) discarded predictive signal; "
        f"however, UMAP-2D and leakage-free Parametric t-SNE-2D surfaced crisp peripheral fraud islands ideal for analyst triage dashboards.",
    )
    add_bullet(doc, "Regime-Level Mean PR-AUC:", f"Original = {regime_stats.loc['Original','PR_AUC']:.4f}, SMOTE = {regime_stats.loc['SMOTE','PR_AUC']:.4f}, ADASYN = {regime_stats.loc['ADASYN','PR_AUC']:.4f}.")
    add_bullet(doc, "Prior-Shift Recovery via Threshold Tuning:", f"Mean default-0.50 F1 under SMOTE ({regime_stats.loc['SMOTE','F1']:.4f}) and ADASYN ({regime_stats.loc['ADASYN','F1']:.4f}) jumps to {regime_stats.loc['SMOTE','Best_F1']:.4f} and {regime_stats.loc['ADASYN','Best_F1']:.4f} once probability thresholds are calibrated.")
    add_bullet(doc, "Verified Business ROI:", f"Under an explicit banking cost function (100% transaction Amount lost per missed fraud + $10 analyst/friction cost per false positive), {best_cost_row['Variation']} cuts total holdout loss from ${eda['test_total_fraud_usd']:,.2f} to ${best_cost_row['Opt_Total_Cost_USD']:,.2f} ({savings_pct:.1f}% reduction).")
    add_bullet(doc, "Complete Production Artifacts:", "All 7 algorithm documentation files live under algorithms/, all 25 dependencies are audited and verified, and the top 5 distinct models power both an interactive Gradio web application (app.py) and a typed FastAPI REST microservice (api.py).")

    # ---------------- SECTION 2: DATASET AUDIT & EDA ----------------
    add_section_heading(doc, "2.", "Dataset Integrity Audit & Exploratory Data Analysis")
    add_sub_heading(doc, "2.1 Why Pre-Split Deduplication Is Mandatory")
    add_body(
        doc,
        f"Inspection of creditcard.csv revealed {eda['raw_rows']:,} raw rows with zero missing values across 30 numerical features "
        f"(Time, V1–V28, Amount) and binary target Class. Crucially, {eda['duplicates_removed']:,} rows are exact duplicates across all 31 columns, "
        f"including {eda['duplicate_fraud_rows']} duplicated fraud transactions. In many public tutorials, train_test_split is applied directly to raw rows, "
        f"allowing identical fraud vectors to appear simultaneously in train and test sets and inflating ensemble recall artificially. "
        f"We therefore deduplicated prior to splitting, yielding {eda['train_rows']:,} training records ({eda['train_fraud']} frauds) and "
        f"{eda['test_rows']:,} unseen holdout records ({eda['test_fraud']} frauds)."
    )

    add_sub_heading(doc, "2.2 Distributional Geometry, Amount Skew & Circadian Risk")
    add_body(
        doc,
        f"Transaction Amount exhibits heavy positive skew (maximum legitimate transaction ${25691.16:,.2f}, maximum fraud ${eda['amount_fraud_max']:,.2f}). "
        f"Interestingly, fraudulent transactions show a lower median (${eda['amount_fraud_median']:.2f} vs. ${eda['amount_legit_median']:.2f} legitimate) "
        f"but a 38% higher mean (${eda['amount_fraud_mean']:.2f} vs. ${eda['amount_legit_mean']:.2f}), reflecting a bimodal attacker pattern: "
        f"automated $1–$10 card-testing probes followed by larger cash-out attempts. Because standard z-score scaling is distorted by $25k outliers, "
        f"we applied RobustScaler (median/IQR) strictly fitted on training Time and Amount."
    )
    add_figure(doc, "01_eda_class_imbalance_amount.png", "Figure 1: Log-scale class distribution (599:1 imbalance) and log(1+Amount) density comparison across legitimate and fraudulent transactions.")
    add_figure(doc, "02_eda_feature_correlations.png", "Figure 2: Feature-target Pearson correlations across all 30 predictors. Strongest linear signal resides in V17 (-0.31), V14 (-0.29), V12 (-0.25), V10 (-0.21), and V11 (+0.15).")
    add_figure(doc, "03_eda_time_fraud_pattern.png", "Figure 3: 48-hour transaction volume versus hourly fraud rate. Fraud prevalence surges >8x during overnight low-volume windows.")

    # ---------------- SECTION 3: METHODOLOGY & ENVIRONMENT ----------------
    add_section_heading(doc, "3.", "Leakage-Free Methodology, Resampling Theory & Environment Audit")
    add_sub_heading(doc, "3.1 Mathematical Contrast: SMOTE vs. ADASYN")
    add_body(
        doc,
        "Both SMOTE (Chawla et al., 2002) and ADASYN (He et al., 2008) synthesize minority examples strictly inside X_train to raise minority prevalence "
        "from 0.167% (378 frauds) to 50.0% (~226,602 frauds; ~453,204 total training rows). SMOTE draws uniform linear interpolations x_syn = x_i + λ(x_nn - x_i) "
        "between each fraud instance and its k=5 minority neighbors. ADASYN computes each minority point's local majority-neighbor ratio r_i = Δ_i / K and allocates "
        "synthetic volume proportionally to harder borderline instances. On severely imbalanced payment data, ADASYN's emphasis on isolated outliers surrounded by "
        "legitimate points can inject synthetic noise into legitimate density peaks, explaining its lower mean Precision compared with SMOTE."
    )
    add_sub_heading(doc, "3.2 Evaluation Metrics & Financial Cost Model")
    add_body(
        doc,
        "Because a trivial all-zero model achieves 99.83% accuracy, we designate PR-AUC (Average Precision) as our primary ranking metric alongside ROC-AUC, "
        "default-0.50 F1, Optimal-F1 (via precision-recall threshold sweep), Matthews Correlation Coefficient (MCC), and an explicit banking cost function: "
        "Total_Cost_USD = Σ Amount_i · 1[y_i=1 ∧ ŷ_i=0] + $10 × FP. This links statistical thresholds directly to net monetary loss and alert operations."
    )
    add_sub_heading(doc, "3.3 Environment & Package Verification (25 / 25 Packages)")
    add_body(
        doc,
        "An automated local environment audit (scripts/check_env.py) on Python 3.11.0 confirmed 20 of 25 required libraries were already present "
        "(scikit-learn 1.8.0, imbalanced-learn 0.14.2, xgboost 3.1.3, lightgbm 4.7.0, catboost 1.2.10, python-pptx 1.0.2, python-docx 1.2.0, Google API SDK). "
        "The 5 missing dependencies (umap-learn 0.6.1, gradio 6.34.0, fastapi 0.170.1, uvicorn 0.58.0, python-multipart 0.0.37) were installed and verified cleanly."
    )

    # ---------------- SECTION 4: 30 BASIC ALGORITHMS ----------------
    add_section_heading(doc, "4.", "30 Basic Algorithm Variations: Complete Empirical Benchmark")
    add_body(
        doc,
        "We evaluated 10 diverse algorithms spanning six modeling paradigms: linear (Logistic Regression), generative probabilistic (Gaussian Naive Bayes), "
        "single non-linear tree (Decision Tree CART), bagging ensembles (Random Forest, Extra Trees), boosting ensembles (AdaBoost, XGBoost, LightGBM, CatBoost), "
        "and feedforward neural networks (MLP Neural Net). Each was trained under Original, SMOTE, and ADASYN regimes (30 total variations) and scored on the untouched 56,746-row holdout set."
    )

    # Full 30-row table
    t_headers = ["#", "Model Variation", "Regime", "PR-AUC", "ROC-AUC", "F1(0.5)", "Opt-F1", "Prec", "Rec", "MCC", "Opt Cost($)", "Train(s)"]
    t_rows = []
    for idx, r in df_b.iterrows():
        t_rows.append([
            str(idx + 1), r["Variation"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
            f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
            f"{r['MCC']:.3f}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}",
        ])
    add_styled_table(doc, t_headers, t_rows, highlight_top=5, font_size=7.6)

    add_figure(doc, "04_basic30_prauc_heatmap.png", "Figure 4: Complete 10 × 3 PR-AUC matrix across all 30 basic algorithm variations.")
    add_figure(doc, "05_basic30_f1_vs_bestf1_heatmap.png", "Figure 5: Default-threshold (0.50) F1 vs. calibrated Optimal-F1. Prior shift under SMOTE/ADASYN severely depresses default F1 until thresholds are recalibrated.")

    add_sub_heading(doc, "4.1 Deep Analytical Insights Across Model Families")
    add_bullet(doc, "Tree Ensembles Lead Every Metric:", f"The top tier comprises Extra Trees, CatBoost, XGBoost, Random Forest, and LightGBM. {best_row['Variation']} achieves PR-AUC = {best_row['PR_AUC']:.4f} and Optimal F1 = {best_row['Best_F1']:.4f}, keeping false positives to single digits across 56,651 legitimate transactions.")
    add_bullet(doc, "Why Original vs. SMOTE Depends on Model Architecture:", "XGBoost (0.8305), CatBoost (0.8248), and MLP Neural Net (0.8199) peaked on the unmodified Original distribution, where true base-rate probabilities remain well-calibrated. Conversely, Extra Trees (0.8085 → 0.8121) and Random Forest (0.7941 → 0.8114) gained modest PR-AUC under SMOTE, while default leaf-wise LightGBM suffered severe gradient instability on 599:1 Original data (0.3317 PR-AUC) and was dramatically rescued by SMOTE (0.7499, Opt-F1 0.8324) and ADASYN (0.7556, Opt-F1 0.8256).")
    add_bullet(doc, "The ROC-AUC Trap & AdaBoost Extreme:", "GaussianNB scores ~0.95 ROC-AUC yet only ~0.05–0.06 PR-AUC because heavy non-Gaussian kurtosis in V14/V17 generates >1,200 false alarms. Meanwhile, AdaBoost (ADASYN) achieved the highest Recall across all 30 models (0.905) yet plunged to 0.023 Precision ($38,739 uncalibrated cost) until threshold calibration restored Optimal F1 to 0.7778.")
    add_bullet(doc, "Multi-Ensemble Feature Consensus:", "All five tree ensembles independently rank V14, V17, V12, V10, and V11 among the strongest split predictors, providing cross-model structural explainability.")

    add_figure(doc, "06_basic30_precision_recall_shift.png", "Figure 6: Precision–Recall operating point shifts induced by SMOTE and ADASYN at threshold 0.50.")
    add_figure(doc, "08_basic30_roc_pr_curves.png", "Figure 7: ROC and Precision–Recall curves for the best variation of each of the top 6 distinct algorithms.")
    add_figure(doc, "09_basic30_confusion_matrices.png", "Figure 8: Raw confusion matrix counts for the top 2 ensemble families across Original, SMOTE, and ADASYN regimes.")
    add_figure(doc, "10_basic30_financial_cost.png", "Figure 9: Banking financial cost comparison (Missed Fraud USD + $10 × False Positives) showing up to " + f"{savings_pct:.1f}% total loss reduction vs. no detection.")
    add_figure(doc, "12_feature_importance_consensus.png", "Figure 10: Normalized feature importance consensus across XGBoost, LightGBM, CatBoost, Random Forest, and Extra Trees.")

    # ---------------- SECTION 5: ADVANCED DIMENSIONALITY REDUCTION ----------------
    add_section_heading(doc, "5.", "Advanced Pipelines: PCA, Leakage-Free Parametric t-SNE & UMAP")
    add_body(
        doc,
        f"Based on the 30-model benchmark, the Top 4 distinct ensemble algorithms ({', '.join(top4_algs)}) were paired with three dimensionality reduction paradigms: "
        f"linear PCA (15D, 10D, 2D), non-linear UMAP (10D, 2D with native out-of-sample .transform()), and Leakage-Free Parametric t-SNE (2D). "
        f"Because Barnes-Hut t-SNE is non-parametric and lacks .transform(), embedding train and test jointly would leak test geometry. "
        f"Instead, we fitted t-SNE exclusively on a stratified training anchor ({dr_meta['tsne_anchor_size']:,} points preserving 100% of training frauds) "
        f"and trained an MLPRegressor out-of-sample encoder (training fit R² = {dr_meta['tsne_encoder_r2']:.4f}) to project full X_train and unseen X_test."
    )

    adv_headers = ["#", "DR Pipeline", "Dims", "PR-AUC", "Δ vs 30D", "ROC-AUC", "F1(0.5)", "Opt-F1", "Opt Cost($)", "Train(s)"]
    adv_rows = []
    for idx, r in df_adv.iterrows():
        adv_rows.append([
            str(idx + 1), r["Pipeline"], f"{int(r['Dimensions'])}D", f"{r['PR_AUC']:.4f}",
            f"{r['Delta_PR_AUC']:+.4f}", f"{r['ROC_AUC']:.4f}", f"{r['F1']:.4f}",
            f"{r['Best_F1']:.4f}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}",
        ])
    add_styled_table(doc, adv_headers, adv_rows, highlight_top=4, font_size=8.0)

    cum10 = dr_meta["pca_cumulative_variance"][9] * 100
    cum15 = dr_meta["pca_cumulative_variance"][14] * 100
    add_body(
        doc,
        f"Our PCA scree analysis confirms a crucial domain property: because V1–V28 are already principal components, the standardized eigenspectrum is nearly flat "
        f"(10 components explain only {cum10:.1f}% variance; 15 components explain {cum15:.1f}%). Consequently, linear truncation discards high-signal fraud axes. "
        f"At 2 dimensions, however, non-linear UMAP-2D and Parametric t-SNE-2D dramatically outperform linear PCA-2D in both visual separability and classifier PR-AUC. "
        f"The strongest compressed pipeline is {best_dr['Pipeline']} (PR-AUC = {best_dr['PR_AUC']:.4f}, Δ = {best_dr['Delta_PR_AUC']:+.4f} vs. full 30D baseline). "
        f"In production, full 30D features should remain primary for tree-ensemble authorization scoring, while UMAP-2D / Parametric t-SNE-2D should power visual fraud-ring investigation and latent drift monitoring."
    )
    add_figure(doc, "13_dr_pca_scree.png", "Figure 11: PCA variance scree plot demonstrating the flat eigenspectrum caused by pre-orthogonalized V1–V28 features.")
    add_figure(doc, "14_dr_2d_manifolds.png", "Figure 12: Held-out test set 2D manifolds (all 95 unseen frauds vs. 4,000 normal transactions) under PCA-2D, Parametric t-SNE-2D, and UMAP-2D.")
    add_figure(doc, "15_dr_performance_comparison.png", "Figure 13: PR-AUC comparison of Full 30D baseline against PCA, UMAP, and Parametric t-SNE representations across the Top 4 ensembles.")
    add_figure(doc, "16_dr_delta_heatmap.png", "Figure 14: Exact Δ PR-AUC trade-off matrix relative to full 30D features.")

    # ---------------- SECTION 6: SERVING ARCHITECTURE ----------------
    add_section_heading(doc, "6.", "Production Web App (Gradio), REST API (FastAPI) & Deployment")
    add_body(
        doc,
        "To eliminate training-serving skew, the top 5 distinct algorithms, the training-fitted RobustScaler, exact feature column order, and calibrated "
        "optimal thresholds are packaged into models/model_bundle.joblib. Both user-facing services consume this single source of truth:"
    )
    add_bullet(doc, "Gradio Web Application (app.py):", "Clean 5-tab Gradio Blocks interface featuring (1) Live Anomaly Scorer with real unseen holdout presets, interactive feature sliders/inputs, and 5-model consensus table; (2) Batch CSV Scanner; (3) Interactive 30-Model Benchmark Explorer; (4) PCA/t-SNE/UMAP Manifold Explorer; and (5) Embedded Markdown reader for algorithms/ documentation.")
    add_bullet(doc, "FastAPI REST Service (api.py):", "Lightweight Pydantic-validated microservice exposing GET /health, GET /models, GET /samples, POST /predict, POST /predict/batch, and POST /predict/csv with automatic OpenAPI/Swagger UI at /docs.")
    add_bullet(doc, "Static Hosting Deployment (G140A004_CreditCardAnomalyDetection_122926_AGY):", "Because GitHub Pages, Cloudflare Pages, and Firebase Hosting serve static assets, we also built a self-contained static web application under docs/ (with embedded real benchmark JSON, interactive client-side fraud scoring, threshold/cost simulator, and all 16 charts) plus firebase.json for zero-server public deployment.")

    # ---------------- SECTION 7: RECOMMENDATIONS & DELIVERABLES ----------------
    add_section_heading(doc, "7.", "Operational Recommendations & Artifact Inventory")
    add_bullet(doc, "1. Champion-Challenger Deployment:", f"Serve {best_row['Variation']} as Champion alongside the #2 distinct ensemble in shadow mode via FastAPI, logging score divergence continuously.")
    add_bullet(doc, "2. Tiered Risk Actions:", "Map calibrated probabilities to automated blocks (CRITICAL >= 0.85), step-up 3DS/OTP verification (HIGH >= optimal threshold), and asynchronous analyst review (MODERATE 0.15–0.50).")
    add_bullet(doc, "3. Continuous Threshold & Drift Governance:", "Re-calibrate decision thresholds monthly against realized chargeback dollar recovery and monitor daily Population Stability Index (PSI) across V14, V17, V12, V10 and UMAP-2D latent space.")
    add_bullet(doc, "4. Repository & Cloud Backup:", "All generated source code, algorithms/*.md documentation, results, static deployment build, PPTX, and DOCX reports are structured for GitHub upload (G140A004_CreditCardAnomalyDetection_122926_AGY) and Google Drive backup (CreditCardAnomalyDetection_G140A004).")

    out_path = REPORTS_DIR / "G140A004_CreditCardAnomalyDetection_Report.docx"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Saved technical Word document to {out_path}")


if __name__ == "__main__":
    generate_docx_report()
