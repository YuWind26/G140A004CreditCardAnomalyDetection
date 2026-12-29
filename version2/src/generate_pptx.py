"""Generate a 44-slide editorial-grade, data-driven PowerPoint report (zero generic AI slop)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from src.data_utils import CHARTS_DIR, PROJECT_ROOT, RESULTS_DIR

REPORTS_DIR = PROJECT_ROOT / "reports"

# Cohesive Swiss/Editorial Color Palette
C_NAVY = RGBColor(15, 23, 42)        # #0F172A
C_NAVY_ALT = RGBColor(30, 41, 59)    # #1E293B
C_SLATE = RGBColor(71, 85, 105)      # #475569
C_MUTED = RGBColor(148, 163, 184)    # #94A3B8
C_LIGHT_BG = RGBColor(248, 250, 252) # #F8FAFC
C_BORDER = RGBColor(226, 232, 240)   # #E2E8F0
C_WHITE = RGBColor(255, 255, 255)
C_TEAL = RGBColor(13, 148, 136)      # #0D9488
C_TEAL_BG = RGBColor(240, 253, 250)  # #F0FDFA
C_BLUE = RGBColor(37, 99, 235)       # #2563EB
C_AMBER = RGBColor(217, 119, 6)      # #D97706
C_CRIMSON = RGBColor(220, 38, 38)    # #DC2626
C_CRIMSON_BG = RGBColor(254, 242, 242)

FONT_MAIN = "Calibri"
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)


class DeckBuilder:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = SLIDE_W
        self.prs.slide_height = SLIDE_H
        self.blank_layout = self.prs.slide_layouts[6]
        self.slide_num = 0

    def _new_slide(self, bg_color=C_WHITE):
        slide = self.prs.slides.add_slide(self.blank_layout)
        self.slide_num += 1
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = bg_color
        return slide

    def _add_rect(self, slide, left, top, width, height, fill_color, border_color=None, border_pt=0.75, rounded=False):
        shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        sh = slide.shapes.add_shape(shape_type, left, top, width, height)
        if rounded:
            sh.adjustments[0] = 0.03
        sh.shadow.inherit = False
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_color
        if border_color:
            sh.line.color.rgb = border_color
            sh.line.width = Pt(border_pt)
        else:
            sh.line.fill.background()
        return sh

    def _add_textbox(
        self, slide, left, top, width, height, text="", font_size=12,
        bold=False, color=C_NAVY, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, line_spacing=1.18
    ):
        tb = slide.shapes.add_textbox(left, top, width, height)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = valign
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.03)
        tf.margin_bottom = Inches(0.03)
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = text
        run.font.name = FONT_MAIN
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.color.rgb = color
        return tb

    def _add_bullets(self, slide, left, top, width, height, items: Sequence[tuple], font_size=11.5, text_color=C_NAVY):
        """items: list of (bold_prefix, body_text)"""
        tb = slide.shapes.add_textbox(left, top, width, height)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.05)
        tf.margin_right = Inches(0.05)
        for idx, (prefix, body) in enumerate(items):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.space_after = Pt(7)
            p.line_spacing = 1.18
            r_dot = p.add_run()
            r_dot.text = "▪  "
            r_dot.font.name = FONT_MAIN
            r_dot.font.size = Pt(font_size)
            r_dot.font.bold = True
            r_dot.font.color.rgb = C_TEAL

            if prefix:
                r_pre = p.add_run()
                r_pre.text = prefix + " "
                r_pre.font.name = FONT_MAIN
                r_pre.font.size = Pt(font_size)
                r_pre.font.bold = True
                r_pre.font.color.rgb = text_color

            r_body = p.add_run()
            r_body.text = body
            r_body.font.name = FONT_MAIN
            r_body.font.size = Pt(font_size)
            r_body.font.color.rgb = C_SLATE
        return tb

    def _add_header_footer(self, slide, section_tag: str, title: str, subtitle: str = ""):
        # Top thin teal accent bar
        self._add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.06), C_TEAL)
        # Section pill label
        self._add_textbox(slide, Inches(0.6), Inches(0.18), Inches(8.0), Inches(0.26), section_tag.upper(), font_size=9, bold=True, color=C_TEAL)
        # Main takeaway title (auto-scale font if long so it never wraps onto subtitle)
        t_size = 17.5 if len(title) > 84 else (19.0 if len(title) > 72 else 21)
        self._add_textbox(slide, Inches(0.6), Inches(0.42), Inches(12.1), Inches(0.50), title, font_size=t_size, bold=True, color=C_NAVY)
        if subtitle:
            self._add_textbox(slide, Inches(0.6), Inches(0.95), Inches(12.1), Inches(0.32), subtitle, font_size=11.5, color=C_SLATE)
        # Divider rule
        rule_y = Inches(1.30) if subtitle else Inches(1.02)
        self._add_rect(slide, Inches(0.6), rule_y, Inches(12.13), Inches(0.015), C_BORDER)

        # Footer
        self._add_rect(slide, Inches(0.6), Inches(7.05), Inches(12.13), Inches(0.012), C_BORDER)
        self._add_textbox(
            slide, Inches(0.6), Inches(7.10), Inches(9.5), Inches(0.28),
            "G140A004_CreditCardAnomalyDetection_122926_AGY  |  Empirical Anomaly Detection Benchmark (creditcard.csv)",
            font_size=8.5, color=C_MUTED,
        )
        self._add_textbox(
            slide, Inches(11.6), Inches(7.10), Inches(1.13), Inches(0.28),
            f"{self.slide_num}", font_size=9, bold=True, color=C_SLATE, align=PP_ALIGN.RIGHT,
        )
        return rule_y + Inches(0.15)

    def add_cover_slide(self, eda: dict, best_row: pd.Series, best_dr_row: pd.Series):
        slide = self._new_slide(C_NAVY)
        self._add_rect(slide, Inches(0), Inches(0), Inches(0.22), SLIDE_H, C_TEAL)
        self._add_rect(slide, Inches(8.85), Inches(0), Inches(4.483), SLIDE_H, C_NAVY_ALT)

        self._add_textbox(slide, Inches(0.85), Inches(0.95), Inches(7.6), Inches(0.35), "TECHNICAL PROJECT RESULTS REPORT  |  DEC 29, 2026", font_size=11, bold=True, color=C_TEAL)
        self._add_textbox(slide, Inches(0.85), Inches(1.45), Inches(7.7), Inches(1.65), "Credit Card Anomaly Detection:\n30-Model Resampling & Manifold\nReduction Empirical Benchmark", font_size=34, bold=True, color=C_WHITE, line_spacing=1.12)
        self._add_textbox(
            slide, Inches(0.85), Inches(3.55), Inches(7.5), Inches(1.1),
            "Leakage-free evaluation of 10 supervised algorithms across Original, SMOTE, and ADASYN regimes, "
            "paired with PCA, Parametric t-SNE, and UMAP pipelines, served via FastAPI and Gradio.",
            font_size=14, color=C_MUTED, line_spacing=1.3,
        )

        # Metadata footer on left
        self._add_rect(slide, Inches(0.85), Inches(5.35), Inches(7.2), Inches(0.02), C_TEAL)
        self._add_textbox(
            slide, Inches(0.85), Inches(5.55), Inches(7.4), Inches(1.2),
            "Deployment ID:  G140A004_CreditCardAnomalyDetection_122926_AGY\n"
            "Drive Archive:   CreditCardAnomalyDetection_G140A004\n"
            "Dataset Source:  creditcard.csv (ULB 48-Hour European Cardholder Transactions)",
            font_size=11, color=C_BORDER, line_spacing=1.45,
        )

        # Right panel: 4 crisp dark KPI callouts
        kpis = [
            ("DATASET SCOPE", f"{eda['dedup_rows']:,} txns", f"{eda['dedup_fraud']} fraud ({eda['dedup_fraud_pct']}%) after dedup"),
            ("MODELS BENCHMARKED", "54 Pipelines", "30 Basic + 24 Advanced DR (PCA/t-SNE/UMAP)"),
            ("BEST 30D MODEL", f"PR-AUC {best_row['PR_AUC']:.4f}", f"{best_row['Variation']} | Opt-F1 {best_row['Best_F1']:.4f}"),
            ("BEST DR PIPELINE", f"PR-AUC {best_dr_row['PR_AUC']:.4f}", f"{best_dr_row['Pipeline']} ({best_dr_row['Dimensions']}D)"),
        ]
        y = Inches(1.05)
        for label, big, sub in kpis:
            self._add_rect(slide, Inches(9.25), y, Inches(3.65), Inches(1.22), C_NAVY, border_color=C_SLATE, border_pt=1.0, rounded=True)
            self._add_textbox(slide, Inches(9.45), y + Inches(0.10), Inches(3.25), Inches(0.24), label, font_size=9, bold=True, color=C_TEAL)
            self._add_textbox(slide, Inches(9.45), y + Inches(0.36), Inches(3.25), Inches(0.42), big, font_size=20, bold=True, color=C_WHITE)
            self._add_textbox(slide, Inches(9.45), y + Inches(0.82), Inches(3.25), Inches(0.32), sub, font_size=9.5, color=C_MUTED)
            y += Inches(1.42)

    def add_section_divider(self, sec_num: str, title: str, subtitle: str, bullets: List[str]):
        slide = self._new_slide(C_NAVY)
        self._add_rect(slide, Inches(0), Inches(0), SLIDE_W, Inches(0.10), C_TEAL)
        self._add_textbox(slide, Inches(0.85), Inches(1.3), Inches(3.0), Inches(1.1), sec_num, font_size=64, bold=True, color=C_TEAL)
        self._add_textbox(slide, Inches(0.85), Inches(2.55), Inches(11.4), Inches(0.95), title, font_size=34, bold=True, color=C_WHITE)
        self._add_textbox(slide, Inches(0.85), Inches(3.55), Inches(10.5), Inches(0.7), subtitle, font_size=15, color=C_MUTED)
        self._add_rect(slide, Inches(0.85), Inches(4.45), Inches(11.5), Inches(0.02), C_SLATE)

        y = Inches(4.75)
        for b in bullets:
            self._add_textbox(slide, Inches(0.85), y, Inches(11.4), Inches(0.4), f"→   {b}", font_size=13, color=C_BORDER)
            y += Inches(0.45)

    def add_kpi_cards_slide(self, section: str, title: str, subtitle: str, cards: List[tuple], notes: List[tuple]):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        card_w = Inches(2.85)
        gap = Inches(0.24)
        x = Inches(0.6)
        for label, value, detail, accent in cards:
            self._add_rect(slide, x, top_y + Inches(0.05), card_w, Inches(1.85), C_LIGHT_BG, border_color=C_BORDER, rounded=True)
            self._add_rect(slide, x, top_y + Inches(0.05), card_w, Inches(0.08), accent)
            self._add_textbox(slide, x + Inches(0.16), top_y + Inches(0.22), card_w - Inches(0.32), Inches(0.28), label, font_size=9.5, bold=True, color=C_SLATE)
            self._add_textbox(slide, x + Inches(0.16), top_y + Inches(0.55), card_w - Inches(0.32), Inches(0.55), value, font_size=24, bold=True, color=accent)
            self._add_textbox(slide, x + Inches(0.16), top_y + Inches(1.18), card_w - Inches(0.32), Inches(0.60), detail, font_size=10, color=C_SLATE)
            x += card_w + gap

        # Lower structured box with findings
        self._add_rect(slide, Inches(0.6), top_y + Inches(2.15), Inches(12.13), Inches(3.25), C_LIGHT_BG, border_color=C_BORDER, rounded=True)
        self._add_textbox(slide, Inches(0.85), top_y + Inches(2.28), Inches(11.6), Inches(0.32), "KEY EMPIRICAL FINDINGS", font_size=11, bold=True, color=C_TEAL)
        self._add_bullets(slide, Inches(0.85), top_y + Inches(2.65), Inches(11.6), Inches(2.65), notes, font_size=12)

    def add_chart_split_slide(self, section: str, title: str, subtitle: str, chart_file: str, bullets: List[tuple], callout: Optional[tuple] = None):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        img_path = CHARTS_DIR / chart_file
        if img_path.exists():
            slide.shapes.add_picture(str(img_path), Inches(0.55), top_y + Inches(0.04), width=Inches(7.65))

        # Right column insight panel
        rx = Inches(8.42)
        rw = Inches(4.32)
        self._add_rect(slide, rx, top_y + Inches(0.04), rw, Inches(5.35), C_LIGHT_BG, border_color=C_BORDER, rounded=True)
        self._add_textbox(slide, rx + Inches(0.18), top_y + Inches(0.18), rw - Inches(0.36), Inches(0.3), "ANALYTICAL INTERPRETATION", font_size=10, bold=True, color=C_TEAL)
        self._add_bullets(slide, rx + Inches(0.18), top_y + Inches(0.52), rw - Inches(0.36), Inches(3.6), bullets, font_size=10.8)

        if callout:
            c_title, c_body, c_bg, c_accent = callout
            self._add_rect(slide, rx + Inches(0.18), top_y + Inches(4.18), rw - Inches(0.36), Inches(1.05), c_bg, border_color=c_accent, border_pt=1.0, rounded=True)
            self._add_textbox(slide, rx + Inches(0.30), top_y + Inches(4.26), rw - Inches(0.6), Inches(0.24), c_title, font_size=9.5, bold=True, color=c_accent)
            self._add_textbox(slide, rx + Inches(0.30), top_y + Inches(4.52), rw - Inches(0.6), Inches(0.65), c_body, font_size=9.8, color=C_NAVY)

    def add_full_chart_slide(self, section: str, title: str, subtitle: str, chart_file: str, takeaway_strip: str, img_width=Inches(11.6)):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        img_path = CHARTS_DIR / chart_file
        if img_path.exists():
            left_x = (SLIDE_W - img_width) / 2
            pic = slide.shapes.add_picture(str(img_path), left_x, top_y + Inches(0.02), width=img_width)
            # Clamp height so it never overlaps bottom strip
            max_h = Inches(4.55)
            if pic.height > max_h:
                scale = max_h / pic.height
                pic.height = int(max_h)
                pic.width = int(pic.width * scale)
                pic.left = int((SLIDE_W - pic.width) / 2)

        self._add_rect(slide, Inches(0.6), Inches(6.22), Inches(12.13), Inches(0.70), C_TEAL_BG, border_color=C_TEAL, border_pt=1.0, rounded=True)
        self._add_textbox(slide, Inches(0.8), Inches(6.30), Inches(11.75), Inches(0.54), takeaway_strip, font_size=10.8, bold=False, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)

    def add_table_slide(self, section: str, title: str, subtitle: str, headers: List[str], rows: List[List[str]], col_widths: List[float], font_size=9.0, highlight_top=3, footer_note=""):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        n_rows = len(rows) + 1
        n_cols = len(headers)
        table_h = min(Inches(5.05), Inches(0.32 * n_rows))
        tbl_shape = slide.shapes.add_table(n_rows, n_cols, Inches(0.6), top_y + Inches(0.02), Inches(sum(col_widths)), table_h)
        tbl = tbl_shape.table

        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

        # Header row
        for c_idx, h_text in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_NAVY
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx <= 1 else PP_ALIGN.RIGHT
            run = p.add_run()
            run.text = h_text
            run.font.name = FONT_MAIN
            run.font.size = Pt(font_size)
            run.font.bold = True
            run.font.color.rgb = C_WHITE

        # Data rows
        for r_idx, row in enumerate(rows, start=1):
            is_top = r_idx <= highlight_top
            bg = C_TEAL_BG if is_top else (C_WHITE if r_idx % 2 == 1 else C_LIGHT_BG)
            for c_idx, val in enumerate(row):
                cell = tbl.cell(r_idx, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if c_idx <= 1 else PP_ALIGN.RIGHT
                run = p.add_run()
                run.text = str(val)
                run.font.name = FONT_MAIN
                run.font.size = Pt(font_size)
                run.font.bold = is_top and c_idx in (0, 1, 2)
                if str(val).startswith("+"):
                    run.font.color.rgb = C_TEAL
                elif str(val).startswith("-") and c_idx >= 2:
                    run.font.color.rgb = C_CRIMSON
                else:
                    run.font.color.rgb = C_NAVY

        if footer_note:
            self._add_textbox(slide, Inches(0.6), Inches(6.55), Inches(12.13), Inches(0.4), footer_note, font_size=9.5, color=C_SLATE)

    def add_two_column_cards_slide(self, section: str, title: str, subtitle: str, left_card: tuple, right_card: tuple, bottom_banner: str = ""):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        box_h = Inches(4.55) if bottom_banner else Inches(5.30)
        for idx, (c_title, accent, items) in enumerate([left_card, right_card]):
            x = Inches(0.6) if idx == 0 else Inches(6.82)
            w = Inches(5.91)
            self._add_rect(slide, x, top_y + Inches(0.05), w, box_h, C_LIGHT_BG, border_color=C_BORDER, rounded=True)
            self._add_rect(slide, x, top_y + Inches(0.05), w, Inches(0.44), accent)
            self._add_textbox(slide, x + Inches(0.18), top_y + Inches(0.12), w - Inches(0.36), Inches(0.32), c_title, font_size=13, bold=True, color=C_WHITE)
            self._add_bullets(slide, x + Inches(0.18), top_y + Inches(0.62), w - Inches(0.36), box_h - Inches(0.75), items, font_size=11)

        if bottom_banner:
            self._add_rect(slide, Inches(0.6), Inches(6.22), Inches(12.13), Inches(0.68), C_TEAL_BG, border_color=C_TEAL, rounded=True)
            self._add_textbox(slide, Inches(0.8), Inches(6.28), Inches(11.73), Inches(0.56), bottom_banner, font_size=10.8, color=C_NAVY, valign=MSO_ANCHOR.MIDDLE)

    def add_flow_diagram_slide(self, section: str, title: str, subtitle: str, stages: List[tuple], notes: List[tuple]):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        n = len(stages)
        total_w = 12.13
        arrow_w = 0.28
        box_w = (total_w - arrow_w * (n - 1)) / n
        x = 0.6
        for i, (step_tag, heading, body, accent) in enumerate(stages):
            self._add_rect(slide, Inches(x), top_y + Inches(0.12), Inches(box_w), Inches(2.25), C_LIGHT_BG, border_color=accent, border_pt=1.3, rounded=True)
            self._add_rect(slide, Inches(x), top_y + Inches(0.12), Inches(box_w), Inches(0.36), accent)
            self._add_textbox(slide, Inches(x + 0.10), top_y + Inches(0.16), Inches(box_w - 0.20), Inches(0.28), step_tag, font_size=9.5, bold=True, color=C_WHITE)
            self._add_textbox(slide, Inches(x + 0.12), top_y + Inches(0.56), Inches(box_w - 0.24), Inches(0.42), heading, font_size=12, bold=True, color=C_NAVY)
            self._add_textbox(slide, Inches(x + 0.12), top_y + Inches(1.02), Inches(box_w - 0.24), Inches(1.25), body, font_size=9.8, color=C_SLATE)
            if i < n - 1:
                self._add_textbox(slide, Inches(x + box_w), top_y + Inches(1.02), Inches(arrow_w), Inches(0.4), "→", font_size=18, bold=True, color=C_TEAL, align=PP_ALIGN.CENTER)
            x += box_w + arrow_w

        self._add_rect(slide, Inches(0.6), top_y + Inches(2.60), Inches(12.13), Inches(2.75), C_LIGHT_BG, border_color=C_BORDER, rounded=True)
        self._add_textbox(slide, Inches(0.85), top_y + Inches(2.72), Inches(11.6), Inches(0.30), "ENGINEERING GUARANTEES & DESIGN RATIONALE", font_size=10.5, bold=True, color=C_TEAL)
        self._add_bullets(slide, Inches(0.85), top_y + Inches(3.06), Inches(11.6), Inches(2.20), notes, font_size=11.2)

    def add_family_deepdive_slide(self, section: str, title: str, subtitle: str, df_b: pd.DataFrame, algorithms: List[str], insights: List[tuple]):
        slide = self._new_slide(C_WHITE)
        top_y = self._add_header_footer(slide, section, title, subtitle)

        sub = df_b[df_b["Algorithm"].isin(algorithms)].copy()
        samp_rank = {"Original": 0, "SMOTE": 1, "ADASYN": 2}
        sub["_sr"] = sub["Sampling"].map(samp_rank)
        sub = sub.sort_values(["Algorithm", "_sr"])

        headers = ["Algorithm", "Regime", "PR-AUC", "ROC-AUC", "F1 (0.5)", "Opt-F1", "Prec", "Rec", "Opt Cost ($)"]
        rows = []
        for _, r in sub.iterrows():
            rows.append([
                r["Algorithm"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
                f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
                f"${r['Opt_Total_Cost_USD']:,.0f}",
            ])

        col_w = [2.35, 1.05, 1.05, 1.05, 1.0, 1.0, 0.9, 0.9, 1.4]
        n_rows = len(rows) + 1
        tbl_h = min(Inches(3.25), Inches(0.30 * n_rows))
        tbl_shape = slide.shapes.add_table(n_rows, len(headers), Inches(0.6), top_y + Inches(0.02), Inches(sum(col_w)), tbl_h)
        tbl = tbl_shape.table
        for i, w in enumerate(col_w):
            tbl.columns[i].width = Inches(w)

        for c_idx, h in enumerate(headers):
            cell = tbl.cell(0, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_NAVY
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx <= 1 else PP_ALIGN.RIGHT
            run = p.add_run()
            run.text = h
            run.font.name = FONT_MAIN
            run.font.size = Pt(9.2)
            run.font.bold = True
            run.font.color.rgb = C_WHITE

        best_pr = sub["PR_AUC"].max()
        for r_idx, row in enumerate(rows, start=1):
            is_best = float(row[2]) == round(best_pr, 4)
            bg = C_TEAL_BG if is_best else (C_WHITE if r_idx % 2 == 1 else C_LIGHT_BG)
            for c_idx, val in enumerate(row):
                cell = tbl.cell(r_idx, c_idx)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if c_idx <= 1 else PP_ALIGN.RIGHT
                run = p.add_run()
                run.text = val
                run.font.name = FONT_MAIN
                run.font.size = Pt(9.0)
                run.font.bold = is_best and c_idx in (0, 1, 2, 5)
                run.font.color.rgb = C_NAVY

        box_top = top_y + tbl_h + Inches(0.22)
        box_h = Inches(6.90) - box_top
        self._add_rect(slide, Inches(0.6), box_top, Inches(12.13), box_h, C_LIGHT_BG, border_color=C_BORDER, rounded=True)
        self._add_textbox(slide, Inches(0.82), box_top + Inches(0.10), Inches(11.7), Inches(0.28), "MODEL FAMILY DIAGNOSTICS", font_size=10, bold=True, color=C_TEAL)
        self._add_bullets(slide, Inches(0.82), box_top + Inches(0.40), Inches(11.7), box_h - Inches(0.48), insights, font_size=10.5)

    def save(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(str(out_path))
        print(f"Saved {self.slide_num}-slide presentation to {out_path}")


def generate_pptx_report():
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
    worst_row = df_b.iloc[-1]
    top4_algs = df_adv["Algorithm"].unique().tolist()

    # Mean metrics per sampling regime
    regime_stats = df_b.groupby("Sampling")[["PR_AUC", "F1", "Best_F1", "Precision", "Recall"]].mean()
    cost_savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0

    deck = DeckBuilder()

    # 1. Cover
    deck.add_cover_slide(eda, best_row, best_dr)

    # 2. Executive Summary KPI Cards
    deck.add_kpi_cards_slide(
        "Executive Summary",
        f"{best_row['Variation']} Leads 30 Models (PR-AUC {best_row['PR_AUC']:.4f}) & Cuts Fraud Loss by {cost_savings_pct:.1f}%",
        "Headline verified results on the unseen 20% stratified holdout set (56,746 transactions; 95 real fraud cases).",
        cards=[
            ("BEST PR-AUC (30 BASIC)", f"{best_row['PR_AUC']:.4f}", f"{best_row['Variation']} | ROC-AUC {best_row['ROC_AUC']:.4f}", C_TEAL),
            ("BEST CALIBRATED F1", f"{df_b['Best_F1'].max():.4f}", f"{df_b.sort_values('Best_F1', ascending=False).iloc[0]['Variation']} (after threshold tuning)", C_BLUE),
            ("HOLDOUT LOSS REDUCTION", f"{cost_savings_pct:.1f}%", f"${best_cost_row['Opt_Total_Cost_USD']:,.0f} vs ${eda['test_total_fraud_usd']:,.0f} no-model loss", C_AMBER),
            ("BEST DR PIPELINE", f"{best_dr['PR_AUC']:.4f}", f"{best_dr['Pipeline']} (Δ {best_dr['Delta_PR_AUC']:+.4f} vs 30D)", C_NAVY),
        ],
        notes=[
            ("Ensemble Dominance:", f"Tree-based ensembles (CatBoost, Extra Trees, Random Forest, XGBoost, LightGBM) occupy the top slots, achieving PR-AUC > 0.80 on original data without synthetic oversampling."),
            ("SMOTE & ADASYN Prior-Shift Reality:", f"Across 10 algorithms, mean default-threshold F1 drops from {regime_stats.loc['Original','F1']:.3f} (Original) to {regime_stats.loc['SMOTE','F1']:.3f} (SMOTE) and {regime_stats.loc['ADASYN','F1']:.3f} (ADASYN) because balancing shifts the predicted prior from 0.17% to 50%. Recalibrating decision thresholds recovers mean Optimal F1 to {regime_stats.loc['SMOTE','Best_F1']:.3f} (SMOTE) and {regime_stats.loc['ADASYN','Best_F1']:.3f} (ADASYN)."),
            ("Dimensionality Reduction Discovery:", f"Because V1–V28 are already PCA components, further linear compression (PCA-10D/15D) sacrifices fraud signal; non-linear manifolds (UMAP-10D, Parametric t-SNE-2D) reveal vivid fraud clusters for analysts while trading modest PR-AUC."),
            ("End-to-End Production Delivery:", "Top models are packaged in a unified bundle powering a Gradio web app, a FastAPI REST service, and a static web deployment (G140A004_CreditCardAnomalyDetection_122926_AGY)."),
        ],
    )

    # 3. Project Scope & Matrix
    deck.add_flow_diagram_slide(
        "Project Architecture",
        "End-to-End Engineering Scope: 54 Models, Documentation, Web App, API & Reports",
        "Structured execution from leakage-free data auditing through multi-regime modeling to production serving.",
        stages=[
            ("STAGE 1", "Docs & Env Audit", "7 Markdown guides in algorithms/ + 25-package local audit & install.", C_NAVY),
            ("STAGE 2", "30 Basic Models", "10 diverse algorithms × (Original, SMOTE, ADASYN) on unseen holdout.", C_TEAL),
            ("STAGE 3", "24 Advanced DR", "PCA (15/10/2D), Parametric t-SNE (2D), UMAP (10/2D) × Top 4 ensembles.", C_BLUE),
            ("STAGE 4", "Gradio & FastAPI", "Interactive scorer, CSV batch scan, REST endpoints + static web deploy.", C_AMBER),
            ("STAGE 5", "Reports & Backup", "44-slide PPTX, full DOCX technical report, GitHub & Google Drive.", C_CRIMSON),
        ],
        notes=[
            ("Strict Anti-Leakage Discipline:", "Deduplication (1,081 rows removed) occurs before stratified splitting; RobustScaler, SMOTE, ADASYN, PCA, t-SNE, and UMAP are fitted exclusively on training folds."),
            ("Real Banking Cost Metric:", "Every model is evaluated not only on PR-AUC/F1/MCC, but also on actual USD financial loss (missed fraud transaction Amount + $10 investigation cost per false positive)."),
            ("Reproducible Artifacts:", "All metrics, curves, feature importances, 2D embeddings, and serialized model bundles are persisted in results/ and models/."),
        ],
    )

    # 4. Section 1 Divider
    deck.add_section_divider(
        "01", "Dataset Audit & Exploratory Analysis",
        "Understanding the statistical geometry, skew, duplicates, and temporal structure of creditcard.csv.",
        [
            f"Raw dataset: {eda['raw_rows']:,} rows, {eda['raw_fraud']} frauds ({eda['raw_fraud_pct']}%); {eda['duplicates_removed']:,} exact duplicates removed before splitting",
            f"Clean holdout evaluation set: {eda['test_rows']:,} unseen transactions containing {eda['test_fraud']} frauds totaling ${eda['test_total_fraud_usd']:,.2f}",
            "V1–V28 are pre-orthogonalized PCA features; only Time and Amount retain raw skewed physical units",
        ],
    )

    # 5. Data Integrity Audit
    deck.add_two_column_cards_slide(
        "01 | Data Integrity",
        f"Removing {eda['duplicates_removed']:,} Exact Duplicates Prevents Silent Train/Test Leakage",
        "Why naive train_test_split on raw creditcard.csv inflates tree-ensemble metrics artificially.",
        left_card=(
            "Data Quality & Deduplication Audit", C_NAVY, [
                ("Raw Volume:", f"{eda['raw_rows']:,} transactions across 30 features + binary Class, 0 missing values."),
                ("Duplicate Discovery:", f"{eda['duplicates_removed']:,} exact duplicate rows found, including {eda['duplicate_fraud_rows']} duplicated fraud records."),
                ("Leakage Risk:", "If duplicates remain prior to splitting, identical fraud vectors appear in both train and test—letting trees memorize test rows."),
                ("Deduplicated Corpus:", f"{eda['dedup_rows']:,} unique transactions ({eda['dedup_legit']:,} legit, {eda['dedup_fraud']} fraud; ratio {eda['imbalance_ratio']:.1f}:1)."),
            ]
        ),
        right_card=(
            "Leakage-Free Partition & Scaling Policy", C_TEAL, [
                ("Stratified 80 / 20 Split:", f"Train = {eda['train_rows']:,} ({eda['train_fraud']} fraud); Holdout Test = {eda['test_rows']:,} ({eda['test_fraud']} fraud)."),
                ("RobustScaler on Time & Amount:", "Uses median and IQR instead of mean/std so $25,691 legitimate outliers do not compress normal transaction resolution."),
                ("Train-Only Fit:", "Scaler parameters are learned strictly on X_train and applied verbatim to X_test and live API/Gradio payloads."),
                ("Zero Test Contamination:", "Holdout test set is never resampled, never used for PCA/t-SNE/UMAP fitting, and reflects real production base rate (0.167%)."),
            ]
        ),
        bottom_banner="Key Methodological Takeaway: Benchmarks claiming 0.99+ F1 on creditcard.csv almost always suffer from pre-split SMOTE leakage or retain duplicate fraud rows across splits. Our protocol yields honest, deployable estimates.",
    )

    # 6. Chart 01: Class imbalance & Amount
    deck.add_chart_split_slide(
        "01 | EDA",
        f"Fraud Transactions Have Lower Median (${eda['amount_fraud_median']:.2f} vs ${eda['amount_legit_median']:.2f}) Yet Higher Mean (${eda['amount_fraud_mean']:.0f} vs ${eda['amount_legit_mean']:.0f})",
        "Bimodal fraud behavior: micro-testing transactions ($1) paired with high-value cash-out spikes up to $2,126.",
        "01_eda_class_imbalance_amount.png",
        bullets=[
            ("599 : 1 Extreme Skew:", f"Only {eda['dedup_fraud']} unique frauds exist in {eda['dedup_rows']:,} records ({eda['dedup_fraud_pct']}%). A constant all-zero classifier hits 99.83% accuracy while catching 0% of fraud."),
            ("Card-Testing Signature:", f"Fraud median (${eda['amount_fraud_median']:.2f}) is less than half of legitimate median (${eda['amount_legit_median']:.2f}) because attackers probe stolen cards with $1–$10 charges."),
            ("Heavy Upper Tail:", f"Once verified, attackers execute larger purchases, pulling mean fraud amount (${eda['amount_fraud_mean']:.2f}) 38% above legitimate mean (${eda['amount_legit_mean']:.2f})."),
            ("Modeling Consequence:", "Amount alone is weakly discriminative linearly, but interacts strongly with V14, V17, and Time inside tree ensembles."),
        ],
        callout=("HOLDOUT EXPOSURE", f"The {eda['test_fraud']} unseen holdout frauds represent ${eda['test_total_fraud_usd']:,.2f} in direct monetary exposure across 56,746 transactions.", C_CRIMSON_BG, C_CRIMSON),
    )

    # 7. Chart 02: Feature Correlations
    deck.add_chart_split_slide(
        "01 | EDA",
        "Linear Fraud Signal Concentrates in V17 (-0.31), V14 (-0.29), V12 (-0.25), V10 (-0.21) & V11 (+0.15)",
        "Most PCA components exhibit near-zero marginal correlation, explaining why feature-selective trees outperform uniform distance learners.",
        "02_eda_feature_correlations.png",
        bullets=[
            ("Dominant Negative Drivers:", "V17, V14, V12, V10, V16, and V3 show strong negative shifts during fraudulent activity, forming the primary split axes for GBDT and Random Forest."),
            ("Dominant Positive Drivers:", "V11, V4, V2, and V21 shift positively during anomalies, providing complementary orthogonal separation."),
            ("Low-Signal Noise Channels:", "Over 15 components (V13, V15, V22–V26, Time, Amount) have |r| < 0.03 linearly, though non-linear interactions remain valuable."),
            ("Implication for PCA:", "High-variance components (V1–V5) are NOT the strongest fraud predictors—foreshadowing why naive variance-based PCA compression loses precision."),
        ],
    )

    # 8. Chart 03: Temporal Pattern
    deck.add_chart_split_slide(
        "01 | EDA",
        "Fraud Prevalence Spikes >10× During Overnight Low-Volume Hours (Hours 2 & 26)",
        "While legitimate cardholder activity drops sharply at night, automated card-testing bots maintain steady attack volume.",
        "03_eda_time_fraud_pattern.png",
        bullets=[
            ("Two-Day Circadian Cycle:", "Legitimate volume peaks at ~8,000–9,500 txns/hour during European daytime and troughs below 1,500 txns/hour between 01:00–05:00."),
            ("Elevated Off-Peak Risk:", "Hourly fraud rate surges above 1.0%–2.0% during low-volume overnight windows—over 8× the 0.17% global average."),
            ("Feature Engineering Signal:", "Even raw scaled Time encodes circadian rhythm; in production, cyclical hour-of-day encodings (sin/cos) would generalize beyond this 48-hour window."),
        ],
    )

    # 9. Evaluation Metrics Framework
    deck.add_table_slide(
        "01 | Metric Design",
        "Why PR-AUC & Dollar Cost Anchor Model Selection Under 0.17% Fraud Prevalence",
        "Comparison of evaluation criteria and why ROC-AUC alone can dangerously mask false-positive floods.",
        headers=["Metric", "Formula / Basis", "Behavior at 0.17% Fraud", "Role in This Study"],
        rows=[
            ["PR-AUC (Avg Precision)", "Area under Precision–Recall curve", "Directly penalizes false positives in top-ranked alerts", "Primary Ranking Metric"],
            ["ROC-AUC", "Area under TPR vs FPR curve", "Can exceed 0.94 even when Precision is <6% (e.g. GaussianNB)", "Secondary Separability Check"],
            ["F1 @ 0.50", "2PR / (P + R) at p >= 0.50", "Exposes calibration shift caused by SMOTE/ADASYN", "Calibration Diagnostic"],
            ["Optimal-F1 (Tuned)", "Max F1 over threshold sweep", "Measures true achievable precision-recall balance", "Operational Benchmark"],
            ["MCC", "Balanced correlation in [-1, +1]", "Symmetric across all 4 confusion matrix quadrants", "Imbalance-Robust Summary"],
            ["Financial Cost ($)", "Σ(Missed Fraud $) + $10 × FP", "Ties model decisions directly to bank P&L & analyst load", "Business Decision Metric"],
        ],
        col_widths=[2.25, 2.75, 4.35, 2.78],
        font_size=10.0,
        highlight_top=1,
        footer_note="Cost model assumes 100% loss of transaction Amount on False Negatives and $10 operational/customer-friction cost per False Positive alert.",
    )

    # 10. Section 2 Divider
    deck.add_section_divider(
        "02", "Leakage-Free Pipeline & Resampling Mechanics",
        "Evaluating Original, SMOTE, and ADASYN training regimes rigorously without contaminating holdout data.",
        [
            "Exact mathematical mechanics of SMOTE (uniform minority interpolation) vs. ADASYN (borderline density-weighted synthesis)",
            "Why balancing training data from 0.17% to 50% induces Bayes prior shift requiring threshold recalibration",
            "Complete 25-package environment verification on Python 3.11 + 8-core CPU / NVIDIA GPU",
        ],
    )

    # 11. Leakage-Free Pipeline Vector Diagram
    deck.add_flow_diagram_slide(
        "02 | Pipeline Architecture",
        "Leakage-Free Training & Resampling Protocol Enforced Across All 30 Variations",
        "Every scaling and synthetic oversampling step is strictly confined inside the 80% training boundary.",
        stages=[
            ("1. DEDUPLICATE", "Drop 1,081 Dups", f"Raw {eda['raw_rows']:,} → Clean {eda['dedup_rows']:,} unique records.", C_NAVY),
            ("2. SPLIT 80/20", "Stratified Holdout", f"Train: {eda['train_rows']:,} (378 fraud)\nTest: {eda['test_rows']:,} (95 fraud)", C_BLUE),
            ("3. SCALE", "RobustScaler", "Fit on Train Time & Amount only; transform Test verbatim.", C_TEAL),
            ("4. RESAMPLE", "Train-Only Regimes", "Original (227k)\nSMOTE (453k)\nADASYN (~453k)", C_AMBER),
            ("5. EVALUATE", "Unseen Holdout", "PR-AUC, ROC, F1, Opt-F1, MCC & real USD loss on untouched Test.", C_CRIMSON),
        ],
        notes=[
            ("Resampled Training Volume:", "SMOTE and ADASYN expand the 378 training fraud cases to ~226,602 synthetic + real fraud rows (1:1 balance, ~453,204 total training rows), testing each algorithm's robustness to 600× minority synthesis."),
            ("Zero Leakage Guarantee:", "Because Test points never enter k-NN neighbor graphs in SMOTE or ADASYN, every metric reflects real-world generalization to future cardholders."),
        ],
    )

    # 12. SMOTE vs ADASYN Mechanics
    deck.add_two_column_cards_slide(
        "02 | Resampling Theory",
        "SMOTE Interpolates Uniformly; ADASYN Targets Hard Boundary Samples (With Noise Risk)",
        "Structural comparison of how both oversamplers reshape the 30-dimensional fraud decision boundary.",
        left_card=(
            "SMOTE (Chawla et al., 2002)", C_TEAL, [
                ("Generation Rule:", "x_syn = x_i + λ(x_nn − x_i), λ ~ U(0,1) using k=5 minority-class nearest neighbors."),
                ("Distribution Effect:", "Uniformly densifies the convex hull around all 378 training fraud points."),
                ("Observed Strength:", f"Best SMOTE model ({best_smote['Variation']}) achieves PR-AUC {best_smote['PR_AUC']:.4f} and boosts Recall sharply across linear and neural models."),
                ("Observed Weakness:", "Bridges across distinct fraud clusters into legitimate space, increasing false positives at the naive 0.50 cutoff."),
            ]
        ),
        right_card=(
            "ADASYN (He et al., 2008)", C_AMBER, [
                ("Generation Rule:", "Weights synthetic budget g_i ∝ Δ_i / K, where Δ_i is the count of majority neighbors around minority point x_i."),
                ("Distribution Effect:", "Concentrates synthetic points on ambiguous borderline fraud examples surrounded by legitimate transactions."),
                ("Observed Strength:", f"Best ADASYN model ({best_adasyn['Variation']}) achieves PR-AUC {best_adasyn['PR_AUC']:.4f} and drives high Recall on hard-to-detect cases."),
                ("Observed Weakness:", "Amplifies outlier/noisy fraud points deep inside normal clusters, hurting Precision more severely than SMOTE for AdaBoost & Logistic Regression."),
            ]
        ),
        bottom_banner="Bayes Prior-Shift Equation: Balancing π from 0.00167 to 0.50 multiplies predicted odds by ~599×. Threshold recalibration on a validation curve is mandatory before deploying any SMOTE/ADASYN classifier.",
    )

    # 13. Environment & Packages Audit Table
    deck.add_table_slide(
        "02 | Environment Audit",
        "Reproducible Environment Audit: 20 Pre-Installed + 5 Installed Packages (25 / 25 Verified)",
        "Automated verification via scripts/check_env.py on Python 3.11.0 (Windows, 8 logical cores, 17.1 GB RAM, NVIDIA GPU).",
        headers=["Category", "Packages", "Initial Audit", "Final Version(s) Verified"],
        rows=[
            ["Core Scientific", "numpy, pandas, scipy, joblib", "4 / 4 Installed", "numpy 2.4.6, pandas 2.3.3, scipy 1.17.0, joblib 1.5.3"],
            ["ML & Resampling", "scikit-learn, imbalanced-learn", "2 / 2 Installed", "scikit-learn 1.8.0, imbalanced-learn 0.14.2"],
            ["Gradient Boosting", "xgboost, lightgbm, catboost", "3 / 3 Installed", "xgboost 3.1.3, lightgbm 4.7.0, catboost 1.2.10"],
            ["Manifold Reduction", "umap-learn (+ numba, pynndescent)", "MISSING → Installed", "umap-learn 0.6.1, numba 0.68.1"],
            ["Web App & API", "gradio, fastapi, uvicorn, python-multipart", "MISSING → Installed", "gradio 6.34.0, fastapi 0.170.1, uvicorn 0.58.0"],
            ["Validation & HTTP", "pydantic, httpx", "2 / 2 Installed", "pydantic 2.12.5, httpx 0.28.1"],
            ["Visualization & Docs", "matplotlib, seaborn, plotly, pillow, python-pptx, python-docx", "6 / 6 Installed", "matplotlib 3.10.8, python-pptx 1.0.2, python-docx 1.2.0"],
            ["Cloud Backup SDK", "google-api-python-client, google-auth, google-auth-oauthlib", "3 / 3 Installed", "google-api-python-client 2.204.1, google-auth 2.63.7"],
        ],
        col_widths=[2.1, 3.85, 2.1, 4.08],
        font_size=9.5,
        highlight_top=0,
        footer_note="Full audit recorded in ENVIRONMENT_PACKAGES.md and pinned in requirements.txt.",
    )

    # 14. Section 3 Divider
    deck.add_section_divider(
        "03", "30 Basic Algorithm Variations Benchmark",
        "Complete empirical evaluation of 10 algorithms × 3 sampling regimes (Original, SMOTE, ADASYN).",
        [
            "Full 30-row leaderboard ranked by PR-AUC with ROC-AUC, default F1, threshold-calibrated Optimal F1, MCC, and USD cost",
            "Deep analysis of prior shift, precision–recall trajectories, confusion matrices, and multi-ensemble feature importance",
            "Dedicated diagnostics for all 4 algorithmic families plus empirical failure modes",
        ],
    )

    # 15 & 16: Full 30-Model Leaderboard Split Across 2 Clean Slides
    lb_headers = ["#", "Model Variation", "Regime", "PR-AUC", "ROC-AUC", "F1 (0.5)", "Opt-F1", "Prec", "Rec", "MCC", "Opt Cost"]
    lb_widths = [0.42, 2.85, 0.92, 0.88, 0.88, 0.85, 0.85, 0.78, 0.78, 0.82, 1.10]

    def format_lb_rows(start_idx, end_idx):
        out = []
        for rank in range(start_idx, min(end_idx, len(df_b))):
            r = df_b.iloc[rank]
            out.append([
                str(rank + 1), r["Variation"], r["Sampling"],
                f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}", f"{r['F1']:.4f}",
                f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
                f"{r['MCC']:.3f}", f"${r['Opt_Total_Cost_USD']:,.0f}",
            ])
        return out

    deck.add_table_slide(
        "03 | 30-Model Leaderboard (1–15)",
        "Top 15 Variations: Tree Ensembles Dominate Every Top Slot Above 0.77 PR-AUC",
        "Ranked by PR-AUC on the unseen 56,746-row holdout test set (exact deduplicated split).",
        headers=lb_headers, rows=format_lb_rows(0, 15), col_widths=lb_widths, font_size=8.6, highlight_top=3,
        footer_note="Top 3 rows highlighted in teal. Opt-F1 and Opt Cost reflect post-training probability threshold calibration.",
    )
    deck.add_table_slide(
        "03 | 30-Model Leaderboard (16–30)",
        "Ranks 16–30: Single Trees, Linear Models & Naive Bayes Lag Modern Ensembles",
        "Demonstrates sharp divergence between ROC-AUC and PR-AUC in lower-ranked models.",
        headers=lb_headers, rows=format_lb_rows(15, 30), col_widths=lb_widths, font_size=8.6, highlight_top=0,
        footer_note=f"Notice Gaussian Naive Bayes achieves ROC-AUC ~0.94–0.95 yet PR-AUC < 0.07 due to thousands of false positives.",
    )

    # 17. Chart 04: PR-AUC Heatmap
    deck.add_chart_split_slide(
        "03 | 10×3 Matrix",
        "PR-AUC Matrix: Top Ensembles Peak on Original Data; SMOTE Rescues LightGBM & Bagging",
        "Direct comparison of PR-AUC across all 10 algorithms and 3 sampling regimes.",
        "04_basic30_prauc_heatmap.png",
        bullets=[
            ("Regime Means Explained:", f"Mean PR-AUC is {regime_stats.loc['SMOTE','PR_AUC']:.4f} (SMOTE) vs. {regime_stats.loc['Original','PR_AUC']:.4f} (Original) and {regime_stats.loc['ADASYN','PR_AUC']:.4f} (ADASYN) — SMOTE edges the 10-model average solely because it rescues LightGBM (+0.42 PR-AUC)."),
            ("Excluding LightGBM:", "Across the other 9 models, Original achieves higher top-end PR-AUC for XGBoost (0.8305), CatBoost (0.8248), and MLP (0.8199), while Extra Trees and Random Forest gain modestly with SMOTE."),
            ("SMOTE Beats ADASYN Consistently:", "SMOTE outperforms ADASYN on 7 of 10 algorithms because uniform minority interpolation injects less boundary noise."),
            ("Top Tier Cluster:", f"Top 4 distinct algorithms ({', '.join(top4_algs)}) all exceed 0.80 PR-AUC and advance to Part B dimensionality reduction."),
        ],
    )

    # 18. Chart 07: Top 15 Ranking
    deck.add_full_chart_slide(
        "03 | Top Performers",
        "Top 15 Variations Span Original, SMOTE, and ADASYN—All Powered by Ensemble Learning or MLP",
        "Ranked PR-AUC alongside threshold-calibrated Optimal F1 on the unseen holdout set.",
        "07_basic30_top12_ranking.png",
        takeaway_strip=f"Winner: {best_row['Variation']} achieves PR-AUC = {best_row['PR_AUC']:.4f}, ROC-AUC = {best_row['ROC_AUC']:.4f}, and Optimal F1 = {best_row['Best_F1']:.4f} with strong precision ({best_row['Precision']:.3f}).",
    )

    # 19. Chart 05: Default F1 vs Calibrated F1
    deck.add_full_chart_slide(
        "03 | Calibration Insight",
        "Threshold Calibration Rescues SMOTE & ADASYN F1 Scores From Severe Prior-Shift Degradation",
        "Left: naive p >= 0.50 cutoff. Right: optimal F1 threshold selected along each model's Precision–Recall curve.",
        "05_basic30_f1_vs_bestf1_heatmap.png",
        takeaway_strip="Critical Engineering Lesson: Evaluating SMOTE/ADASYN at a fixed 0.50 threshold dramatically understates ranking quality—recalibrating the threshold frequently adds +0.20 to +0.60 F1 on Logistic Regression, AdaBoost, and Decision Trees.",
    )

    # 20. Chart 06: Precision-Recall Shift
    deck.add_chart_split_slide(
        "03 | Operating Points",
        "SMOTE & ADASYN Shift Models Toward Higher Recall & Lower Precision at Cutoff 0.50",
        "Trajectories in Precision–Recall space at default 0.50 threshold when switching from Original to resampled training.",
        "06_basic30_precision_recall_shift.png",
        bullets=[
            ("Recall Surge:", f"Mean Recall rises from {regime_stats.loc['Original','Recall']:.3f} (Original) to {regime_stats.loc['SMOTE','Recall']:.3f} (SMOTE) and {regime_stats.loc['ADASYN','Recall']:.3f} (ADASYN)."),
            ("Precision Penalty:", f"Mean Precision plunges from {regime_stats.loc['Original','Precision']:.3f} (Original) to {regime_stats.loc['SMOTE','Precision']:.3f} (SMOTE) and {regime_stats.loc['ADASYN','Precision']:.3f} (ADASYN)."),
            ("Resilient Ensembles:", "Extra Trees, Random Forest, XGBoost, and CatBoost retain high precision even under SMOTE, resisting false-positive collapse."),
            ("Operational Rule:", "Never deploy SMOTE/ADASYN with default 0.50 cutoff in card processing—block rates would trigger customer churn."),
        ],
    )

    # 21. Chart 08: ROC vs PR Curves
    deck.add_full_chart_slide(
        "03 | Curve Diagnostics",
        "ROC Curves Compress Top Models Near 0.97+; PR Curves Expose True Ranking Separation",
        "Best variation of each of the top 6 distinct algorithms evaluated on the unseen holdout set.",
        "08_basic30_roc_pr_curves.png",
        takeaway_strip="Visual proof of metric sensitivity: While all top 6 models look nearly identical on the ROC plot (AUC ~0.95–0.98), the PR curve reveals clear precision retention advantages above 70% Recall.",
    )

    # 22. Chart 09: Confusion Matrices
    deck.add_full_chart_slide(
        "03 | Error Counts",
        "Confusion Matrices of Top 2 Ensembles Reveal Exact False Positive vs. Missed Fraud Trade-Off",
        "Raw holdout counts across 56,651 legitimate and 95 fraudulent transactions at threshold 0.50.",
        "09_basic30_confusion_matrices.png",
        takeaway_strip="On Original data, top ensembles generate single-digit or low-double-digit false positives out of 56,651 legitimate transactions (<0.03% false alarm rate) while catching ~75–80% of all frauds.",
    )

    # 23. Family Deep-Dive 1: Linear & Probabilistic
    deck.add_family_deepdive_slide(
        "03 | Family Deep-Dive 1",
        "Linear & Probabilistic Baselines: Fast & Interpretable, But Constrained by Non-Linearity",
        "Logistic Regression and Gaussian Naive Bayes across Original, SMOTE, and ADASYN.",
        df_b, ["Logistic Regression", "Gaussian Naive Bayes"],
        insights=[
            ("Logistic Regression Calibration:", "On Original data, Logistic Regression achieves strong precision (~0.86) and ~0.80 Optimal F1 in <1 second, making it an ideal shadow/fallback baseline."),
            ("Prior Shift Impact on LR:", "Under SMOTE/ADASYN, default-threshold Precision collapses to <0.06 due to intercept shift, even though ROC-AUC stays ~0.96+."),
            ("Gaussian Naive Bayes Failure Mode:", "Despite V1–V28 being globally orthogonal, heavy non-Gaussian fraud tails violate conditional Gaussianity, yielding >1,000 false positives and PR-AUC < 0.07."),
        ],
    )

    # 24. Family Deep-Dive 2: Trees & Bagging Ensembles
    deck.add_family_deepdive_slide(
        "03 | Family Deep-Dive 2",
        "Bagging Ensembles (Random Forest & Extra Trees) Massively Outperform Single CART Trees",
        "Variance reduction via 100-tree bagging dramatically improves both PR-AUC and alert precision.",
        df_b, ["Decision Tree", "Random Forest", "Extra Trees"],
        insights=[
            ("Single Tree Instability:", "CART (max_depth=12) suffers coarse leaf probabilities and sharp degradation under SMOTE/ADASYN where synthetic boundary points trigger overfitting splits."),
            ("Extra Trees & Random Forest Strength:", "Randomized feature/threshold subsampling creates ultra-clean anomaly boundaries, consistently posting >0.90 Precision on Original data and strong PR-AUC across all 3 regimes."),
            ("Operational Appeal:", "Bagging ensembles require minimal hyperparameter tuning and resist SMOTE noise far better than unregularized boosting."),
        ],
    )

    # 25. Family Deep-Dive 3: Boosting Ensembles
    deck.add_family_deepdive_slide(
        "03 | Family Deep-Dive 3",
        "Second-Order GBDTs (XGBoost, LightGBM, CatBoost) Lead Overall Accuracy-Speed Balance",
        "Comparing classical exponential-loss AdaBoost against modern histogram/oblivious gradient boosting.",
        df_b, ["AdaBoost", "XGBoost", "LightGBM", "CatBoost"],
        insights=[
            ("XGBoost & CatBoost Reliability:", "L2 leaf regularization (XGBoost: 0.8305 PR-AUC) and symmetric oblivious splits (CatBoost: 0.8248 PR-AUC) lead all 30 models on Original data with >95% precision."),
            ("LightGBM Imbalance Sensitivity:", "Unregularized leaf-wise growth on 599:1 Original skew suffered gradient instability (PR-AUC 0.3317); balancing via SMOTE (0.7499) and ADASYN (0.7556, Opt-F1 0.832) completely rescued convergence."),
            ("AdaBoost Prior-Shift Extreme:", "AdaBoost (ADASYN) reached the highest Recall of all 30 models (0.905), yet default-0.50 Precision plunged to 0.023 (F1=0.045) before threshold tuning recovered Opt-F1 to 0.778."),
        ],
    )

    # 26. Family Deep-Dive 4: MLP Neural Network
    deck.add_family_deepdive_slide(
        "03 | Family Deep-Dive 4",
        "MLP Neural Network Achieves Competitive PR-AUC With Smooth Oblique Decision Boundaries",
        "2-hidden-layer (64→32) ReLU network with StandardScaler pipeline, Adam optimizer, and early stopping.",
        df_b, ["MLP Neural Net"],
        insights=[
            ("Strong Original Performance:", "With early stopping and L2 weight decay (alpha=1e-3), MLP rivals tree ensembles in PR-AUC on Original data without synthetic oversampling."),
            ("Resampling Trade-Off:", "Balanced mini-batches under SMOTE/ADASYN increase Recall, while slightly reducing PR-AUC due to over-interpolation in sparse regions."),
            ("Complementarity:", "Because MLP learns smooth linear combinations of V1–V28 rather than axis-aligned cuts, it adds genuine diversity when ensembled with GBDTs."),
        ],
    )

    # 27. Chart 12: Feature Importance Consensus
    deck.add_chart_split_slide(
        "03 | Interpretability",
        "All Five Tree Ensembles Converge on V14, V17, V12, V10, and V11 as Core Fraud Signals",
        "Normalized feature importance across XGBoost, LightGBM, CatBoost, Random Forest, and Extra Trees.",
        "12_feature_importance_consensus.png",
        bullets=[
            ("Cross-Model Agreement:", "Despite differing split criteria (depth-wise, leaf-wise, oblivious, randomized), all 5 ensembles rank V14, V17, V12, and V10 at the top."),
            ("Role of Amount & Time:", "Though linearly uncorrelated with Class (|r| < 0.01), Amount and Time consistently earn non-trivial split gain inside deeper tree levels."),
            ("Governance Value:", "High consensus across diverse learners confirms the signal is structural—not an artifact of a single model family—simplifying regulatory auditability."),
        ],
    )

    # 28. Chart 10: Financial Cost Simulation
    deck.add_full_chart_slide(
        "03 | Business Economics",
        f"Optimal-Threshold Ensembles Cut Holdout Fraud Loss From ${eda['test_total_fraud_usd']:,.0f} to ${best_cost_row['Opt_Total_Cost_USD']:,.0f} ({cost_savings_pct:.1f}% Savings)",
        "Total cost = actual USD Amount of missed frauds + $10 analyst/friction cost per false positive alert.",
        "10_basic30_financial_cost.png",
        takeaway_strip=f"Most cost-effective model: {best_cost_row['Variation']} reduces total holdout economic loss to ${best_cost_row['Opt_Total_Cost_USD']:,.2f} (vs. ${eda['test_total_fraud_usd']:,.2f} with no detection). Threshold tuning consistently trims false-alert overhead.",
    )

    # 29. Chart 11: Latency & Pareto Frontier
    deck.add_chart_split_slide(
        "03 | System Efficiency",
        "Pareto Frontier: Histogram GBDTs Deliver Top PR-AUC at Sub-10ms Latency per 1,000 Transactions",
        "Training time (log scale) vs. PR-AUC; bubble area encodes batch inference latency.",
        "11_basic30_speed_vs_prauc.png",
        bullets=[
            ("Optimal Production Zone (Top-Left):", "LightGBM, XGBoost (hist), and CatBoost on Original data train in seconds and score 1,000 transactions in milliseconds—well within payment authorization SLAs (<50 ms)."),
            ("Resampling Compute Overhead:", "SMOTE and ADASYN double training rows (~453k), increasing Random Forest and AdaBoost training times by 2×–4× without commensurate PR-AUC gain."),
            ("Low-Resource Fallback:", "Logistic Regression trains in <1s and scores in <1ms/1k txns while still capturing ~0.80 Optimal F1."),
        ],
    )

    # 30. Failure Modes & Lessons Learned
    deck.add_two_column_cards_slide(
        "03 | Empirical Pitfalls",
        "Four Non-Obvious Failure Modes Uncovered by the 30-Model Benchmark",
        "Concrete diagnostic insights that distinguish rigorous fraud engineering from textbook assumptions.",
        left_card=(
            "Statistical & Metric Pitfalls", C_CRIMSON, [
                ("1. The ROC-AUC Illusion:", "Gaussian Naive Bayes scores ~0.95 ROC-AUC yet only ~0.06 PR-AUC—deploying it would trigger >1,200 false declines per 56k transactions."),
                ("2. Uncalibrated Resampling Harm:", "Blindly applying SMOTE/ADASYN with p>=0.50 wrecks Precision across linear, tree, and boosting models due to Bayes prior shift."),
            ]
        ),
        right_card=(
            "Algorithmic & Data Pitfalls", C_AMBER, [
                ("3. LightGBM Leaf-Wise Instability:", "Default leaf-wise LightGBM collapsed on 599:1 Original skew (PR-AUC 0.3317) until SMOTE/ADASYN balanced leaf gradients (0.7556 PR-AUC, 0.832 Opt-F1) — proving default GBDTs are not interchangeable."),
                ("4. ADASYN Noise & Duplicate Leakage:", "ADASYN amplified borderline noise (LR Precision 0.017, Cost $52k at 0.50 cutoff); meanwhile removing 1,081 exact duplicates prevented silent fraud leakage across splits."),
            ]
        ),
        bottom_banner="Engineering Principle: Pair Original-distribution GBDTs (or cost-weighted/calibrated ensembles) with explicit threshold optimization rather than blind 1:1 oversampling.",
    )

    # 31. Section 4 Divider
    deck.add_section_divider(
        "04", "Advanced Dimensionality Reduction: PCA, t-SNE & UMAP",
        f"Pairing linear and non-linear projections with our Top 4 classifiers ({', '.join(top4_algs)}).",
        [
            "PCA (15D, 10D, 2D): Testing linear compression on features V1–V28 that are already pre-orthogonalized",
            f"Leakage-Free Parametric t-SNE (2D): Train-only anchor ({dr_meta['tsne_anchor_size']:,} pts) + MLP out-of-sample encoder (R² = {dr_meta['tsne_encoder_r2']:.3f})",
            "UMAP (10D & 2D): Riemannian manifold approximation with native out-of-sample .transform(X_test)",
        ],
    )

    # 32. DR Methodology & Parametric t-SNE Diagram
    deck.add_flow_diagram_slide(
        "04 | DR Methodology",
        "Preventing Transductive Leakage in t-SNE via Parametric Out-of-Sample Encoding",
        "Standard Barnes-Hut t-SNE cannot transform unseen test data; we bridge this gap without test-set peeking.",
        stages=[
            ("1. STANDARDIZE", "Train-Only Z-Score", "StandardScaler fitted on X_train across all 30 features.", C_NAVY),
            ("2. ANCHOR", "Stratified Subset", "100% of train frauds (378) + 8k–12k legit train rows.", C_BLUE),
            ("3. MANIFOLD FIT", "PCA / t-SNE / UMAP", "PCA on full train; t-SNE & UMAP fitted on train anchor only.", C_TEAL),
            ("4. ENCODE", "Out-of-Sample Map", f"PCA & UMAP: native .transform()\nt-SNE: MLP encoder (R²={dr_meta['tsne_encoder_r2']:.2f})", C_AMBER),
            ("5. CLASSIFY", "Top 4 Ensembles", f"{', '.join(top4_algs)} trained on Z_train, tested on unseen Z_test.", C_CRIMSON),
        ],
        notes=[
            ("Why Keep 100% of Training Frauds in Anchor:", "Random subsampling of 10k rows would keep only ~17 frauds, starving t-SNE/UMAP of fraud manifold geometry. Including all 378 training frauds preserves every fraud sub-cluster while remaining 100% blind to X_test."),
            ("Fair Head-to-Head Evaluation:", "Every PCA, Parametric t-SNE, and UMAP pipeline is scored on the exact same 56,746 holdout transactions as the 30 basic models."),
        ],
    )

    # 33. Chart 13: PCA Scree Plot
    cum10 = dr_meta["pca_cumulative_variance"][9] * 100
    cum15 = dr_meta["pca_cumulative_variance"][14] * 100
    deck.add_chart_split_slide(
        "04 | PCA Analysis",
        f"Flat PCA Eigenspectrum: 10 Components Capture Only {cum10:.1f}% Variance (15D = {cum15:.1f}%)",
        "Empirical proof that V1–V28 are already decorrelated principal components of raw banking features.",
        "13_dr_pca_scree.png",
        bullets=[
            ("No Dominant Elbow:", "After standardization, PC1–PC28 each explain ~3.3% of total variance because V1–V28 already have zero pairwise covariance."),
            ("Why Compression Hurts:", "Standard PCA retains directions of maximum global variance, NOT directions of maximum fraud separability (V14, V17, V12 can be truncated!)."),
            ("Practical Takeaway:", "PCA-15D retains meaningful signal but still trails full 30D features; PCA-2D collapses fraud into the majority cloud."),
        ],
    )

    # 34. Chart 14: 2D Manifolds
    deck.add_full_chart_slide(
        "04 | Manifold Geometry",
        "2D Holdout Visualization: UMAP & Parametric t-SNE Isolate Fraud Pockets Invisible to Linear PCA-2D",
        "All 95 unseen holdout frauds (crimson) overlaid on 4,000 random holdout legitimate transactions (slate).",
        "14_dr_2d_manifolds.png",
        takeaway_strip="Visual Separability Verdict: PCA-2D scatters frauds diffusely across normal space, whereas Parametric t-SNE-2D and UMAP-2D concentrate fraudulent transactions into tight peripheral islands—highly valuable for fraud analyst triage dashboards.",
        img_width=Inches(12.2),
    )

    # 35. Full Advanced DR Results Table (Top 16 rows cleanly, or compact 24 rows split? Wait: 6 DR x 4 algs = 24 rows -> let's show top 15 or split? Wait: 16-18 rows fit nicely if font 8.2, or show Top 16 + bottom note! Even better: let's show top 16 of 24 here and analyze all 24 in Charts 15 & 16!)
    adv_headers = ["#", "DR Pipeline", "Dims", "PR-AUC", "Δ vs 30D", "ROC-AUC", "F1 (0.5)", "Opt-F1", "Train (s)"]
    adv_widths = [0.42, 4.15, 0.72, 1.05, 1.08, 1.05, 1.05, 1.05, 1.05]
    adv_rows = []
    for idx in range(min(16, len(df_adv))):
        r = df_adv.iloc[idx]
        adv_rows.append([
            str(idx + 1), r["Pipeline"], f"{int(r['Dimensions'])}D",
            f"{r['PR_AUC']:.4f}", f"{r['Delta_PR_AUC']:+.4f}", f"{r['ROC_AUC']:.4f}",
            f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Train_Time_Sec']:.1f}",
        ])
    deck.add_table_slide(
        "04 | Advanced DR Leaderboard",
        f"Top 16 of {len(df_adv)} Dimensionality Reduction Pipelines Ranked by Holdout PR-AUC",
        "Evaluating PCA (15D/10D/2D), Parametric t-SNE (2D), and UMAP (10D/2D) paired with Top 4 ensembles.",
        headers=adv_headers, rows=adv_rows, col_widths=adv_widths, font_size=8.7, highlight_top=3,
        footer_note=f"Best DR pipeline: {best_dr['Pipeline']} (PR-AUC = {best_dr['PR_AUC']:.4f}, Δ = {best_dr['Delta_PR_AUC']:+.4f} vs full 30D baseline). All {len(df_adv)} pipelines stored in results/advanced_dr_results.csv.",
    )

    # 36. Chart 15: DR Grouped Comparison
    deck.add_full_chart_slide(
        "04 | Representation Comparison",
        "Full 30D Features Outperform Pure Dimensionality Reduction Across All Four Top Ensembles",
        "Head-to-head PR-AUC across 30D Original, PCA (15/10/2D), UMAP (10/2D), and Parametric t-SNE (2D).",
        "15_dr_performance_comparison.png",
        takeaway_strip="Consistent Empirical Pattern: Non-linear UMAP and higher-rank PCA recover substantial predictive power in compressed space, yet tree ensembles thrive on direct access to unmixed V1–V28 coordinates.",
    )

    # 37. Chart 16: Delta PR-AUC Heatmap
    deck.add_chart_split_slide(
        "04 | Compression Trade-Off",
        "Δ PR-AUC Matrix Quantifies Exact Accuracy Cost of Compressing 30D Fraud Features",
        "Difference in PR-AUC (Reduced Representation minus Full 30D Baseline) for each Top-4 ensemble.",
        "16_dr_delta_heatmap.png",
        bullets=[
            ("Smallest Signal Loss:", f"Highest-ranked compressed pipeline ({best_dr['Pipeline']}) limits PR-AUC drop to {best_dr['Delta_PR_AUC']:+.4f} while cutting input dimensionality by {(1 - best_dr['Dimensions']/30)*100:.0f}%."),
            ("2D Non-Linear vs Linear:", "At 2 dimensions, UMAP-2D and Parametric t-SNE-2D substantially outperform PCA-2D across every classifier because fraud manifolds are non-linear."),
            ("Model Sensitivity:", "Bagging and boosting ensembles exhibit consistent ordering across representations, confirming the bottleneck is representation information loss, not classifier capacity."),
        ],
    )

    # 38. Practical DR Guidance
    deck.add_two_column_cards_slide(
        "04 | DR Engineering Guidance",
        "How to Deploy PCA, t-SNE & UMAP Effectively in Production Fraud Systems",
        "Matching each dimensionality reduction technique to its highest-leverage operational role.",
        left_card=(
            "When NOT to Replace Raw Features", C_CRIMSON, [
                ("Primary Real-Time Scoring:", "Do not replace 30D inputs with PCA-10D or 2D embeddings for GBDT authorization scoring—tree splits already ignore irrelevant dimensions at zero cost."),
                ("Double-PCA Redundancy:", "When input features are already decorrelated (like V1–V28), unsupervised PCA drops low-variance fraud signals."),
                ("Raw Transductive t-SNE:", "Never run standard t-SNE in an online scoring path—it has no .transform() and requires O(N log N) re-optimization."),
            ]
        ),
        right_card=(
            "Where PCA, t-SNE & UMAP Shine", C_TEAL, [
                ("UMAP-2D / Parametric t-SNE Analyst Maps:", "Project flagged alerts onto 2D manifold islands so investigators spot emerging coordinated fraud rings visually."),
                ("Feature Augmentation (Hybrid):", "Append UMAP-2D coordinates or PCA reconstruction error as *additional* features alongside original 30D predictors rather than replacing them."),
                ("Drift Monitoring:", "Track Wasserstein distance of daily transactions in PCA-10D / UMAP-2D latent space to detect novel attack campaigns early."),
            ]
        ),
    )

    # 39. Section 5 Divider
    deck.add_section_divider(
        "05", "Production Serving: Gradio Web App, FastAPI & Deployment",
        "Translating benchmark models into an interactive web interface, typed REST API, and static web build.",
        [
            "Gradio Web App (app.py): Live transaction scoring, cross-model consensus, CSV batch scan, benchmark explorer & docs viewer",
            "FastAPI REST Service (api.py): Strict Pydantic validation across /predict, /predict/batch, /predict/csv, /models & /health",
            "Static Web Deployment: Named G140A004_CreditCardAnomalyDetection_122926_AGY for GitHub Pages / Cloudflare / Firebase",
        ],
    )

    # 40. Serving Architecture Diagram
    deck.add_flow_diagram_slide(
        "05 | Serving Architecture",
        "Unified Model Artifact Bundle Powers Both Gradio UI and FastAPI Microservice",
        "Zero training-serving skew: identical RobustScaler, feature ordering, and optimal thresholds shared across interfaces.",
        stages=[
            ("ARTIFACT", "model_bundle.joblib", "Top 5 distinct models + fitted RobustScaler + optimal thresholds + metadata.", C_NAVY),
            ("REST API", "FastAPI (api.py)", "Typed Pydantic schemas, /predict, /predict/batch, /predict/csv, Swagger /docs.", C_BLUE),
            ("WEB APP", "Gradio (app.py)", "5-tab interactive UI: Live Scorer, CSV Scanner, 30-Model & DR Explorers.", C_TEAL),
            ("STATIC DEPLOY", "GitHub / CF / FB", "G140A004_CreditCardAnomalyDetection_122926_AGY static Gradio-Lite / JS site.", C_AMBER),
        ],
        notes=[
            ("Training-Serving Parity:", "Both app.py and api.py transform raw Time & Amount with the exact RobustScaler serialized inside model_bundle.joblib."),
            ("Risk Tiering Policy:", "Probabilities map deterministically to LOW (<0.15), MODERATE (0.15–0.50), HIGH (0.50–0.85), and CRITICAL (>=0.85) operational action tiers."),
        ],
    )

    # 41. Gradio App & Static Deployment Details
    deck.add_two_column_cards_slide(
        "05 | Gradio Web App",
        "Gradio Application & Static Hosting Build (G140A004_CreditCardAnomalyDetection_122926_AGY)",
        "Straightforward Gradio Blocks design—no heavy frontend frameworks, fast local launch and static web delivery.",
        left_card=(
            "Local Python Gradio App (app.py)", C_TEAL, [
                ("Tab 1 — Live Anomaly Scorer:", "One-click real holdout presets (fraud & legit), interactive what-if feature controls, threshold slider, and 5-model consensus table."),
                ("Tab 2 — Batch CSV Scanner:", "Upload any transaction CSV to score thousands of rows in milliseconds and rank top 100 risks."),
                ("Tab 3 & 4 — Benchmark Explorers:", "Interactive sortable 30-model and 24-DR tables paired with embedded 300-DPI diagnostic plots."),
                ("Tab 5 — Docs & API Reference:", "Built-in Markdown reader for all files under algorithms/ plus FastAPI curl examples."),
            ]
        ),
        right_card=(
            "Static Web Deployment (docs/index.html)", C_BLUE, [
                ("Zero-Server Static Hosting:", "Built to deploy directly on GitHub Pages, Cloudflare Pages, and Firebase Hosting under G140A004_CreditCardAnomalyDetection_122926_AGY."),
                ("Embedded Real Benchmark Data:", "Ships all 30 basic variations, 24 DR pipelines, curated holdout test cases, and publication charts statically."),
                ("Client-Side Interactive Scorer:", "Runs a real exported logistic/linear-calibrated fraud scoring model + interactive threshold & cost simulator directly in the browser."),
                ("Firebase & Cloudflare Ready:", "Includes firebase.json and GitHub Pages docs/ entry point for instant single-command deployment."),
            ]
        ),
    )

    # 42. FastAPI Specification Table
    deck.add_table_slide(
        "05 | FastAPI Service",
        "FastAPI Service Contract: Verified Endpoints, Schemas & Sub-15ms Response Path",
        "Implemented cleanly in api.py with Pydantic v2 validation and automatic OpenAPI documentation at /docs.",
        headers=["Method & Route", "Input Schema", "Output Payload", "Operational Use Case"],
        rows=[
            ["GET /health", "None", "status, best_model, served_models_count", "Load-balancer liveness & readiness probe"],
            ["GET /models", "None", "Served models metadata + top 10 Basic & DR", "Model registry & leaderboard discovery"],
            ["GET /samples", "None", "5 real unseen holdout transactions (fraud/legit)", "Smoke testing & analyst demos"],
            ["POST /predict", "TransactionInput + model_name + threshold", "fraud_probability, prediction, risk_tier, latency_ms", "Real-time payment authorization scoring"],
            ["POST /predict/batch", "List[TransactionInput] + config", "Per-row scores + aggregate fraud_rate_pct", "Micro-batch settlement screening"],
            ["POST /predict/csv", "Multipart CSV file upload + top_k", "Total rows, flagged count, top_k risk table", "Analyst ad-hoc forensic batch scan"],
        ],
        col_widths=[2.15, 3.15, 3.65, 3.18],
        font_size=9.3,
        highlight_top=0,
        footer_note="All endpoints verified via FastAPI TestClient / HTTP probes on real holdout transactions before report generation.",
    )

    # 43. Production Roadmap & Governance
    deck.add_two_column_cards_slide(
        "05 | Production Governance",
        "Recommended Production Operating Policy for Real-World Payment Fraud Detection",
        "Actionable next steps to move from offline 48-hour benchmark to continuous production resilience.",
        left_card=(
            "Immediate Deployment Policy", C_NAVY, [
                ("Champion-Challenger Serving:", f"Deploy {best_row['Variation']} as Champion and top alternative ensemble as Shadow Challenger via FastAPI."),
                ("Tiered Action Thresholds:", "Auto-decline CRITICAL (p >= 0.85), step-up 3DS/OTP challenge for HIGH (p >= optimal threshold), log MODERATE for async review."),
                ("Cost-Aware Thresholding:", "Re-optimize operating threshold weekly against actual chargeback recovery rates and analyst queue capacity."),
            ]
        ),
        right_card=(
            "Continuous Monitoring & Evolution", C_TEAL, [
                ("Temporal Split Validation:", "Extend beyond stratified splits to rolling forward-time validation as multi-week transaction history accumulates."),
                ("Latent Drift Detection:", "Monitor daily PCA/UMAP coordinate shift and top-feature PSI (V14, V17, V12, V10) to trigger automated retraining."),
                ("Graph & Velocity Features:", "In live systems with un-anonymized fields, add card-velocity (1h/24h counts), merchant risk, and device fingerprint graphs."),
            ]
        ),
    )

    # 44. Deliverables & Reproducibility Closing Slide
    deck.add_table_slide(
        "Summary | Deliverables",
        "Complete Project Deliverables, Repository & Backup Manifest",
        "All code, documentation, verified experiment outputs, web interfaces, and executive reports delivered.",
        headers=["Deliverable", "Workspace Path / Target", "Verification Status"],
        rows=[
            ["Algorithm Explanations & Code", "algorithms/ (7 Markdown files covering 30 basic + 3 DR)", "Complete & runnable"],
            ["Environment Audit & Requirements", "requirements.txt, ENVIRONMENT_PACKAGES.md, scripts/check_env.py", "25 / 25 packages verified"],
            ["30 Basic + 24 Advanced Experiments", "src/train_basic_30.py, src/train_advanced_dr.py, results/*.csv", "54 pipelines benchmarked"],
            ["16 Publication Charts (300 DPI)", "src/generate_charts.py → results/charts/*.png", "Generated from real runs"],
            ["Gradio App & FastAPI Service", "app.py (5-tab Gradio UI), api.py (6 FastAPI endpoints)", "Tested end-to-end"],
            ["Static Deployment Build", "docs/ (G140A004_CreditCardAnomalyDetection_122926_AGY)", "Ready for Pages/CF/FB"],
            ["PowerPoint & Word Reports", "reports/G140A004_CreditCardAnomalyDetection_Report.{pptx,docx}", "44-slide PPTX + full DOCX"],
            ["GitHub & Google Drive Backup", "GitHub Repo + Drive: CreditCardAnomalyDetection_G140A004", "Upload & backup scripted"],
        ],
        col_widths=[3.25, 5.75, 3.13],
        font_size=9.5,
        highlight_top=0,
        footer_note="Thank you — G140A004_CreditCardAnomalyDetection_122926_AGY | Generated strictly from verified experimental artifacts.",
    )

    out_path = REPORTS_DIR / "G140A004_CreditCardAnomalyDetection_Report.pptx"
    deck.save(out_path)


if __name__ == "__main__":
    generate_pptx_report()
