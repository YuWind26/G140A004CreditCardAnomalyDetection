"""Generate a 37-slide visual-first, Version-2-only Swiss-editorial PowerPoint report (zero AI slop, chart/visual on every slide)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

from src.data_utils import CHARTS_DIR, PROJECT_ROOT, RESULTS_DIR

REPORTS_DIR = PROJECT_ROOT / "reports"

# Unified Warm Editorial Print Palette (charts match #F7F5F0 seamlessly — zero sticker edges)
C_PAPER = RGBColor(247, 245, 240)       # #F7F5F0
C_STONE = RGBColor(236, 232, 223)       # #ECE8DF
C_WHITE = RGBColor(255, 255, 255)
C_DARK = RGBColor(20, 20, 19)           # #141413
C_INK = RGBColor(22, 21, 19)            # #161513
C_INK2 = RGBColor(58, 54, 49)           # #3A3631
C_MUTED = RGBColor(107, 100, 91)        # #6B645B
C_RULE = RGBColor(207, 200, 188)        # #CFC8BC
C_PINE = RGBColor(22, 68, 54)           # #164436
C_PINE_SOFT = RGBColor(234, 243, 239)   # #EAF3EF
C_OXBLOOD = RGBColor(142, 31, 24)       # #8E1F18
C_OCHRE = RGBColor(146, 88, 18)         # #925812
C_SLATE = RGBColor(34, 64, 102)         # #224066

F_SERIF = "Georgia"
F_SANS = "Segoe UI"
F_MONO = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 37


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for side, spec in [("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)]:
        existing = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{side}")
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{side}")
        if spec is None:
            ln.append(OxmlElement("a:noFill"))
        else:
            hex_col, pt_w = spec
            ln.set("w", str(int(pt_w * 12700)))
            sf = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", hex_col)
            sf.append(srgb)
            ln.append(sf)
        tcPr.append(ln)


class V2EditorialDeck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = SLIDE_W
        self.prs.slide_height = SLIDE_H
        self.blank = self.prs.slide_layouts[6]
        self.num = 0

    def _slide(self, bg=C_PAPER):
        s = self.prs.slides.add_slide(self.blank)
        self.num += 1
        fill = s.background.fill
        fill.solid()
        fill.fore_color.rgb = bg
        return s

    def _rect(self, slide, left, top, width, height, fill_color, border_color=None, border_pt=0.6):
        sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
        sh.shadow.inherit = False
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_color
        if border_color:
            sh.line.color.rgb = border_color
            sh.line.width = Pt(border_pt)
        else:
            sh.line.fill.background()
        return sh

    def _text(
        self, slide, left, top, width, height, text="", size=11, font=F_SANS,
        bold=False, italic=False, color=C_INK, align=PP_ALIGN.LEFT,
        valign=MSO_ANCHOR.TOP, spacing=1.15
    ):
        tb = slide.shapes.add_textbox(left, top, width, height)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = valign
        tf.margin_left = Inches(0.02)
        tf.margin_right = Inches(0.02)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        p = tf.paragraphs[0]
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = text
        r.font.name = font
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        return tb

    def _em_bullets(self, slide, left, top, width, height, items: Sequence[tuple], size=10.2, space_after=6.0):
        tb = slide.shapes.add_textbox(left, top, width, height)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.01)
        tf.margin_right = Inches(0.01)
        for i, (lead, body) in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after)
            p.line_spacing = 1.17
            rd = p.add_run()
            rd.text = "—  "
            rd.font.name = F_SANS
            rd.font.size = Pt(size)
            rd.font.bold = True
            rd.font.color.rgb = C_OXBLOOD
            if lead:
                r1 = p.add_run()
                r1.text = lead + " "
                r1.font.name = F_SANS
                r1.font.size = Pt(size)
                r1.font.bold = True
                r1.font.color.rgb = C_INK
            r2 = p.add_run()
            r2.text = body
            r2.font.name = F_SANS
            r2.font.size = Pt(size)
            r2.font.color.rgb = C_INK2
        return tb

    def _hero_stat(self, slide, left, top, width, num_txt: str, label: str, sub: str, accent=C_OXBLOOD, num_size=30):
        self._rect(slide, left, top, Inches(0.06), Inches(1.10), accent)
        self._text(slide, left + Inches(0.18), top - Inches(0.03), width - Inches(0.20), Inches(0.50), num_txt, size=num_size, font=F_SERIF, bold=True, color=accent)
        self._text(slide, left + Inches(0.18), top + Inches(0.47), width - Inches(0.20), Inches(0.25), label, size=10.2, font=F_SANS, bold=True, color=C_INK)
        self._text(slide, left + Inches(0.18), top + Inches(0.73), width - Inches(0.20), Inches(0.38), sub, size=9.0, font=F_SANS, color=C_MUTED)

    def _chrome(self, slide, chapter: str, headline: str, source_note: str, accent=C_PINE):
        self._rect(slide, Inches(0.55), Inches(0.30), Inches(0.42), Inches(0.045), accent)
        self._text(slide, Inches(1.08), Inches(0.21), Inches(9.5), Inches(0.22), chapter.upper(), size=8.5, font=F_MONO, bold=True, color=C_MUTED)
        h_size = 17.8 if len(headline) > 84 else (19.5 if len(headline) > 70 else 21.2)
        self._text(slide, Inches(0.55), Inches(0.45), Inches(12.23), Inches(0.46), headline, size=h_size, font=F_SERIF, bold=True, color=C_INK)
        self._rect(slide, Inches(0.55), Inches(0.95), Inches(12.23), Inches(0.015), C_RULE)
        self._rect(slide, Inches(0.55), Inches(7.05), Inches(12.23), Inches(0.012), C_RULE)
        self._text(slide, Inches(0.55), Inches(7.10), Inches(10.6), Inches(0.26), source_note, size=8.1, font=F_MONO, color=C_MUTED)
        self._text(slide, Inches(11.6), Inches(7.10), Inches(1.18), Inches(0.26), f"{self.num} / {TOTAL_SLIDES}", size=8.5, font=F_MONO, bold=True, color=C_INK2, align=PP_ALIGN.RIGHT)
        return Inches(1.10)

    def _bottom_strip(self, slide, items: List[tuple], top=Inches(6.08)):
        self._rect(slide, Inches(0.55), top, Inches(12.23), Inches(0.86), C_STONE)
        self._rect(slide, Inches(0.55), top, Inches(12.23), Inches(0.02), C_INK)
        n = len(items)
        col_w = 12.23 / n
        for i, (kicker, body, accent) in enumerate(items):
            x = 0.55 + i * col_w
            if i > 0:
                self._rect(slide, Inches(x), top + Inches(0.12), Inches(0.012), Inches(0.62), C_RULE)
            self._text(slide, Inches(x + 0.16), top + Inches(0.08), Inches(col_w - 0.30), Inches(0.22), kicker, size=8.6, font=F_MONO, bold=True, color=accent)
            self._text(slide, Inches(x + 0.16), top + Inches(0.31), Inches(col_w - 0.30), Inches(0.50), body, size=9.1, font=F_SANS, color=C_INK2, spacing=1.12)

    def _fin_table(self, slide, left, top, headers: List[str], rows: List[List[str]], col_widths: List[float], font_size=8.5, highlight_rows=None, row_h=0.29):
        highlight_rows = set(highlight_rows or [])
        n_r, n_c = len(rows) + 1, len(headers)
        tbl_shape = slide.shapes.add_table(n_r, n_c, left, top, Inches(sum(col_widths)), Inches(row_h * n_r))
        tbl = tbl_shape.table
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

        def _is_num(c_idx):
            if c_idx <= 1:
                return False
            sample = [str(r[c_idx]).strip() for r in rows[:6] if len(r) > c_idx]
            hits = sum(1 for v in sample if v and (v[0].isdigit() or v[0] in "$+-−<" or v in ("PASS", "Boot OK")))
            return hits >= max(1, len(sample) // 2 + 1)

        col_num = [_is_num(c) for c in range(n_c)]
        for c, h in enumerate(headers):
            cell = tbl.cell(0, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_STONE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_borders(cell, top=("161513", 1.5), bottom=("161513", 0.9))
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if col_num[c] else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = h
            r.font.name = F_MONO
            r.font.size = Pt(font_size - 0.4)
            r.font.bold = True
            r.font.color.rgb = C_INK

        for r_i, row in enumerate(rows, start=1):
            is_hi = r_i in highlight_rows
            bg = C_PINE_SOFT if is_hi else (C_WHITE if r_i % 2 == 1 else C_PAPER)
            b_bot = ("161513", 1.2) if r_i == len(rows) else ("DDD7CC", 0.5)
            for c, val in enumerate(row):
                cell = tbl.cell(r_i, c)
                cell.fill.solid()
                cell.fill.fore_color.rgb = bg
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                _set_cell_borders(cell, bottom=b_bot)
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.RIGHT if col_num[c] else PP_ALIGN.LEFT
                r = p.add_run()
                sval = str(val)
                r.text = sval
                r.font.name = F_MONO if col_num[c] else F_SANS
                r.font.size = Pt(font_size)
                r.font.bold = is_hi and c in (0, 1, 2, 3)
                if col_num[c] and sval.startswith("+"):
                    r.font.color.rgb = C_PINE
                elif col_num[c] and (sval.startswith("-") or sval.startswith("−")):
                    r.font.color.rgb = C_OXBLOOD
                else:
                    r.font.color.rgb = C_INK
        return tbl_shape

    def _place_chart(self, slide, chart_file: str, left, top, max_w, max_h):
        p = CHARTS_DIR / chart_file
        if not p.exists():
            return
        pic = slide.shapes.add_picture(str(p), left, top, width=max_w)
        if pic.height > max_h:
            scale = max_h / pic.height
            pic.height = int(max_h)
            pic.width = int(pic.width * scale)
            pic.left = int(left + (max_w - pic.width) / 2)
        else:
            pic.top = int(top + (max_h - pic.height) / 2)

    # ---- COMPOSITE VISUAL SLIDE TEMPLATES ----

    def add_cover(self, eda: dict, best_row: pd.Series, best_dr: pd.Series, savings_pct: float):
        s = self._slide(C_DARK)
        self._rect(s, Inches(0.85), Inches(1.05), Inches(1.05), Inches(0.07), C_OXBLOOD)
        self._text(s, Inches(0.85), Inches(1.26), Inches(10.5), Inches(0.28), "PROJECT RESULTS REPORT  ·  G140A004_CreditCardAnomalyDetection_122926_AGY  ·  DEC 29, 2026", size=9.6, font=F_MONO, bold=True, color=RGBColor(186, 178, 166))
        self._text(s, Inches(0.85), Inches(1.68), Inches(11.4), Inches(1.65), "Credit Card Anomaly Detection:\n30-Variation Resampling & Manifold\nReduction Empirical Study", size=35, font=F_SERIF, bold=True, color=C_WHITE, spacing=1.12)
        self._text(
            s, Inches(0.85), Inches(3.75), Inches(9.6), Inches(0.85),
            "Leakage-free benchmark of 10 supervised algorithms across Original, SMOTE, and ADASYN regimes (30 variations) "
            "paired with PCA, Parametric t-SNE, and UMAP pipelines (24 models), served via Gradio, FastAPI, and GitHub Pages.",
            size=13.5, font=F_SANS, color=RGBColor(196, 190, 180), spacing=1.30,
        )
        self._rect(s, Inches(0.85), Inches(4.92), Inches(11.63), Inches(0.015), RGBColor(74, 70, 64))
        self._rect(s, Inches(0.85), Inches(6.22), Inches(11.63), Inches(0.015), RGBColor(74, 70, 64))
        ticker = [
            (f"{eda['dedup_rows']:,}", "Deduplicated Transactions", f"{eda['dedup_fraud']} unique frauds ({eda['dedup_fraud_pct']}%)", C_WHITE),
            ("54 Pipelines", "Total Models Evaluated", "30 Basic (10×3) + 24 Advanced DR", C_WHITE),
            (f"{best_row['PR_AUC']:.4f} PR-AUC", f"Champion: {best_row['Variation']}", f"Opt-F1 {best_row['Best_F1']:.4f} · {savings_pct:.1f}% loss saved", RGBColor(102, 209, 171)),
            (f"{best_dr['PR_AUC']:.4f} PR-AUC", f"Top DR: {best_dr['Pipeline']}", "UMAP-2D beats PCA-2D by 22.4×", RGBColor(236, 134, 124)),
        ]
        x = 0.85
        for big, lbl, sub, col in ticker:
            self._text(s, Inches(x), Inches(5.10), Inches(2.85), Inches(0.45), big, size=22, font=F_SERIF, bold=True, color=col)
            self._text(s, Inches(x), Inches(5.58), Inches(2.85), Inches(0.24), lbl, size=10.5, font=F_SANS, bold=True, color=RGBColor(230, 226, 218))
            self._text(s, Inches(x), Inches(5.84), Inches(2.85), Inches(0.28), sub, size=9, font=F_MONO, color=RGBColor(160, 154, 144))
            x += 2.94
        self._text(s, Inches(0.85), Inches(6.55), Inches(10.0), Inches(0.28), "Live Web App: yuwind26.github.io/G140A004CreditCardAnomalyDetection/  ·  Backup: CreditCardAnomalyDetection_G140A004", size=8.8, font=F_MONO, color=RGBColor(148, 142, 132))
        self._text(s, Inches(11.3), Inches(6.55), Inches(1.18), Inches(0.28), f"1 / {TOTAL_SLIDES}", size=9, font=F_MONO, color=RGBColor(148, 142, 132), align=PP_ALIGN.RIGHT)

    def add_chart_rail_slide(
        self, chapter: str, headline: str, source: str, chart_file: str,
        chart_side: str, hero: tuple, bullets: List[tuple], mini_table: Optional[tuple] = None, accent=C_PINE
    ):
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)
        if chart_side == "left":
            cx, cw = Inches(0.55), Inches(7.72)
            rx, rw = Inches(8.52), Inches(4.26)
        else:
            rx, rw = Inches(0.55), Inches(4.26)
            cx, cw = Inches(5.06), Inches(7.72)

        self._place_chart(s, chart_file, cx, top_y + Inches(0.02), cw, Inches(5.76))
        h_num, h_lbl, h_sub, h_acc = hero
        self._hero_stat(s, rx, top_y + Inches(0.05), rw, h_num, h_lbl, h_sub, accent=h_acc)
        cur_y = top_y + Inches(1.26)
        self._rect(s, rx, cur_y, rw, Inches(0.012), C_RULE)
        cur_y += Inches(0.14)
        if mini_table:
            mt_h, mt_r, mt_w = mini_table
            self._fin_table(s, rx, cur_y, mt_h, mt_r, mt_w, font_size=8.1, highlight_rows={1}, row_h=0.25)
            cur_y += Inches(0.25 * (len(mt_r) + 1) + 0.14)
        self._em_bullets(s, rx, cur_y, rw, Inches(6.95) - cur_y, bullets, size=9.9, space_after=5.8)

    def add_chart_full_strip_slide(self, chapter: str, headline: str, source: str, chart_file: str, strip_items: List[tuple], accent=C_PINE):
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)
        self._place_chart(s, chart_file, Inches(0.55), top_y, Inches(12.23), Inches(4.86))
        self._bottom_strip(s, strip_items, top=Inches(6.08))

    def add_visual_leaderboard_slide(
        self, chapter: str, headline: str, source: str, headers: List[str], rows: List[List[str]],
        col_widths: List[float], pr_vals: List[float], highlight_rows=None, strip_items=None, accent=C_PINE
    ):
        """Financial leaderboard table paired with a live native visual PR-AUC bar rail on the right (never table-only)."""
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)
        row_h = 0.295
        tbl_w = sum(col_widths)
        self._fin_table(s, Inches(0.55), top_y + Inches(0.02), headers, rows, col_widths, font_size=8.2, highlight_rows=highlight_rows, row_h=row_h)

        # Right-side native proportional PR-AUC visual strip aligned row-by-row with the table!
        vx = 0.55 + tbl_w + 0.16
        vw = 12.78 - vx
        self._text(s, Inches(vx), top_y + Inches(0.04), Inches(vw), Inches(0.24), "PR-AUC VISUAL", size=7.8, font=F_MONO, bold=True, color=C_MUTED)
        max_bar = vw - 0.10
        for idx, val in enumerate(pr_vals):
            by = top_y + Inches(0.02 + row_h * (idx + 1) + 0.08)
            self._rect(s, Inches(vx), by, Inches(max_bar), Inches(0.12), C_STONE)
            bw = max(0.04, min(1.0, val) * max_bar)
            bcol = C_PINE if val >= 0.75 else (C_SLATE if val >= 0.60 else (C_OCHRE if val >= 0.35 else C_OXBLOOD))
            self._rect(s, Inches(vx), by, Inches(bw), Inches(0.12), bcol)

        if strip_items:
            self._bottom_strip(s, strip_items, top=Inches(6.08))

    def add_chart_plus_scorecard_slide(
        self, chapter: str, headline: str, source: str, chart_file: str,
        df_b: pd.DataFrame, algorithms: List[str], takeaway_items: List[tuple], accent=C_PINE
    ):
        """Top: Dedicated 2-panel Matplotlib visual (3.35" tall) · Bottom-Left: Exact TP/FP/FN scorecard table · Bottom-Right: Crisp engineering bullets."""
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)
        self._place_chart(s, chart_file, Inches(0.55), top_y, Inches(12.23), Inches(3.28))

        sub = df_b[df_b["Algorithm"].isin(algorithms)].copy()
        sub["_o"] = sub["Sampling"].map({"Original": 0, "SMOTE": 1, "ADASYN": 2})
        sub = sub.sort_values(["Algorithm", "_o"]).reset_index(drop=True)

        headers = ["Model", "Regime", "PR-AUC", "F1(0.5)", "Opt-F1", "TP / FP / FN", "Opt Cost"]
        widths = [1.55, 0.78, 0.78, 0.75, 0.75, 1.32, 0.87]
        best_pr = sub["PR_AUC"].max()
        hi = set()
        rows = []
        for idx, r in sub.iterrows():
            if r["PR_AUC"] == best_pr:
                hi.add(idx + 1)
            rows.append([
                r["Algorithm"], r["Sampling"], f"{r['PR_AUC']:.4f}",
                f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}",
                f"{int(r['TP'])} / {int(r['FP']):,} / {int(r['FN'])}", f"${r['Opt_Total_Cost_USD']:,.0f}",
            ])

        bot_y = top_y + Inches(3.40)
        self._rect(s, Inches(0.55), bot_y - Inches(0.08), Inches(12.23), Inches(0.012), C_RULE)
        rh = 0.30 if len(rows) <= 3 else 0.255
        self._fin_table(s, Inches(0.55), bot_y, headers, rows, widths, font_size=8.1, highlight_rows=hi, row_h=rh)

        self._rect(s, Inches(7.52), bot_y, Inches(0.012), Inches(2.42), C_RULE)
        self._text(s, Inches(7.70), bot_y - Inches(0.02), Inches(5.05), Inches(0.22), "KEY ENGINEERING TAKEAWAYS", size=8.2, font=F_MONO, bold=True, color=C_MUTED)
        self._em_bullets(s, Inches(7.70), bot_y + Inches(0.24), Inches(5.05), Inches(2.22), takeaway_items, size=9.4, space_after=5.0)

    def add_closing(self, best_row: pd.Series, best_cost_row: pd.Series, savings_pct: float):
        s = self._slide(C_DARK)
        self._rect(s, Inches(0.85), Inches(0.80), Inches(0.90), Inches(0.065), C_OXBLOOD)
        self._text(s, Inches(0.85), Inches(0.96), Inches(9.5), Inches(0.25), "PRODUCTION DEPLOYMENT POLICY  ·  PROJECT CONCLUSIONS", size=9.5, font=F_MONO, bold=True, color=RGBColor(176, 170, 160))
        self._text(s, Inches(0.85), Inches(1.26), Inches(11.63), Inches(0.55), f"Deploy {best_row['Variation']} With Calibrated Cutoffs & UMAP Drift Alerts", size=23.5, font=F_SERIF, bold=True, color=C_WHITE)
        self._rect(s, Inches(0.85), Inches(1.94), Inches(11.63), Inches(0.015), RGBColor(74, 70, 64))

        recs = [
            ("01", f"Primary Champion: {best_row['Variation']} + Shadow CatBoost",
             f"PR-AUC {best_row['PR_AUC']:.4f}  ·  ROC-AUC {best_row['ROC_AUC']:.4f}  ·  Opt-F1 {best_row['Best_F1']:.4f}  ·  Holdout Cost ${best_cost_row['Opt_Total_Cost_USD']:,.0f} (−{savings_pct:.1f}%)",
             "Serve XGBoost (Original) as real-time scorer (<6 ms via FastAPI) with CatBoost (Original) running in shadow mode. Use SMOTE-boosted Extra Trees / LightGBM for recall-focused forensic sweeps."),
            ("02", "Mandatory Cost-Aware Threshold Governance",
             "CRITICAL >= 0.85 (Auto-Decline)  ·  HIGH >= 0.455 (3DS / OTP Step-Up)  ·  MODERATE 0.15–0.455 (Async Queue)",
             "Never ship SMOTE or ADASYN at a fixed 0.50 cutoff: Bayes prior shift inflates false declines 10×–30×. Recalibrate operating cutoffs monthly against realized chargeback USD recovery."),
            ("03", "Anti-Leakage & Manifold Drift Guardrails",
             "Pre-Split Deduplication  ·  Train-Only RobustScaler  ·  UMAP-2D & Parametric t-SNE (R² = 0.969)",
             "Keep full 30D features for primary tree-ensemble scoring (PCA-10D loses −0.094 PR-AUC). Deploy UMAP-2D / Parametric t-SNE-2D maps for analyst triage and monitor overnight Hour 2–4 velocity."),
        ]
        y = 2.18
        for idx_num, title, stat_line, desc in recs:
            self._text(s, Inches(0.85), Inches(y), Inches(0.85), Inches(0.65), idx_num, size=26, font=F_SERIF, bold=True, color=RGBColor(224, 114, 102))
            self._rect(s, Inches(1.75), Inches(y + 0.06), Inches(0.025), Inches(1.18), RGBColor(94, 88, 80))
            self._text(s, Inches(2.02), Inches(y), Inches(10.4), Inches(0.32), title, size=14.2, font=F_SANS, bold=True, color=C_WHITE)
            self._text(s, Inches(2.02), Inches(y + 0.34), Inches(10.4), Inches(0.26), stat_line, size=10.0, font=F_MONO, bold=True, color=RGBColor(102, 209, 171))
            self._text(s, Inches(2.02), Inches(y + 0.64), Inches(10.4), Inches(0.62), desc, size=10.6, font=F_SANS, color=RGBColor(200, 194, 184), spacing=1.22)
            y += 1.48
            if idx_num != "03":
                self._rect(s, Inches(0.85), Inches(y - 0.14), Inches(11.63), Inches(0.01), RGBColor(54, 50, 46))

        self._rect(s, Inches(0.85), Inches(6.72), Inches(11.63), Inches(0.012), RGBColor(74, 70, 64))
        self._text(s, Inches(0.85), Inches(6.82), Inches(10.2), Inches(0.28), "G140A004_CreditCardAnomalyDetection_122926_AGY  ·  Live: yuwind26.github.io/G140A004CreditCardAnomalyDetection/  ·  Drive: CreditCardAnomalyDetection_G140A004", size=8.4, font=F_MONO, color=RGBColor(148, 142, 132))
        self._text(s, Inches(11.3), Inches(6.82), Inches(1.18), Inches(0.28), f"{self.num} / {TOTAL_SLIDES}", size=8.5, font=F_MONO, color=RGBColor(148, 142, 132), align=PP_ALIGN.RIGHT)

    def save(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.prs.save(str(out_path))
            print(f"Saved {self.num}-slide Version-2 editorial presentation to {out_path}")
        except PermissionError:
            alt = out_path.with_name(out_path.stem + "_V2.pptx")
            self.prs.save(str(alt))
            print(f"Primary PPTX locked; saved {self.num}-slide Version-2 presentation to {alt}")


def generate_pptx_report():
    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    dr_meta = json.loads((RESULTS_DIR / "dr_metadata.json").read_text(encoding="utf-8"))

    best_row = df_b.iloc[0]
    best_cost_row = df_b.sort_values("Opt_Total_Cost_USD").iloc[0]
    best_dr = df_adv.iloc[0]
    savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0
    dollars_saved = eda["test_total_fraud_usd"] - best_cost_row["Opt_Total_Cost_USD"]
    reg_mean = df_b.groupby("Sampling")[["PR_AUC", "F1", "Best_F1", "Precision", "Recall"]].mean()
    top4 = df_adv["Algorithm"].unique().tolist()

    d = V2EditorialDeck()

    # 1. Cover
    d.add_cover(eda, best_row, best_dr, savings_pct)

    # 2. Executive Summary + Visual Top-5 Scorecard
    s2 = d._slide(C_PAPER)
    y2 = d._chrome(s2, "01 | Executive Summary", f"XGBoost (Original) Leads All 54 Pipelines ({best_row['PR_AUC']:.4f} PR-AUC) & Saves {savings_pct:.1f}% Loss", "Verified on unseen 56,746-row holdout test set (95 frauds; $14,766.31 direct monetary exposure)")
    d._hero_stat(s2, Inches(0.55), y2 + Inches(0.05), Inches(3.75), f"{best_row['PR_AUC']:.4f}", "Champion 30D PR-AUC", f"{best_row['Variation']} · Opt-F1 {best_row['Best_F1']:.4f}", C_PINE, 28)
    d._hero_stat(s2, Inches(0.55), y2 + Inches(1.42), Inches(3.75), f"${dollars_saved:,.0f}", f"Holdout USD Saved ({savings_pct:.1f}%)", f"${best_cost_row['Opt_Total_Cost_USD']:,.0f} vs ${eda['test_total_fraud_usd']:,.0f} exposure", C_OXBLOOD, 28)
    d._hero_stat(s2, Inches(0.55), y2 + Inches(2.79), Inches(3.75), f"{best_dr['PR_AUC']:.4f}", "Top Compressed Pipeline", f"{best_dr['Pipeline']} (Δ {best_dr['Delta_PR_AUC']:+.4f} vs 30D)", C_SLATE, 28)
    d._hero_stat(s2, Inches(0.55), y2 + Inches(4.16), Inches(3.75), "22.4×", "UMAP-2D Over PCA-2D", "0.6377 vs 0.0284 PR-AUC at 2 dimensions", C_OCHRE, 28)
    d._rect(s2, Inches(4.50), y2 + Inches(0.05), Inches(0.012), Inches(5.70), C_RULE)
    d._place_chart(s2, "07_basic30_top12_ranking.png", Inches(4.72), y2, Inches(8.05), Inches(3.75))
    d._em_bullets(s2, Inches(4.72), y2 + Inches(3.84), Inches(8.05), Inches(1.98), [
        ("Original Ensembles Dominate Top Slots:", "XGBoost (0.8305), CatBoost (0.8248), and MLP (0.8199) peak without synthetic resampling, maintaining >94% precision."),
        ("SMOTE Lifts Bagging & Rescues LightGBM:", "SMOTE improves Extra Trees (0.8085→0.8121) & Random Forest (0.7941→0.8114) and rescues LightGBM (+0.424 under ADASYN)."),
        ("Non-Linear 2D Manifolds Beat Linear PCA:", "UMAP-2D (0.6377) and Parametric t-SNE-2D (0.4885, R²=0.969) expose clear fraud islands while full 30D stays primary for scoring."),
    ], size=9.8, space_after=5.0)

    # 3. Leakage-Free 5-Stage Pipeline Architecture (Visual Diagram + Split Ledger)
    s3 = d._slide(C_PAPER)
    y3 = d._chrome(s3, "01 | Pipeline Architecture", "Leakage-Free Five-Stage Protocol Isolates Scaling, Resampling & Manifold Fitting to Train Only", "Verified split counts and anti-leakage guarantees enforced in src/data_utils.py (seed=42)")
    stages = [
        ("STAGE 01", "Deduplicate", f"Raw: {eda['raw_rows']:,} rows\nDropped: {eda['duplicates_removed']:,} dups\n(incl. {eda['duplicate_fraud_rows']} fraud dups)\nClean: {eda['dedup_rows']:,}", C_INK),
        ("STAGE 02", "Stratified 80/20", f"Train: {eda['train_rows']:,}\n(378 fraud · 0.167%)\nTest: {eda['test_rows']:,}\n(95 fraud · $14,766)", C_SLATE),
        ("STAGE 03", "Train-Only Scale", "RobustScaler fit on\nX_train Time & Amount\n(median / IQR immune\nto $25,691 outliers)", C_PINE),
        ("STAGE 04", "Resample & DR", "30 Basic: Orig/SMOTE/\nADASYN (up to 453k)\n24 DR: PCA, Param\nt-SNE & UMAP on train", C_OCHRE),
        ("STAGE 05", "Holdout Audit", "PR-AUC, ROC, MCC,\nDefault & Optimal F1,\nExact TP/FP/FN &\nHoldout USD Cost", C_OXBLOOD),
    ]
    x3 = 0.55
    for idx_st, (tag, head, body, acc) in enumerate(stages):
        d._rect(s3, Inches(x3), y3 + Inches(0.16), Inches(2.25), Inches(2.42), C_WHITE, border_color=C_RULE, border_pt=0.7)
        d._rect(s3, Inches(x3), y3 + Inches(0.16), Inches(2.25), Inches(0.065), acc)
        d._text(s3, Inches(x3 + 0.14), y3 + Inches(0.30), Inches(1.97), Inches(0.22), tag, size=8.5, font=F_MONO, bold=True, color=acc)
        d._text(s3, Inches(x3 + 0.14), y3 + Inches(0.54), Inches(1.97), Inches(0.32), head, size=13, font=F_SERIF, bold=True, color=C_INK)
        d._text(s3, Inches(x3 + 0.14), y3 + Inches(0.94), Inches(1.97), Inches(1.55), body, size=9.5, font=F_MONO, color=C_INK2, spacing=1.26)
        if idx_st < 4:
            d._text(s3, Inches(x3 + 2.25), y3 + Inches(1.18), Inches(0.245), Inches(0.35), "→", size=16, font=F_SANS, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        x3 += 2.495
    d._text(s3, Inches(0.55), y3 + Inches(2.86), Inches(12.2), Inches(0.24), "WHY THIS PROTOCOL PREVENTS INFLATED BENCHMARKS", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    d._em_bullets(s3, Inches(0.55), y3 + Inches(3.16), Inches(12.2), Inches(1.65), [
        ("Zero Duplicate Memorization:", f"Dropping {eda['duplicates_removed']:,} exact duplicates eliminates {eda['duplicate_fraud_rows']} duplicated fraud rows that would otherwise straddle train and test splits."),
        ("Zero Synthetic Leakage:", "SMOTE (453,204 rows) and ADASYN (453,169 rows) run strictly inside X_train; the holdout test set preserves real 0.167% fraud prevalence."),
        ("True Out-of-Sample t-SNE:", "Parametric t-SNE trains an MLP encoder exclusively on an 8,378-row training anchor (R² = 0.9688) before projecting unseen holdout data."),
    ], size=10.2, space_after=5.8)
    d._bottom_strip(s3, [
        ("TRAINING CORPUS", "226,980 unique rows · 378 frauds (0.1665%) · 100% of training frauds preserved in DR anchors.", C_PINE),
        ("UNSEEN HOLDOUT", "56,746 unseen rows · 95 frauds (0.1674%) · $14,766.31 direct monetary exposure.", C_OXBLOOD),
        ("FULL DELIVERABLES", "7 algorithm Markdown docs · 25 verified packages · 54 models · Gradio · FastAPI · GitHub Pages.", C_SLATE),
    ])

    # 4. EDA Chart 01 (Chart Left)
    d.add_chart_rail_slide(
        "02 | Exploratory Audit",
        f"599 : 1 Imbalance & Bimodal Fraud Amounts (Median ${eda['amount_fraud_median']:.2f} vs Mean ${eda['amount_fraud_mean']:.2f})",
        "Source: Deduplicated creditcard.csv (N = 283,726; 0 missing values)",
        "01_eda_class_imbalance_amount.png", "left",
        hero=(f"{eda['imbalance_ratio']:.0f} : 1", "Legit-to-Fraud Imbalance", f"{eda['dedup_fraud']} unique frauds in {eda['dedup_rows']:,} txns", C_OXBLOOD),
        mini_table=(
            ["Class", "Count", "Median", "Mean", "Max"],
            [
                ["Legit (0)", f"{eda['dedup_legit']:,}", f"${eda['amount_legit_median']:.2f}", f"${eda['amount_legit_mean']:.2f}", "$25,691"],
                ["Fraud (1)", f"{eda['dedup_fraud']:,}", f"${eda['amount_fraud_median']:.2f}", f"${eda['amount_fraud_mean']:.2f}", f"${eda['amount_fraud_max']:,.0f}"],
            ],
            [0.98, 0.88, 0.80, 0.80, 0.80],
        ),
        bullets=[
            ("Accuracy Trap:", "A trivial all-Legitimate model scores 99.833% accuracy while losing $14,766.31 in holdout fraud."),
            ("Card-Testing Signature:", "Median fraud ($9.82) is under half of legit ($22.00) from $1–$10 micro-probes, while cash-out spikes lift fraud mean 40% higher ($123.87)."),
            ("Scaling Policy:", "RobustScaler (median/IQR) isolates $25,691 legitimate outliers from compressing low-dollar fraud signals."),
        ],
        accent=C_OXBLOOD,
    )

    # 5. EDA Chart 02 (Chart Right)
    d.add_chart_rail_slide(
        "02 | Feature Signal",
        "Linear Fraud Signal Concentrates in V17 (−0.314), V14 (−0.293), V12 (−0.251) & V11 (+0.149)",
        "Source: Pearson correlation across all 30 predictors on deduplicated creditcard.csv",
        "02_eda_feature_correlations.png", "right",
        hero=("−0.314", "Top Linear Predictor (V17)", "Top 5 negative PCs drive >60% of ensemble split gain", C_PINE),
        mini_table=(
            ["Neg Driver", "Corr r", "Pos Driver", "Corr r"],
            [["V17", "−0.3135", "V11", "+0.1491"], ["V14", "−0.2934", "V4", "+0.1293"], ["V12", "−0.2507", "V2", "+0.0846"], ["V10", "−0.2070", "V19", "+0.0336"]],
            [1.10, 1.03, 1.10, 1.03],
        ),
        bullets=[
            ("Sparse Linear Channels:", "Over 15 predictors have |r| < 0.04 linearly, favoring feature-selective decision trees over uniform distance classifiers."),
            ("PCA Implication:", "Because top fraud predictors sit in mid-index components (V10–V17) rather than V1–V3, naive PCA variance truncation discards fraud signal."),
        ],
        accent=C_PINE,
    )

    # 6. EDA Chart 03 (Chart Left)
    d.add_chart_rail_slide(
        "02 | Temporal Dynamics",
        "Overnight Fraud Prevalence Spikes >8× Baseline During Low-Volume Hours (01:00–05:00)",
        "Source: Hourly aggregation across 48.0-hour observation span (0–172,792 seconds)",
        "03_eda_time_fraud_pattern.png", "left",
        hero=(">8×", "Overnight Risk Multiplier", "Hourly fraud rate surges >1.4% vs 0.167% global base rate", C_OXBLOOD),
        bullets=[
            ("Circadian Volume Dip:", "Legitimate European card traffic peaks near 9,000 txns/hr by day and drops below 1,500 txns/hr overnight."),
            ("Steady Automated Attacks:", "Bot-driven card-testing and cross-timezone stolen-card usage persist overnight, inflating hourly fraud concentration."),
            ("Operational Policy:", "Tighten step-up 3DS/OTP authentication thresholds during overnight windows to maximize fraud capture at low daytime friction."),
            ("Production Feature Tip:", "Convert elapsed timestamps to cyclical sin/cos hour-of-day encodings for multi-month live deployment."),
        ],
        accent=C_OXBLOOD,
    )

    # 7. Evaluation Metrics & Banking Cost Framework (Paired with Chart 10 preview or Metric visual!)
    s7 = d._slide(C_PAPER)
    y7 = d._chrome(s7, "02 | Evaluation & Economics", "PR-AUC & Exact Holdout Dollar Cost Prevent the 0.95 ROC-AUC False-Alarm Trap", "Cost formula: Total Cost = Σ Amount(Missed Fraud) + $10 × False Positives · Holdout exposure = $14,766.31")
    d._fin_table(
        s7, Inches(0.55), y7 + Inches(0.04),
        ["Metric", "Basis", "Why It Matters Under 0.167% Skew", "Role"],
        [
            ["PR-AUC (AP)", "∫ P(R) dR", "Penalizes false positives in top-ranked alerts directly", "Primary Rank"],
            ["ROC-AUC", "∫ TPR dFPR", "GaussianNB hits 0.947 ROC yet triggers 1,250+ FP", "Secondary"],
            ["F1 @ 0.50", "2PR/(P+R)", "Exposes Bayes prior shift under SMOTE/ADASYN", "Diagnostic"],
            ["Optimal F1", "max_τ F1(τ)", "Measures true achievable precision-recall balance", "Operational"],
            ["MCC", "4-quadrant r", "Balanced correlation immune to class-ratio skew", "Summary"],
            ["Cost (USD)", "FN$ + $10·FP", "Ties alerts directly to bank P&L ($14,766 → $3,823)", "Executive KPI"],
        ],
        [1.45, 1.35, 3.65, 1.25], font_size=8.4, highlight_rows={1, 6}, row_h=0.38,
    )
    # Right side visual: Chart 24 left/right showing ROC-vs-PR paradox!
    d._place_chart(s7, "24_v2_lr_gnb_paradox.png", Inches(8.42), y7 + Inches(0.02), Inches(4.36), Inches(2.80))
    d._em_bullets(s7, Inches(8.45), y7 + Inches(2.90), Inches(4.30), Inches(1.90), [
        ("Concrete Proof:", "GaussianNB scores 0.95 ROC-AUC yet only 0.06 PR-AUC — proving ROC-AUC alone is dangerous at 599:1 skew."),
        ("Real Dollar Anchor:", "Every missed fraud loses its actual transaction Amount; every false alert costs $10 in analyst review / customer friction."),
    ], size=9.6, space_after=5.5)
    d._bottom_strip(s7, [
        ("NO-MODEL LOSS", "Approving all 56,746 unseen holdout transactions loses $14,766.31 across 95 frauds.", C_OXBLOOD),
        ("CHAMPION COST", f"{best_cost_row['Variation']} reduces total holdout cost to ${best_cost_row['Opt_Total_Cost_USD']:,.2f} (−{savings_pct:.1f}%).", C_PINE),
        ("CALIBRATION VALUE", "Threshold tuning alone saves $13k–$48k on resampled linear & boosting models by eliminating FP floods.", C_SLATE),
    ])

    # 8. SMOTE vs ADASYN Empirical Proof (Chart 18 Full + Strip)
    d.add_chart_full_strip_slide(
        "03 | Resampling Mechanics",
        "SMOTE vs. ADASYN: 1:1 Balancing Boosts Mean Recall (+11 pp) Yet Slashes Uncalibrated Precision",
        "10-algorithm regime averages on unseen 56,746-row holdout · SMOTE: 453,204 train rows · ADASYN: 453,169 train rows",
        "18_v2_regime_summary_bars.png",
        [
            ("SMOTE (UNIFORM k-NN)", "x_syn = x_i + λ(x_nn − x_i) · Highest 10-model mean PR-AUC (0.6581) & Opt-F1 (0.7305); lifts bagging & LightGBM.", C_PINE),
            ("ADASYN (BORDERLINE)", "g_i ∝ Δ_i/K · Highest mean Recall (0.815), but boundary-noise synthesis pushes default Precision down to 0.326.", C_OCHRE),
            ("BAYES PRIOR SHIFT", "Raising π from 0.167% → 50% adds +6.39 log-odds; recalibrating cutoffs recovers +0.239 (SMOTE) & +0.322 (ADASYN) mean F1.", C_OXBLOOD),
        ],
    )

    # 9. Optimal Threshold Shift Map (Chart 25 Left)
    d.add_chart_rail_slide(
        "03 | Threshold Calibration",
        "Optimal Probability Cutoffs Shift From ~0.40 (Original) Toward 0.85–0.99 Under Resampling",
        "Source: Exact Optimal-F1 probability thresholds (τ*) across all 30 models on holdout PR curves",
        "25_v2_threshold_shift_map.png", "left",
        hero=("+6.39", "Log-Odds Prior Shift", "Induced by 1:1 balancing (0.167% → 50% fraud prior)", C_OXBLOOD),
        bullets=[
            ("Original Calibration:", "XGBoost (0.455), CatBoost (0.514), and Random Forest (0.502) already peak near 0.45–0.52 because training priors match production."),
            ("SMOTE / ADASYN Shift:", "Optimal cutoffs jump to 0.738 (Extra Trees), 0.90+ (XGBoost/CatBoost/LR), and 0.99+ (ADASYN LR) to restore precision."),
            ("Actionable Engineering Rule:", "Whenever training with SMOTE or ADASYN, tune τ* on a holdout validation PR curve or apply Bayes log-odds correction before deployment."),
        ],
        accent=C_OXBLOOD,
    )

    # 10. Environment, Packages & Compute Audit (Visual Runtime + Clean Table)
    s10 = d._slide(C_PAPER)
    y10 = d._chrome(s10, "03 | Environment Audit", "All 25 Required Python Packages Audited & Verified (Python 3.11, 8 Cores, NVIDIA GPU)", "Automated audit via scripts/check_env.py · 20 pre-installed + 5 installed (umap-learn, gradio, fastapi, uvicorn, python-multipart)")
    d._fin_table(
        s10, Inches(0.55), y10 + Inches(0.02),
        ["Layer", "Packages", "Audit", "Verified Versions"],
        [
            ["Core Math", "numpy, pandas, scipy, joblib", "Present", "numpy 2.4.6, pandas 2.3.3, scipy 1.17.0"],
            ["ML & Sampling", "scikit-learn, imbalanced-learn", "Present", "sklearn 1.8.0, imblearn 0.14.2"],
            ["GBDT Engines", "xgboost, lightgbm, catboost", "Present", "xgb 3.1.3, lgbm 4.7.0, catboost 1.2.10"],
            ["Manifold DR", "umap-learn, numba, pynndescent", "Installed", "umap-learn 0.6.1, numba 0.68.1"],
            ["Web & API", "gradio, fastapi, uvicorn, multipart", "Installed", "gradio 6.34.0, fastapi 0.170.1"],
            ["Viz & Reports", "matplotlib, seaborn, plotly, pptx, docx", "Present", "mpl 3.10.8, plotly 6.5.1, pptx 1.0.2"],
            ["Cloud Backup", "google-api-python-client, google-auth", "Present", "google-api-python-client 2.204.1"],
        ],
        [1.35, 2.75, 0.95, 2.75], font_size=8.2, highlight_rows={4, 5}, row_h=0.35,
    )
    # Right visual: Native wall-clock runtime budget breakdown across experiment phases
    rx10 = 8.62
    d._text(s10, Inches(rx10), y10 + Inches(0.04), Inches(4.15), Inches(0.24), "VERIFIED EXPERIMENT RUNTIME BUDGET", size=8.4, font=F_MONO, bold=True, color=C_MUTED)
    phases = [
        ("30 Basic: Original (10)", 237.2, C_INK),
        ("30 Basic: SMOTE (10)", 522.0, C_PINE),
        ("30 Basic: ADASYN (10)", 455.8, C_OCHRE),
        ("24 DR: PCA + t-SNE + UMAP", 513.0, C_SLATE),
    ]
    py = y10 + Inches(0.38)
    for lbl, secs, col in phases:
        d._text(s10, Inches(rx10), py, Inches(4.15), Inches(0.22), f"{lbl}  —  {secs/60:.1f} min ({secs:.0f}s)", size=8.8, font=F_MONO, color=C_INK)
        d._rect(s10, Inches(rx10), py + Inches(0.25), Inches(4.05), Inches(0.18), C_STONE)
        d._rect(s10, Inches(rx10), py + Inches(0.25), Inches(4.05 * (secs / 550.0)), Inches(0.18), col)
        py += Inches(0.56)
    d._em_bullets(s10, Inches(rx10), y10 + Inches(2.74), Inches(4.15), Inches(2.05), [
        ("Total Compute:", "28.8 minutes wall-clock for all 54 pipelines on 8 CPU cores."),
        ("Numba Cache:", ".numba_cache + NUMBA_THREADING_LAYER=workqueue cuts UMAP repeat imports from 144s to <2s."),
        ("Reproducibility:", "All dependencies pinned in requirements.txt & ENVIRONMENT_PACKAGES.md."),
    ], size=9.4, space_after=5.0)
    d._bottom_strip(s10, [
        ("INSTALL COMMAND", "pip install umap-learn gradio fastapi uvicorn python-multipart", C_PINE),
        ("VERIFICATION SCRIPT", "python scripts/check_env.py → 25 / 25 required packages verified.", C_SLATE),
        ("SERVICE TESTS", "python scripts/verify_services.py → FastAPI (6 routes) & Gradio (77 blocks) PASS.", C_OXBLOOD),
    ])

    # 11 & 12. Visual 30-Model Leaderboards (Table + Native PR-AUC Bar Rail!)
    lb_h = ["#", "Model Variation", "Regime", "PR-AUC", "ROC", "F1(0.5)", "Opt-F1", "Prec", "Rec", "Opt Cost", "Time"]
    lb_w = [0.36, 2.38, 0.80, 0.78, 0.72, 0.72, 0.72, 0.66, 0.66, 0.90, 0.66]

    def lb_data(a, b):
        sl = df_b.iloc[a:b]
        rows = [
            [str(i + 1), r["Variation"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
             f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
             f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
            for i, (_, r) in enumerate(sl.iterrows(), start=a)
        ]
        return rows, sl["PR_AUC"].tolist()

    r1, p1 = lb_data(0, 15)
    d.add_visual_leaderboard_slide(
        "04 | 30-Model Leaderboard (1–15)",
        "Top 15 Variations: Tree Ensembles & MLP Hold Every Position Above 0.755 PR-AUC",
        "Ranked by holdout PR-AUC (N = 56,746 unseen txns; 95 frauds) · Full CSV: results/basic_30_results.csv",
        lb_h, r1, lb_w, p1, highlight_rows={1, 2, 3},
        strip_items=[
            ("#1 ORIGINAL", "XGBoost (Original): 0.8305 PR-AUC · 0.8538 Opt-F1 · $3,823 cost (6.2s).", C_PINE),
            ("#1 SMOTE", "Extra Trees (SMOTE): 0.8121 PR-AUC · 0.8471 Opt-F1 · 80.0% recall.", C_SLATE),
            ("#1 ADASYN", "CatBoost (ADASYN): 0.7994 PR-AUC · 0.8229 Opt-F1 · $3,879 cost.", C_OCHRE),
        ],
    )
    r2, p2 = lb_data(15, 30)
    d.add_visual_leaderboard_slide(
        "04 | 30-Model Leaderboard (16–30)",
        "Ranks 16–30: Single Trees, Linear Models & Naive Bayes Lag Ensembles on Precision",
        "Notice ROC-AUC remains 0.94–0.97 even where default-0.50 F1 collapses below 0.12 due to false-alarm floods",
        lb_h, r2, lb_w, p2, highlight_rows=set(),
        strip_items=[
            ("LIGHTGBM SHIFT", "Ranks #27 on Original (0.3317) → jumps to #15 on ADASYN (0.7556) & #16 on SMOTE (0.7499).", C_PINE),
            ("EXTREME RECALL", "AdaBoost (ADASYN) hits 90.5% peak recall, yet costs $38,739 uncalibrated vs $4,241 tuned.", C_OCHRE),
            ("NAIVE BAYES TRAP", "GaussianNB posts ~0.95 ROC-AUC across all 3 regimes yet ranks #28–#30 (<0.062 PR-AUC).", C_OXBLOOD),
        ],
    )

    # 13. Chart 04: PR-AUC Matrix
    d.add_chart_rail_slide(
        "04 | 10×3 Matrix",
        "PR-AUC Heatmap: Original Peaks for XGBoost/CatBoost/MLP; SMOTE Lifts Bagging & LightGBM",
        "Source: 10 algorithms × 3 sampling regimes on identical unseen holdout split",
        "04_basic30_prauc_heatmap.png", "left",
        hero=("0.8305", "Peak PR-AUC (30 Basic)", "XGBoost (Original) edges CatBoost (0.8248) & MLP (0.8199)", C_PINE),
        bullets=[
            ("Mean Nuance:", "SMOTE edges the 10-model average (0.6581 vs 0.6552) strictly because it rescues LightGBM (+0.418); across the other 9 models, Original leads."),
            ("Bagging Boost:", "Extra Trees (+0.0036) & Random Forest (+0.0173) both gain PR-AUC with SMOTE as randomized forests average out interpolation noise."),
            ("SMOTE Beats ADASYN 7–3:", "Uniform minority interpolation outperforms borderline-weighted ADASYN on 7 of 10 algorithms."),
            ("Advancing to DR:", f"Top 4 distinct algorithms ({', '.join(top4)}) advance to PCA, Parametric t-SNE, and UMAP."),
        ],
    )

    # 14. Chart 07: Top 15 Ranking
    d.add_chart_full_strip_slide(
        "04 | Top Performers",
        "Eight Variations Exceed 0.80 PR-AUC — Split Evenly Across Original (4) and SMOTE (4)",
        "Source: results/basic_30_results.csv ranked by holdout PR-AUC with calibrated Optimal F1",
        "07_basic30_top12_ranking.png",
        [
            ("HIGHEST PRECISION", "Extra Trees (Original) hits 98.6% precision (only 1 FP in 56,651 legit txns) at 73.7% recall.", C_PINE),
            ("HIGHEST CALIBRATED F1", "XGBoost (Original) leads Optimal F1 at 0.8538, followed by Extra Trees (Original) at 0.8503.", C_SLATE),
            ("BEST RESAMPLED F1", "XGBoost (SMOTE) reaches 0.8488 Optimal F1 once calibrated away from the biased 0.50 cutoff.", C_OCHRE),
        ],
    )

    # 15. Chart 05: Default vs Optimal F1
    d.add_chart_full_strip_slide(
        "04 | Prior-Shift Proof",
        "Threshold Calibration Rescues +0.20 to +0.78 F1 Lost to SMOTE & ADASYN Prior Shift",
        "Left: naive p >= 0.50 cutoff · Right: optimal F1 threshold selected along each model's Precision–Recall curve",
        "05_basic30_f1_vs_bestf1_heatmap.png",
        [
            ("LOGISTIC REGRESSION", "ADASYN default F1 = 0.0331 (Precision 1.7%) → calibrated Opt-F1 = 0.8090 (+0.776 recovery!).", C_OXBLOOD),
            ("ADABOOST", "SMOTE default F1 = 0.1125 → calibrated Opt-F1 = 0.8000; ADASYN 0.0452 → 0.7778.", C_OCHRE),
            ("DEPLOYMENT MANDATE", "Always decouple training resampling from the operating decision cutoff; never deploy p >= 0.50 on resampled models.", C_PINE),
        ],
        accent=C_OXBLOOD,
    )

    # 16. Chart 06: Precision-Recall Shift
    d.add_chart_rail_slide(
        "04 | Operating Points",
        "SMOTE & ADASYN Push Models Rightward (+11 pp Recall) & Downward (−45 pp Precision)",
        "Source: Default 0.50 operating points across Original → SMOTE (solid) & ADASYN (dashed)",
        "06_basic30_precision_recall_shift.png", "right",
        hero=("−44.8 pp", "Mean Precision Drop (ADASYN)", "0.774 (Original) → 0.438 (SMOTE) → 0.326 (ADASYN) @ 0.50", C_OXBLOOD),
        bullets=[
            ("Recall Surge:", "Mean Recall rises from 0.708 (Original) to 0.808 (SMOTE) and 0.815 (ADASYN), catching ~10 more frauds per 95 holdout cases."),
            ("Bagging Resilience:", "Extra Trees (SMOTE: 0.826) and Random Forest (SMOTE: 0.833) maintain >82% precision even at default 0.50."),
            ("Customer Friction Tax:", "Deploying uncalibrated LR/AdaBoost resampled models would falsely decline 16–58 good cardholders per fraud caught."),
        ],
        accent=C_OXBLOOD,
    )

    # 17. Chart 08: ROC vs PR Curves
    d.add_chart_full_strip_slide(
        "04 | Curve Diagnostics",
        "ROC Curves Cluster Near 0.96–0.98; Precision–Recall Curves Expose True Top-End Separation",
        "Best variation of each of the Top 6 distinct algorithms on unseen holdout test set",
        "08_basic30_roc_pr_curves.png",
        [
            ("HIGH-PRECISION PLATEAU", "XGBoost, CatBoost, and Extra Trees sustain >90% precision all the way to ~73% recall.", C_PINE),
            ("STEALTH FRAUD CEILING", "Precision drops steeply past 80% recall across all models, marking ~15–20 stealth frauds indistinguishable from legit traffic.", C_OXBLOOD),
            ("RANKING SENSITIVITY", "ROC-AUC varies by just 0.021 between #1 XGBoost (0.978) and #6 LightGBM (0.956), while PR-AUC reveals a 0.075 gap.", C_SLATE),
        ],
    )

    # 18. Chart 09: Confusion Matrices
    d.add_chart_full_strip_slide(
        "04 | Confusion Diagnostics",
        "Top-2 Ensembles Trigger Only 2–3 False Alarms Out of 56,651 Legitimate Rows on Original Data",
        "Exact holdout confusion matrices at cutoff 0.50 for XGBoost (#1) and CatBoost (#2)",
        "09_basic30_confusion_matrices.png",
        [
            ("ORIGINAL PRECISION", "XGBoost: 71 TP, 3 FP, 24 FN (0.005% FPR). CatBoost: 71 TP, 2 FP, 24 FN (0.0035% FPR).", C_PINE),
            ("SMOTE SHIFT", "XGBoost SMOTE catches +4 more frauds (75 TP) while multiplying false alarms 15× (3 → 45 FP) before calibration.", C_OCHRE),
            ("ADASYN SHIFT", "CatBoost ADASYN reaches 78 TP (82.1% recall) while raising FP from 2 → 109 until cutoff is recalibrated.", C_OXBLOOD),
        ],
    )

    # 19–24: 6 DEDICATED VISUAL + SCORECARD FAMILY DEEP-DIVES (EVERY SLIDE HAS A BESPOKE 2-PANEL CHART!)
    d.add_chart_plus_scorecard_slide(
        "05 | Family Deep-Dive 1/6",
        "XGBoost (#1 Overall): L2 Histogram Trees Lead PR-AUC (0.8305), Opt-F1 (0.8538) & Cost ($3,823)",
        "200 trees, max_depth=6, lr=0.08, subsample=0.8, colsample_bytree=0.8, tree_method='hist'",
        "19_v2_xgboost_scorecard.png", df_b, ["XGBoost"],
        [
            ("Champion Calibration:", "Original XGBoost achieves 95.9% precision (71 TP, 3 FP) and tuned cutoff 0.455 cuts holdout cost to $3,823 (74.1% loss reduction)."),
            ("Resampling Trade-Off:", "SMOTE (+4 TP, 45 FP) & ADASYN (+5 TP, 68 FP) raise raw recall to 79–80% while diluting PR-AUC slightly; Opt-F1 remains high (0.849)."),
            ("Real-Time Speed:", "Trains on 227k rows in 6.2s and serves live FastAPI requests in 4.6–5.3 ms."),
        ],
        accent=C_PINE,
    )

    d.add_chart_plus_scorecard_slide(
        "05 | Family Deep-Dive 2/6",
        "CatBoost (#2) & MLP Neural Net (#3): Oblivious Trees & Neural Hyperplanes Clear 0.82 PR-AUC",
        "CatBoost: 250 symmetric depth-6 trees (lr=0.08) · MLP: StandardScaler + (64→32) ReLU + Adam + early stopping",
        "20_v2_catboost_mlp_scorecard.png", df_b, ["CatBoost", "MLP Neural Net"],
        [
            ("CatBoost Regularization:", "Only 2 FP in 56,651 legit rows on Original (0.8248 PR-AUC) and #1 ADASYN score of all 10 models (0.7994, $3,879 cost)."),
            ("MLP Non-Tree Diversity:", "Learns smooth oblique hyperplanes in 8.2s (0.8199 PR-AUC, 4 FP on Original), ideal for stacking with tree ensembles."),
            ("Shadow Challenger:", "Pairing XGBoost with CatBoost + MLP adds architectural diversity without sacrificing speed."),
        ],
        accent=C_SLATE,
    )

    d.add_chart_plus_scorecard_slide(
        "05 | Family Deep-Dive 3/6",
        "Bagging Ensembles (Extra Trees & Random Forest): SMOTE Lifts Both; Extra Trees Runs 7× Faster",
        "100 trees, max_depth=18–20, min_samples_leaf=2, n_jobs=-1",
        "21_v2_bagging_smote_lift.png", df_b, ["Extra Trees", "Random Forest"],
        [
            ("Unique SMOTE Lift:", "Randomized parallel trees average out synthetic boundary noise, boosting Extra Trees (0.8085→0.8121) & RF (0.7941→0.8114) while hitting 79–80% recall."),
            ("Peak Precision:", "Extra Trees (Original) records the single lowest false-positive count of all 30 models (only 1 FP = 98.6% precision!)."),
            ("Compute Advantage:", "Extra Trees dominates Random Forest on both PR-AUC and speed (7.7s vs 54.7s Original; 30.1s vs 112.7s SMOTE)."),
        ],
        accent=C_PINE,
    )

    d.add_chart_plus_scorecard_slide(
        "05 | Family Deep-Dive 4/6",
        "LightGBM Case Study: Leaf-Wise Instability on 599:1 Skew Rescued (+0.424 PR-AUC) by Resampling",
        "200 trees, num_leaves=31, lr=0.06, subsample=0.8, colsample_bytree=0.8 (default regularization)",
        "22_v2_lightgbm_rescue_story.png", df_b, ["LightGBM"],
        [
            ("Instability Diagnosis:", "Aggressive leaf-wise splitting on just 378 minority rows without explicit L2/class-weight guards blew up leaf gradients (PR-AUC 0.3317, 228 FP)."),
            ("Resampling Rescue:", "Balancing class gradients via SMOTE (0.7499, Opt-F1 0.8324) and ADASYN (0.7556, Opt-F1 0.8256, Cost $4,154) restored convergence in 7.3s."),
            ("Practical Rule:", "GBDT engines are not interchangeable under default settings at 600:1 skew — LightGBM requires explicit class weights, reg_lambda, or resampling."),
        ],
        accent=C_OXBLOOD,
    )

    d.add_chart_plus_scorecard_slide(
        "05 | Family Deep-Dive 5/6",
        "AdaBoost & Decision Tree: 90.5% Peak Recall Comes With a $38.7k Uncalibrated Cost Cliff",
        "AdaBoost: 50 depth-2 trees, lr=0.5 · CART: max_depth=12, min_samples_leaf=4",
        "23_v2_adaboost_cart_tradeoff.png", df_b, ["AdaBoost", "Decision Tree"],
        [
            ("AdaBoost Recall Peak:", "Exponential reweighting pushes AdaBoost (ADASYN) to 90.5% recall (86/95 frauds caught), yet triggers 3,663 FP ($38,739) until calibration slashes cost 89% to $4,241."),
            ("Single-Tree Fragility:", "CART (Original) gives readable rules (0.790 F1, 6 FP) but degrades sharply under SMOTE (0.363 PR-AUC) as synthetic points induce noisy splits."),
            ("Compute Bottleneck:", "Single-threaded AdaBoost took 288s on SMOTE (46× slower than XGBoost) with −0.087 lower PR-AUC."),
        ],
        accent=C_OCHRE,
    )

    d.add_chart_plus_scorecard_slide(
        "05 | Family Deep-Dive 6/6",
        "Linear & Generative Baselines: Calibrated LR Hits 0.811 F1; GaussianNB Fails Precision",
        "Logistic Regression (L2, C=1.0, L-BFGS) · Gaussian Naive Bayes (var_smoothing=1e-9)",
        "24_v2_lr_gnb_paradox.png", df_b, ["Logistic Regression", "Gaussian Naive Bayes"],
        [
            ("Logistic Regression Role:", "Trains in 0.9–3.0s and reaches 0.8114 Opt-F1 ($3,902 calibrated cost on SMOTE) — ideal zero-latency fallback & browser-side explainer."),
            ("ADASYN Prior-Shift Proof:", "LR (ADASYN) beats Original in PR-AUC (0.708 vs 0.695) yet incurs 5,038 FP ($52,132) at p>=0.50 before calibration restores Opt-F1 to 0.809."),
            ("GaussianNB Disqualification:", "Heavy fraud kurtosis violates conditional Gaussianity, creating 1,250–2,400+ FP across every regime (PR-AUC < 0.062 despite 0.95 ROC-AUC)."),
        ],
        accent=C_SLATE,
    )

    # 25. Feature Importance Consensus
    d.add_chart_rail_slide(
        "06 | Interpretability",
        "All Five Tree Ensembles Converge on V14, V17, V12, V10 & V11 as Core Fraud Drivers",
        "Source: Normalized feature importances extracted from XGBoost, LightGBM, CatBoost, RF & Extra Trees",
        "12_feature_importance_consensus.png", "left",
        hero=("5 / 5", "Ensemble Signal Consensus", "Identical top-5 predictors across bagging & boosting", C_PINE),
        bullets=[
            ("Structural Agreement:", "Depth-wise, leaf-wise, oblivious, and randomized trees independently anchor on V14, V17, V12, V10, and V11."),
            ("Interaction Lift:", "Despite near-zero linear correlation (|r| < 0.01), Amount and Time earn consistent split gain inside deeper tree branches."),
            ("Drift Governance:", "Track daily Population Stability Index (PSI) on V14, V17, V12, and V10 to detect novel attack campaigns before chargebacks arrive."),
        ],
    )

    # 26. Financial Cost Simulation
    d.add_chart_full_strip_slide(
        "06 | Banking ROI",
        f"Calibrated Ensembles Cut 48-Hour Holdout Loss From ${eda['test_total_fraud_usd']:,.0f} to ${best_cost_row['Opt_Total_Cost_USD']:,.0f} ({savings_pct:.1f}% Saved)",
        "Total Holdout Cost = Actual USD Amount of Missed Frauds (FN) + $10 Investigation/Friction Cost per False Positive",
        "10_basic30_financial_cost.png",
        [
            ("LOWEST NET LOSS", f"{best_cost_row['Variation']}: ${best_cost_row['Opt_Total_Cost_USD']:,.2f} total holdout cost (${dollars_saved:,.2f} saved on 56.7k txns).", C_PINE),
            ("COST RUNNERS-UP", "CatBoost (ADASYN) calibrated ($3,879) and Logistic Regression (SMOTE) calibrated ($3,902) rival top GBDTs on dollar loss.", C_SLATE),
            ("SCALED IMPACT", "At 1M weekly transactions, cutting net loss 74.1% avoids ~$193k/week (~$10M/year) in fraud + alert overhead.", C_OXBLOOD),
        ],
    )

    # 27. Compute Efficiency & Latency Frontier
    d.add_chart_rail_slide(
        "06 | System Efficiency",
        "Efficiency Frontier: XGBoost & CatBoost Deliver >0.82 PR-AUC in 6–12s Training Time",
        "Training time (log scale) vs. holdout PR-AUC; bubble area proportional to inference ms per 1,000 txns",
        "11_basic30_speed_vs_prauc.png", "right",
        hero=("6.2 sec", "Champion Training Time", "XGBoost (Original) · 1.4 ms / 1k batch inference", C_PINE),
        mini_table=(
            ["Model (Original)", "PR-AUC", "Train", "ms/1k"],
            [["XGBoost", "0.8305", "6.2s", "1.4"], ["CatBoost", "0.8248", "12.0s", "1.1"], ["MLP Neural Net", "0.8199", "8.2s", "0.9"], ["Extra Trees", "0.8085", "7.7s", "6.8"], ["Random Forest", "0.7941", "54.7s", "7.4"]],
            [1.62, 0.88, 0.88, 0.88],
        ),
        bullets=[
            ("Real-Time SLA Margin:", "Histogram GBDTs score thousands of transactions per second on CPU, easily clearing <50 ms authorization SLAs."),
            ("Resampling Compute Tax:", "Doubling training rows to 453k adds 2×–4× training cost (RF 113s, AdaBoost 288s) with lower GBDT PR-AUC."),
        ],
    )

    # 28. Leakage-Free Dimensionality Reduction Protocol & Parametric t-SNE
    s28 = d._slide(C_PAPER)
    y28 = d._chrome(s28, "07 | Dimensionality Reduction Protocol", "Leakage-Free Parametric t-SNE (R² = 0.9688) Enables Fair Out-of-Sample Testing With PCA & UMAP", "All 24 DR pipelines evaluated on the identical unseen 56,746-row holdout test set")
    dr_stages = [
        ("1. Z-SCORE", "Train StandardScaler", "Zero-mean / unit-var fit\nstrictly on X_train\nacross all 30 features.", C_INK),
        ("2. ANCHOR", "Stratified Subset", "100% of train frauds (378)\n+ 8k (t-SNE) / 12k (UMAP)\nrandom legit train rows.", C_SLATE),
        ("3. FIT", "PCA / t-SNE / UMAP", "PCA on full train;\nt-SNE (perplexity=30) &\nUMAP (n_neighbors=15).", C_PINE),
        ("4. TRANSFORM", "Out-of-Sample Map", "PCA & UMAP: .transform()\nt-SNE: MLPRegressor\nencoder (R² = 0.9688).", C_OCHRE),
        ("5. CLASSIFY", "Top 4 Models", "XGBoost, CatBoost,\nMLP Neural Net &\nExtra Trees on Z_test.", C_OXBLOOD),
    ]
    x28 = 0.55
    for i, (tag, hd, bd, acc) in enumerate(dr_stages):
        d._rect(s28, Inches(x28), y28 + Inches(0.12), Inches(2.25), Inches(2.18), C_WHITE, border_color=C_RULE, border_pt=0.7)
        d._rect(s28, Inches(x28), y28 + Inches(0.12), Inches(2.25), Inches(0.065), acc)
        d._text(s28, Inches(x28 + 0.14), y28 + Inches(0.26), Inches(1.97), Inches(0.20), tag, size=8.5, font=F_MONO, bold=True, color=acc)
        d._text(s28, Inches(x28 + 0.14), y28 + Inches(0.48), Inches(1.97), Inches(0.30), hd, size=12.5, font=F_SERIF, bold=True, color=C_INK)
        d._text(s28, Inches(x28 + 0.14), y28 + Inches(0.84), Inches(1.97), Inches(1.38), bd, size=9.3, font=F_MONO, color=C_INK2, spacing=1.24)
        if i < 4:
            d._text(s28, Inches(x28 + 2.25), y28 + Inches(1.04), Inches(0.245), Inches(0.35), "→", size=16, font=F_SANS, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        x28 += 2.495

    d._text(s28, Inches(0.55), y28 + Inches(2.55), Inches(12.2), Inches(0.24), "TECHNICAL SUMMARY OF EVALUATED DIMENSIONALITY REDUCTION ENGINES", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    d._fin_table(
        s28, Inches(0.55), y28 + Inches(2.85),
        ["Method", "Underlying Geometry", "Dims", "Out-of-Sample Projection", "Fit+Transform", "Best Pipeline PR-AUC"],
        [
            ["PCA", "Global linear orthogonal projection", "15, 10, 2", "Exact matrix projection", "0.03 – 0.04 s", "0.7306 (PCA-10D + CatBoost)"],
            ["Parametric t-SNE", "Local Student-t neighborhood KL", "2D", "Train-only MLP (R²=0.9688)", "57.43 s", "0.4885 (t-SNE-2D + Extra Trees)"],
            ["UMAP", "Fuzzy simplicial Riemannian manifold", "10D, 2D", "Native .transform(X_test)", "29.5s / 251s", "0.6377 (UMAP-2D + Extra Trees)"],
        ],
        [1.75, 2.85, 1.05, 2.35, 1.55, 2.68], font_size=8.6, highlight_rows={1, 3}, row_h=0.36,
    )
    d._bottom_strip(s28, [
        ("WHY 100% FRAUD ANCHOR", "Uniform 10k subsampling keeps only ~17 frauds; including all 378 train frauds preserves manifold geometry cleanly.", C_PINE),
        ("ZERO TEST CONTAMINATION", "Unseen test transactions never enter PCA covariance, t-SNE perplexity graphs, or UMAP k-NN graphs.", C_SLATE),
    ])

    # 29. PCA Scree Plot
    cum10 = dr_meta["pca_cumulative_variance"][9] * 100
    cum15 = dr_meta["pca_cumulative_variance"][14] * 100
    cum2 = dr_meta["pca_cumulative_variance"][1] * 100
    d.add_chart_rail_slide(
        "07 | PCA Eigenspectrum",
        f"Flat PCA Spectrum Confirms V1–V28 Are Pre-Orthogonalized (10D = {cum10:.1f}% Variance)",
        "Source: Standardized PCA across all 30 features fitted strictly on training split (N = 226,980)",
        "13_dr_pca_scree.png", "left",
        hero=(f"{cum10:.1f}%", "Variance at PCA-10D", f"PCA-2D = {cum2:.1f}% · PCA-15D = {cum15:.1f}% (no sharp elbow)", C_OXBLOOD),
        bullets=[
            ("Double-PCA Effect:", "Because V1–V28 are already principal components of original bank features, each standardized component explains ~3.3% uniform variance."),
            ("Signal Truncation:", "PCA maximizes global variance rather than fraud separation — truncating to 2D drops V14/V17 axes and collapses PR-AUC to 0.028."),
            ("10D Sweet Spot:", "PCA-10D + CatBoost (0.7306) edges PCA-15D + CatBoost (0.7262) by filtering noisy mid-spectrum variance."),
        ],
        accent=C_OXBLOOD,
    )

    # 30. 2D Manifolds Comparison
    d.add_chart_full_strip_slide(
        "07 | 2D Manifold Maps",
        "Unseen Holdout Maps: UMAP & Parametric t-SNE Isolate Fraud Pockets Invisible to Linear PCA-2D",
        "All 95 unseen holdout frauds (oxblood) overlaid on 4,000 random holdout legitimate transactions (stone)",
        "14_dr_2d_manifolds.png",
        [
            ("PCA-2D COLLAPSE", "Linear 2D mixes frauds directly into the vertical legit axis → CatBoost PR-AUC = 0.0284, F1 = 0.000.", C_OXBLOOD),
            ("PARAMETRIC t-SNE-2D", "Out-of-sample MLP encoder (R²=0.969) isolates a tight left-hand fraud cluster → Extra Trees PR-AUC = 0.4885.", C_SLATE),
            ("UMAP-2D WINNER", "Concentrates frauds into crisp peripheral islands (y≈14) → Extra Trees PR-AUC = 0.6377, Opt-F1 = 0.7296.", C_PINE),
        ],
    )

    # 31. Compression Hierarchy Lollipop (Chart 26 Left)
    d.add_chart_rail_slide(
        "07 | 2D Non-Linear Breakthrough",
        "Dimensionality Hierarchy: UMAP-2D Achieves 22.4× Higher PR-AUC Than Linear PCA-2D",
        "Best holdout PR-AUC achieved across all 4 classifiers at each compressed representation",
        "26_v2_dr_hierarchy_lollipop.png", "left",
        hero=("22.4×", "UMAP-2D vs. PCA-2D Gain", "0.6377 (UMAP-2D) vs 0.4885 (t-SNE-2D) vs 0.0284 (PCA-2D)", C_PINE),
        bullets=[
            ("Non-Linear Manifold Advantage:", "At 2 dimensions, UMAP preserves global + local fraud cluster geometry far better than both linear PCA and local-only t-SNE."),
            ("UMAP-2D Beats UMAP-10D:", "Extra Trees on UMAP-2D (0.6377) slightly outperforms UMAP-10D (0.6307) while fitting 8.5× faster (29.5s vs 251s)."),
            ("30D Still Wins Primary Scoring:", "Full 30D XGBoost (0.8305) retains a +0.100 PR-AUC edge over the best compressed pipeline (PCA-10D + CatBoost at 0.7306)."),
        ],
    )

    # 32. Visual Advanced DR Leaderboard (Top 15 + Native PR-AUC Bar Rail!)
    adv_h = ["#", "DR Pipeline", "Method", "Dims", "PR-AUC", "Δ vs 30D", "ROC", "F1(0.5)", "Opt-F1", "Opt Cost", "Time"]
    adv_w = [0.36, 2.38, 1.62, 0.52, 0.76, 0.80, 0.72, 0.70, 0.70, 0.86, 0.60]
    adv15 = df_adv.head(15)
    adv_rows = [
        [str(i + 1), r["Pipeline"], r["DR_Method"], f"{int(r['Dimensions'])}D",
         f"{r['PR_AUC']:.4f}", f"{r['Delta_PR_AUC']:+.4f}", f"{r['ROC_AUC']:.4f}",
         f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
        for i, (_, r) in enumerate(adv15.iterrows())
    ]
    d.add_visual_leaderboard_slide(
        "07 | Advanced DR Leaderboard",
        "Top 15 of 24 Dimensionality Reduction Pipelines Ranked by Unseen Holdout PR-AUC",
        "Full 24-row results in results/advanced_dr_results.csv · Δ PR-AUC measured vs each algorithm's Full 30D Original baseline",
        adv_h, adv_rows, adv_w, adv15["PR_AUC"].tolist(), highlight_rows={1, 2, 9},
        strip_items=[
            ("BEST COMPRESSED", "PCA-10D + CatBoost: 0.7306 PR-AUC (Δ −0.0941) with 67% fewer input features.", C_PINE),
            ("BEST 2D MODEL", "UMAP-2D + Extra Trees (Rank #9): 0.6377 PR-AUC & 0.7296 Opt-F1 from just 2 coordinates.", C_SLATE),
            ("BOTTOM 4 (PCA-2D)", "All four PCA-2D pipelines rank #21–#24 (PR-AUC 0.0016–0.0284, F1 = 0.000).", C_OXBLOOD),
        ],
    )

    # 33. Chart 15: 30D vs DR Grouped Comparison
    d.add_chart_full_strip_slide(
        "07 | Classifier Comparison",
        "Full 30D Features Beat Pure Compression Across All Four Top Algorithms Consistently",
        "Holdout PR-AUC comparing 30D Original against PCA (15/10/2D), UMAP (10/2D), and Parametric t-SNE (2D)",
        "15_dr_performance_comparison.png",
        [
            ("TREE FEATURE SELECTION", "XGBoost, CatBoost & Extra Trees ignore uninformative splits automatically — replacing 30D removes fine threshold signal.", C_PINE),
            ("EXTRA TREES ROBUSTNESS", "Extra Trees leads both non-linear 2D manifolds: UMAP-2D (0.638) and Parametric t-SNE-2D (0.489).", C_SLATE),
            ("MLP COMPRESSION LOSS", "MLP Neural Net drops steepest on 2D non-linear embeddings (UMAP-2D: 0.539; t-SNE-2D: 0.318).", C_OCHRE),
        ],
    )

    # 34. Chart 16: Delta PR-AUC Matrix + Role Guide
    d.add_chart_rail_slide(
        "07 | Production DR Role",
        "Δ PR-AUC Matrix Quantifies Signal Loss & Defines Optimal Role for PCA, t-SNE & UMAP",
        "Source: Reduced-dimension PR-AUC minus Full 30D Original baseline across Top 4 models",
        "16_dr_delta_heatmap.png", "left",
        hero=("−0.087", "Smallest Signal Drop", "PCA-10D + Extra Trees (67% dimensionality cut)", C_SLATE),
        mini_table=(
            ["Reducer", "Best Production Role", "Avoid For"],
            [["PCA", "Drift & storage checks", "2D scoring"], ["Param t-SNE", "Fraud-ring triage map", "Online cutoff"], ["UMAP-2D", "Visual + meta-feature", "Replacing 30D"]],
            [1.12, 1.84, 1.30],
        ),
        bullets=[
            ("Hybrid Feature Augmentation:", "Append UMAP-2D coordinates or PCA reconstruction error *alongside* 30D predictors instead of replacing them."),
            ("Representation Bottleneck:", "Horizontal color bands across all 4 columns prove compression loss comes from projection geometry, not model capacity."),
        ],
        accent=C_SLATE,
    )

    # 35. Production Serving Architecture + Verified Latency Visual (Chart 27) + Live JSON Payload
    s35 = d._slide(C_PAPER)
    y35 = d._chrome(s35, "08 | Serving & API", "Unified Model Bundle Delivers Sub-6ms FastAPI Scoring (<11% of 50ms Payment SLA)", "Verified via scripts/verify_services.py · Run locally: uvicorn api:app --host 127.0.0.1 --port 8000")
    arch_cols = [
        ("ARTIFACT", "model_bundle.joblib", "Top 5 models + RobustScaler\n+ exact feature order + τ*", C_INK),
        ("REST API", "FastAPI (api.py)", "6 Pydantic v2 endpoints:\n/predict, /batch, /csv, /docs", C_SLATE),
        ("LOCAL UI", "Gradio (app.py)", "5-tab Editorial Risk Desk\n+ live Plotly + CSV scanner", C_PINE),
        ("STATIC WEB", "GitHub Pages", "Zero-server docs/ build\n+ KaTeX + client CSV scorer", C_OXBLOOD),
    ]
    x35 = 0.55
    for i, (tag, hd, bd, acc) in enumerate(arch_cols):
        d._rect(s35, Inches(x35), y35 + Inches(0.06), Inches(2.84), Inches(1.42), C_WHITE, border_color=C_RULE, border_pt=0.7)
        d._rect(s35, Inches(x35), y35 + Inches(0.06), Inches(2.84), Inches(0.06), acc)
        d._text(s35, Inches(x35 + 0.12), y35 + Inches(0.18), Inches(2.60), Inches(0.20), tag, size=8.2, font=F_MONO, bold=True, color=acc)
        d._text(s35, Inches(x35 + 0.12), y35 + Inches(0.38), Inches(2.60), Inches(0.28), hd, size=12, font=F_SERIF, bold=True, color=C_INK)
        d._text(s35, Inches(x35 + 0.12), y35 + Inches(0.70), Inches(2.60), Inches(0.70), bd, size=8.9, font=F_MONO, color=C_INK2, spacing=1.2)
        if i < 3:
            d._text(s35, Inches(x35 + 2.84), y35 + Inches(0.62), Inches(0.29), Inches(0.35), "→", size=15, font=F_SANS, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        x35 += 3.13

    # Bottom-left: Chart 27 Latency vs 50ms SLA; Bottom-right: Real verified JSON + Risk Tier table
    d._place_chart(s35, "27_v2_serving_latency_bar.png", Inches(0.55), y35 + Inches(1.66), Inches(6.95), Inches(4.15))
    d._text(s35, Inches(7.72), y35 + Inches(1.68), Inches(5.05), Inches(0.22), "VERIFIED LIVE OUTPUT (POST /predict — HOLDOUT FRAUD)", size=8.1, font=F_MONO, bold=True, color=C_MUTED)
    d._rect(s35, Inches(7.72), y35 + Inches(1.94), Inches(5.05), Inches(2.10), C_DARK)
    d._text(
        s35, Inches(7.90), y35 + Inches(2.04), Inches(4.70), Inches(1.90),
        '{\n  "model_used": "XGBoost (Original)",\n  "threshold_used": 0.45464,\n  "fraud_probability": 0.999708,\n  "prediction": 1, "label": "FRAUD",\n  "risk_tier": "CRITICAL",\n  "latency_ms": 5.251\n}',
        size=9.5, font=F_MONO, color=RGBColor(235, 231, 222), spacing=1.18,
    )
    d._fin_table(
        s35, Inches(7.72), y35 + Inches(4.20),
        ["Risk Tier", "Band", "Automated Action"],
        [["CRITICAL", "p >= 0.85", "Hard decline + SMS"], ["HIGH", "0.455–0.85", "3DS2 / OTP step-up"], ["MODERATE", "0.15–0.455", "Async analyst queue"], ["LOW", "p < 0.15", "Straight approve"]],
        [1.15, 1.35, 2.55], font_size=8.2, highlight_rows={1}, row_h=0.30,
    )

    # 36. Live Editorial Risk-Desk Web App Screenshot
    d.add_chart_rail_slide(
        "08 | Live Web App",
        "Handcrafted Editorial Risk-Desk Web App Deployed Live on GitHub Pages & Local Gradio",
        "Live: https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/  ·  Local Gradio: python app.py (port 7860)",
        "17_risk_desk_web_ui.png", "left",
        hero=("Live", "GitHub Pages + Gradio", "Zero heavy frameworks · forced light-mode legibility", C_PINE),
        bullets=[
            ("Bespoke Editorial Design:", "Warm paper canvas (#F7F5F0), Deep Pine & Oxblood accents, Newsreader serif + JetBrains Mono tabular numerals — zero generic AI template tropes."),
            ("Interactive Transaction Workbench:", "One-click unseen holdout presets, threshold slider, editable feature overrides, probability gauge, and live Plotly log-odds attribution chart."),
            ("Full Benchmark & KaTeX Docs:", "Interactive 10×3 heatmap, SMOTE calibration dumbbell, switchable 2D manifolds (UMAP/t-SNE/PCA), ROC/PR/Cost plots, and KaTeX-typeset formulas."),
            ("Client-Side CSV Scanner:", "Instant zero-server CSV batch anomaly screening in-browser at /gradio-lite.html alongside full 5-ensemble local app.py."),
        ],
    )

    # 37. Closing Production Recommendations
    d.add_closing(best_row, best_cost_row, savings_pct)

    out_path = REPORTS_DIR / "G140A004_CreditCardAnomalyDetection_Report.pptx"
    d.save(out_path)


if __name__ == "__main__":
    generate_pptx_report()
