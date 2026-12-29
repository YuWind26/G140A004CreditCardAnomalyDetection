"""Generate a 38-slide human-crafted Swiss-editorial PowerPoint report (warm paper, Georgia serif, zero AI-slop rounded cards, results on every slide)."""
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

# Warm Editorial Print Palette (matches live Risk-Desk website — zero generic navy/teal SaaS look)
C_PAPER = RGBColor(247, 245, 240)       # #F7F5F0 warm alabaster canvas
C_STONE = RGBColor(238, 234, 226)       # #EEEAE2 subtle callout band
C_WHITE = RGBColor(255, 255, 255)       # #FFFFFF crisp figure/table fill
C_DARK = RGBColor(20, 20, 19)           # #141413 cover/closing charcoal
C_INK = RGBColor(22, 21, 19)            # #161513 primary ink
C_INK2 = RGBColor(58, 54, 49)           # #3A3631 secondary body ink
C_MUTED = RGBColor(107, 100, 91)        # #6B645B caption/meta ink
C_RULE = RGBColor(207, 200, 188)        # #CFC8BC crisp hairline rule
C_PINE = RGBColor(22, 68, 54)           # #164436 primary editorial green
C_PINE_SOFT = RGBColor(234, 243, 239)   # #EAF3EF winner row tint
C_OXBLOOD = RGBColor(142, 31, 24)       # #8E1F18 fraud / alert crimson
C_OXBLOOD_SOFT = RGBColor(251, 238, 237)
C_OCHRE = RGBColor(133, 77, 14)         # #854D0E warning / accent amber
C_SLATE = RGBColor(34, 64, 102)         # #224066 secondary contrast

F_SERIF = "Georgia"
F_SANS = "Segoe UI"
F_MONO = "Consolas"

SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
TOTAL_SLIDES = 38


def _set_cell_borders(cell, top=None, bottom=None, left=None, right=None):
    tcPr = cell._tc.get_or_add_tcPr()
    for side, spec in [("lnT", top), ("lnB", bottom), ("lnL", left), ("lnR", right)]:
        existing = tcPr.find(f"{{http://schemas.openxmlformats.org/drawingml/2006/main}}{side}")
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{side}")
        if spec is None:
            noFill = OxmlElement("a:noFill")
            ln.append(noFill)
        else:
            hex_col, pt_w = spec
            ln.set("w", str(int(pt_w * 12700)))
            solidFill = OxmlElement("a:solidFill")
            srgb = OxmlElement("a:srgbClr")
            srgb.set("val", hex_col)
            solidFill.append(srgb)
            ln.append(solidFill)
        tcPr.append(ln)


class EditorialDeck:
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
        valign=MSO_ANCHOR.TOP, spacing=1.16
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

    def _em_bullets(self, slide, left, top, width, height, items: Sequence[tuple], size=10.5, space_after=6.5):
        """Clean editorial em-dash bullets directly on warm paper (zero boxed containers)."""
        tb = slide.shapes.add_textbox(left, top, width, height)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.01)
        tf.margin_right = Inches(0.01)
        for i, (lead, body) in enumerate(items):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(space_after)
            p.line_spacing = 1.18
            r_dash = p.add_run()
            r_dash.text = "—  "
            r_dash.font.name = F_SANS
            r_dash.font.size = Pt(size)
            r_dash.font.bold = True
            r_dash.font.color.rgb = C_OXBLOOD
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

    def _hero_stat(self, slide, left, top, width, num_txt: str, label: str, sub: str, accent=C_OXBLOOD, num_size=32):
        """Signature Swiss-editorial vertical left accent bar + Georgia serif hero figure directly on paper."""
        self._rect(slide, left, top, Inches(0.06), Inches(1.12), accent)
        self._text(slide, left + Inches(0.18), top - Inches(0.03), width - Inches(0.20), Inches(0.52), num_txt, size=num_size, font=F_SERIF, bold=True, color=accent)
        self._text(slide, left + Inches(0.18), top + Inches(0.49), width - Inches(0.20), Inches(0.26), label, size=10.5, font=F_SANS, bold=True, color=C_INK)
        self._text(slide, left + Inches(0.18), top + Inches(0.76), width - Inches(0.20), Inches(0.38), sub, size=9.2, font=F_SANS, color=C_MUTED)

    def _chrome(self, slide, chapter: str, headline: str, source_note: str, accent=C_PINE):
        """Crisp top editorial header bar + thin rule + clean bottom source/pagination line."""
        # Top short accent dash + chapter kicker
        self._rect(slide, Inches(0.55), Inches(0.32), Inches(0.42), Inches(0.045), accent)
        self._text(slide, Inches(1.08), Inches(0.23), Inches(8.5), Inches(0.22), chapter.upper(), size=8.5, font=F_MONO, bold=True, color=C_MUTED)
        # Editorial Georgia Serif Action Headline
        h_size = 18.0 if len(headline) > 82 else (19.5 if len(headline) > 68 else 21.5)
        self._text(slide, Inches(0.55), Inches(0.48), Inches(12.23), Inches(0.46), headline, size=h_size, font=F_SERIF, bold=True, color=C_INK)
        # Hairline divider rule
        self._rect(slide, Inches(0.55), Inches(0.98), Inches(12.23), Inches(0.015), C_RULE)

        # Clean bottom rule & metadata
        self._rect(slide, Inches(0.55), Inches(7.05), Inches(12.23), Inches(0.012), C_RULE)
        self._text(slide, Inches(0.55), Inches(7.10), Inches(10.5), Inches(0.26), source_note, size=8.2, font=F_MONO, color=C_MUTED)
        self._text(slide, Inches(11.6), Inches(7.10), Inches(1.18), Inches(0.26), f"{self.num} / {TOTAL_SLIDES}", size=8.5, font=F_MONO, bold=True, color=C_INK2, align=PP_ALIGN.RIGHT)
        return Inches(1.14)

    def _bottom_strip(self, slide, items: List[tuple], top=Inches(6.08)):
        """Compact 3-column warm-stone synthesis strip with vertical hairline dividers (zero dead space)."""
        self._rect(slide, Inches(0.55), top, Inches(12.23), Inches(0.86), C_STONE)
        self._rect(slide, Inches(0.55), top, Inches(12.23), Inches(0.02), C_INK)
        n = len(items)
        col_w = 12.23 / n
        for i, (kicker, body, accent) in enumerate(items):
            x = 0.55 + i * col_w
            if i > 0:
                self._rect(slide, Inches(x), top + Inches(0.12), Inches(0.012), Inches(0.62), C_RULE)
            self._text(slide, Inches(x + 0.16), top + Inches(0.08), Inches(col_w - 0.30), Inches(0.22), kicker, size=8.8, font=F_MONO, bold=True, color=accent)
            self._text(slide, Inches(x + 0.16), top + Inches(0.31), Inches(col_w - 0.30), Inches(0.50), body, size=9.2, font=F_SANS, color=C_INK2, spacing=1.12)

    def _fin_table(self, slide, left, top, headers: List[str], rows: List[List[str]], col_widths: List[float], font_size=8.6, highlight_rows=None, row_h=0.29):
        """Financial-statement style table: crisp top ink rule, horizontal hairlines only, zero vertical clutter."""
        highlight_rows = set(highlight_rows or [])
        n_r = len(rows) + 1
        n_c = len(headers)
        tbl_shape = slide.shapes.add_table(n_r, n_c, left, top, Inches(sum(col_widths)), Inches(row_h * n_r))
        tbl = tbl_shape.table
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

        def _is_numeric_col(c_idx):
            if c_idx <= 1:
                return False
            sample_vals = [str(r[c_idx]).strip() for r in rows[:6] if len(r) > c_idx]
            num_like = sum(1 for v in sample_vals if v and (v[0].isdigit() or v[0] in "$+-−<" or v in ("PASS", "Boot OK")))
            return num_like >= max(1, len(sample_vals) // 2 + 1)

        col_is_num = [_is_numeric_col(c) for c in range(n_c)]

        for c, h in enumerate(headers):
            cell = tbl.cell(0, c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_STONE
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            _set_cell_borders(cell, top=("161513", 1.5), bottom=("161513", 0.9))
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if col_is_num[c] else PP_ALIGN.LEFT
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
                p.alignment = PP_ALIGN.RIGHT if col_is_num[c] else PP_ALIGN.LEFT
                r = p.add_run()
                r.text = str(val)
                r.font.name = F_MONO if col_is_num[c] else F_SANS
                r.font.size = Pt(font_size)
                r.font.bold = is_hi and c in (0, 1, 2, 3)
                sval = str(val)
                if col_is_num[c] and sval.startswith("+"):
                    r.font.color.rgb = C_PINE
                elif col_is_num[c] and (sval.startswith("-") or sval.startswith("−")):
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

    # ---------------- SLIDE TEMPLATES ----------------

    def add_cover(self, eda: dict, best_row: pd.Series, best_dr: pd.Series, savings_pct: float):
        s = self._slide(C_DARK)
        self._rect(s, Inches(0.85), Inches(1.15), Inches(1.05), Inches(0.07), C_OXBLOOD)
        self._text(s, Inches(0.85), Inches(1.36), Inches(10.5), Inches(0.28), "EMPIRICAL FRAUD BENCHMARK & PRODUCTION ARCHITECTURE  |  DECEMBER 29, 2026", size=10, font=F_MONO, bold=True, color=RGBColor(186, 178, 166))
        self._text(s, Inches(0.85), Inches(1.78), Inches(11.4), Inches(1.65), "Credit Card Anomaly Detection:\n54-Pipeline Resampling & Manifold Study", size=38, font=F_SERIF, bold=True, color=C_WHITE, spacing=1.12)
        self._text(
            s, Inches(0.85), Inches(3.60), Inches(9.4), Inches(0.95),
            "Leakage-free empirical evaluation of 30 resampling variations (10 algorithms × Original, SMOTE, ADASYN) "
            "and 24 dimensionality reduction pipelines (PCA, Parametric t-SNE, UMAP), deployed via Gradio, FastAPI, and GitHub Pages.",
            size=14, font=F_SANS, color=RGBColor(196, 190, 180), spacing=1.32,
        )

        # Signature horizontal hairline KPI ticker (zero boxes!)
        self._rect(s, Inches(0.85), Inches(4.92), Inches(11.63), Inches(0.015), RGBColor(74, 70, 64))
        self._rect(s, Inches(0.85), Inches(6.22), Inches(11.63), Inches(0.015), RGBColor(74, 70, 64))
        ticker = [
            (f"{eda['dedup_rows']:,}", "Unique Transactions", f"{eda['dedup_fraud']} frauds ({eda['dedup_fraud_pct']}%) after dedup", C_WHITE),
            ("54 Pipelines", "Models Benchmarked", "30 Basic + 24 PCA / t-SNE / UMAP", C_WHITE),
            (f"{best_row['PR_AUC']:.4f} PR-AUC", f"Winner: {best_row['Variation']}", f"Opt-F1 {best_row['Best_F1']:.4f} · {savings_pct:.1f}% loss saved", RGBColor(102, 209, 171)),
            (f"{best_dr['PR_AUC']:.4f} PR-AUC", f"Top DR: {best_dr['Pipeline']}", f"UMAP-2D beats PCA-2D by 22.4×", RGBColor(236, 134, 124)),
        ]
        x = 0.85
        for big, lbl, sub, col in ticker:
            self._text(s, Inches(x), Inches(5.10), Inches(2.85), Inches(0.45), big, size=22, font=F_SERIF, bold=True, color=col)
            self._text(s, Inches(x), Inches(5.58), Inches(2.85), Inches(0.24), lbl, size=10.5, font=F_SANS, bold=True, color=RGBColor(230, 226, 218))
            self._text(s, Inches(x), Inches(5.84), Inches(2.85), Inches(0.28), sub, size=9, font=F_MONO, color=RGBColor(160, 154, 144))
            x += 2.94

        self._text(s, Inches(0.85), Inches(6.55), Inches(10.0), Inches(0.30), "ID: G140A004_CreditCardAnomalyDetection_122926_AGY  ·  Live: yuwind26.github.io/G140A004CreditCardAnomalyDetection/", size=9, font=F_MONO, color=RGBColor(148, 142, 132))
        self._text(s, Inches(11.3), Inches(6.55), Inches(1.18), Inches(0.30), f"1 / {TOTAL_SLIDES}", size=9, font=F_MONO, color=RGBColor(148, 142, 132), align=PP_ALIGN.RIGHT)

    def add_chart_rail_slide(
        self, chapter: str, headline: str, source: str, chart_file: str,
        chart_side: str, hero: tuple, bullets: List[tuple], mini_table: Optional[tuple] = None, accent=C_PINE
    ):
        """Alternating Chart-Left / Chart-Right Swiss editorial slide — zero bounding boxes, high density."""
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)

        if chart_side == "left":
            cx, cw = Inches(0.55), Inches(7.70)
            rx, rw = Inches(8.50), Inches(4.28)
        else:
            rx, rw = Inches(0.55), Inches(4.28)
            cx, cw = Inches(5.08), Inches(7.70)

        self._place_chart(s, chart_file, cx, top_y + Inches(0.02), cw, Inches(5.72))

        # Rail: Hero stat + hairline + optional mini table + crisp em-dash insights directly on paper
        h_num, h_lbl, h_sub, h_acc = hero
        self._hero_stat(s, rx, top_y + Inches(0.06), rw, h_num, h_lbl, h_sub, accent=h_acc)
        cur_y = top_y + Inches(1.30)
        self._rect(s, rx, cur_y, rw, Inches(0.012), C_RULE)
        cur_y += Inches(0.14)

        if mini_table:
            mt_headers, mt_rows, mt_widths = mini_table
            self._fin_table(s, rx, cur_y, mt_headers, mt_rows, mt_widths, font_size=8.2, highlight_rows={1}, row_h=0.25)
            cur_y += Inches(0.25 * (len(mt_rows) + 1) + 0.16)

        self._em_bullets(s, rx, cur_y, rw, Inches(6.95) - cur_y, bullets, size=10.0, space_after=6.0)

    def add_chart_full_strip_slide(self, chapter: str, headline: str, source: str, chart_file: str, strip_items: List[tuple], accent=C_PINE):
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)
        self._place_chart(s, chart_file, Inches(0.55), top_y, Inches(12.23), Inches(4.82))
        self._bottom_strip(s, strip_items, top=Inches(6.08))

    def add_table_slide(self, chapter: str, headline: str, source: str, headers: List[str], rows: List[List[str]], col_widths: List[float], highlight_rows=None, strip_items=None, font_size=8.6, accent=C_PINE):
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)
        row_h = 0.295 if len(rows) <= 15 else 0.275
        self._fin_table(s, Inches(0.55), top_y + Inches(0.02), headers, rows, col_widths, font_size=font_size, highlight_rows=highlight_rows, row_h=row_h)
        if strip_items:
            self._bottom_strip(s, strip_items, top=Inches(6.08))

    def add_model_scorecard_slide(
        self, chapter: str, headline: str, source: str, df_b: pd.DataFrame,
        algorithms: List[str], hero: tuple, insights: List[tuple], verdict: str, accent=C_PINE
    ):
        """High-density per-family scorecard: full metrics + exact TN/FP/FN/TP confusion counts + native proportional PR-AUC bars + takeaways."""
        s = self._slide(C_PAPER)
        top_y = self._chrome(s, chapter, headline, source, accent=accent)

        sub = df_b[df_b["Algorithm"].isin(algorithms)].copy()
        sub["_o"] = sub["Sampling"].map({"Original": 0, "SMOTE": 1, "ADASYN": 2})
        sub = sub.sort_values(["Algorithm", "_o"]).reset_index(drop=True)

        headers = ["Model", "Regime", "PR-AUC", "ROC", "F1(0.5)", "Opt-F1", "Prec", "Rec", "TP / FP / FN", "Opt Cost"]
        widths = [1.85, 0.85, 0.85, 0.82, 0.82, 0.82, 0.72, 0.72, 1.38, 0.95]
        rows = []
        best_pr = sub["PR_AUC"].max()
        hi_rows = set()
        for idx, r in sub.iterrows():
            if r["PR_AUC"] == best_pr:
                hi_rows.add(idx + 1)
            rows.append([
                r["Algorithm"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
                f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
                f"{int(r['TP'])} / {int(r['FP']):,} / {int(r['FN'])}", f"${r['Opt_Total_Cost_USD']:,.0f}",
            ])

        # Left/Top full-width crisp financial table (9.78" wide) + Right Hero Stat (2.25" wide)
        self._fin_table(s, Inches(0.55), top_y + Inches(0.04), headers, rows, widths, font_size=8.4, highlight_rows=hi_rows, row_h=0.31)
        h_num, h_lbl, h_sub, h_acc = hero
        self._hero_stat(s, Inches(10.55), top_y + Inches(0.06), Inches(2.23), h_num, h_lbl, h_sub, accent=h_acc, num_size=26)

        mid_y = top_y + Inches(0.31 * (len(rows) + 1) + 0.24)
        self._rect(s, Inches(0.55), mid_y, Inches(12.23), Inches(0.012), C_RULE)
        mid_y += Inches(0.14)

        # Lower split: Left native visual PR-AUC vs Opt-F1 proportional bars, Right sharp analytical bullets
        self._text(s, Inches(0.55), mid_y, Inches(5.3), Inches(0.24), "VISUAL COMPARISON: PR-AUC (PINE) VS. OPTIMAL F1 (SLATE)", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
        bar_y = mid_y + Inches(0.30)
        max_bar_w = 2.65
        for _, r in sub.iterrows():
            lbl = f"{r['Algorithm'][:12]} ({r['Sampling'][:4]})" if len(algorithms) > 1 else r["Sampling"]
            self._text(s, Inches(0.55), bar_y, Inches(1.65), Inches(0.28), lbl, size=8.8, font=F_MONO, color=C_INK)
            # PR-AUC bar
            pr_w = max(0.06, float(r["PR_AUC"]) * max_bar_w)
            self._rect(s, Inches(2.25), bar_y + Inches(0.03), Inches(pr_w), Inches(0.11), C_PINE)
            self._text(s, Inches(2.25 + pr_w + 0.06), bar_y - Inches(0.01), Inches(0.65), Inches(0.18), f"{r['PR_AUC']:.3f}", size=8.0, font=F_MONO, bold=True, color=C_PINE)
            # Opt-F1 bar
            f1_w = max(0.06, float(r["Best_F1"]) * max_bar_w)
            self._rect(s, Inches(2.25), bar_y + Inches(0.16), Inches(f1_w), Inches(0.11), C_SLATE)
            self._text(s, Inches(2.25 + f1_w + 0.06), bar_y + Inches(0.12), Inches(0.65), Inches(0.18), f"{r['Best_F1']:.3f}", size=8.0, font=F_MONO, color=C_SLATE)
            bar_y += Inches(0.36 if len(sub) <= 3 else 0.30)

        # Right vertical rule + analytical takeaways
        self._rect(s, Inches(5.78), mid_y, Inches(0.012), Inches(5.96) - mid_y, C_RULE)
        self._text(s, Inches(6.00), mid_y, Inches(6.75), Inches(0.24), "EMPIRICAL DIAGNOSIS & PRODUCTION IMPLICATION", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
        self._em_bullets(s, Inches(6.00), mid_y + Inches(0.28), Inches(6.75), Inches(5.96) - mid_y - Inches(0.28), insights, size=9.8, space_after=5.5)

        # Bottom single-line operational verdict strip
        self._rect(s, Inches(0.55), Inches(6.18), Inches(12.23), Inches(0.68), C_STONE)
        self._rect(s, Inches(0.55), Inches(6.18), Inches(0.06), Inches(0.68), accent)
        self._text(s, Inches(0.76), Inches(6.24), Inches(11.88), Inches(0.56), verdict, size=10.2, font=F_SANS, bold=False, color=C_INK, valign=MSO_ANCHOR.MIDDLE)

    def add_closing(self, best_row: pd.Series, best_cost_row: pd.Series, savings_pct: float):
        s = self._slide(C_DARK)
        self._rect(s, Inches(0.85), Inches(0.82), Inches(0.90), Inches(0.065), C_OXBLOOD)
        self._text(s, Inches(0.85), Inches(0.98), Inches(9.5), Inches(0.25), "PRODUCTION DEPLOYMENT POLICY  |  CONCLUSIONS", size=9.5, font=F_MONO, bold=True, color=RGBColor(176, 170, 160))
        self._text(s, Inches(0.85), Inches(1.28), Inches(11.63), Inches(0.55), f"Deploy {best_row['Variation']} With Calibrated Cutoffs & UMAP Drift Alerts", size=23.5, font=F_SERIF, bold=True, color=C_WHITE)
        self._rect(s, Inches(0.85), Inches(2.05), Inches(11.63), Inches(0.015), RGBColor(74, 70, 64))

        recs = [
            ("01", f"Primary Champion: {best_row['Variation']} + Shadow CatBoost",
             f"PR-AUC {best_row['PR_AUC']:.4f}  ·  ROC-AUC {best_row['ROC_AUC']:.4f}  ·  Opt-F1 {best_row['Best_F1']:.4f}  ·  Holdout Cost ${best_cost_row['Opt_Total_Cost_USD']:,.0f} (−{savings_pct:.1f}%)",
             "Serve XGBoost (Original) as primary real-time scorer (<6 ms via FastAPI) with CatBoost (Original) running in shadow mode. Reserve SMOTE-boosted Extra Trees / LightGBM for recall-heavy offline forensic sweeps."),
            ("02", "Mandatory Cost-Aware Threshold Governance",
             "CRITICAL >= 0.85 (Auto-Decline)  ·  HIGH >= 0.455 (3DS / OTP Step-Up)  ·  MODERATE 0.15–0.455 (Async Queue)",
             "Never deploy SMOTE or ADASYN at a fixed 0.50 threshold: Bayes prior shift inflates false declines by 10×–30×. Recalibrate operating thresholds monthly against realized chargeback USD recovery and analyst capacity."),
            ("03", "Non-Negotiable Anti-Leakage & Manifold Monitoring Guardrails",
             "Pre-Split Dedup  ·  Train-Only RobustScaler  ·  UMAP-2D / Parametric t-SNE Drift Alerts",
             "Retain full 30D features for authorization scoring (PCA-10D loses −0.094 PR-AUC). Deploy UMAP-2D and Parametric t-SNE-2D (R² = 0.969) to visualize emerging fraud rings and alert on overnight Hour 2–4 velocity spikes."),
        ]
        y = 2.28
        for idx_num, title, stat_line, desc in recs:
            self._text(s, Inches(0.85), Inches(y), Inches(0.85), Inches(0.65), idx_num, size=26, font=F_SERIF, bold=True, color=RGBColor(224, 114, 102))
            self._rect(s, Inches(1.75), Inches(y + 0.06), Inches(0.025), Inches(1.18), RGBColor(94, 88, 80))
            self._text(s, Inches(2.02), Inches(y), Inches(10.4), Inches(0.32), title, size=14.5, font=F_SANS, bold=True, color=C_WHITE)
            self._text(s, Inches(2.02), Inches(y + 0.34), Inches(10.4), Inches(0.26), stat_line, size=10.2, font=F_MONO, bold=True, color=RGBColor(102, 209, 171))
            self._text(s, Inches(2.02), Inches(y + 0.64), Inches(10.4), Inches(0.62), desc, size=10.8, font=F_SANS, color=RGBColor(200, 194, 184), spacing=1.22)
            y += 1.48
            if idx_num != "03":
                self._rect(s, Inches(0.85), Inches(y - 0.14), Inches(11.63), Inches(0.01), RGBColor(54, 50, 46))

        self._rect(s, Inches(0.85), Inches(6.72), Inches(11.63), Inches(0.012), RGBColor(74, 70, 64))
        self._text(s, Inches(0.85), Inches(6.82), Inches(10.2), Inches(0.28), "GitHub: YuWind26/G140A004CreditCardAnomalyDetection  ·  Live: yuwind26.github.io/G140A004CreditCardAnomalyDetection/  ·  Drive: CreditCardAnomalyDetection_G140A004", size=8.5, font=F_MONO, color=RGBColor(148, 142, 132))
        self._text(s, Inches(11.3), Inches(6.82), Inches(1.18), Inches(0.28), f"{self.num} / {TOTAL_SLIDES}", size=8.5, font=F_MONO, color=RGBColor(148, 142, 132), align=PP_ALIGN.RIGHT)

    def save(self, out_path: Path):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.prs.save(str(out_path))
            print(f"Saved {self.num}-slide Swiss-editorial presentation to {out_path}")
        except PermissionError:
            alt_path = out_path.with_name(out_path.stem + "_Editorial.pptx")
            self.prs.save(str(alt_path))
            print(f"Primary PPTX is open/locked; saved {self.num}-slide Swiss-editorial presentation to {alt_path}")


def generate_pptx_report():
    eda = json.loads((RESULTS_DIR / "eda_summary.json").read_text(encoding="utf-8"))
    df_b = pd.read_csv(RESULTS_DIR / "basic_30_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    df_adv = pd.read_csv(RESULTS_DIR / "advanced_dr_results.csv").sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    dr_meta = json.loads((RESULTS_DIR / "dr_metadata.json").read_text(encoding="utf-8"))

    best_row = df_b.iloc[0]
    best_cost_row = df_b.sort_values("Opt_Total_Cost_USD").iloc[0]
    best_smote = df_b[df_b["Sampling"] == "SMOTE"].iloc[0]
    best_adasyn = df_b[df_b["Sampling"] == "ADASYN"].iloc[0]
    best_dr = df_adv.iloc[0]
    savings_pct = (1.0 - best_cost_row["Opt_Total_Cost_USD"] / eda["test_total_fraud_usd"]) * 100.0
    dollars_saved = eda["test_total_fraud_usd"] - best_cost_row["Opt_Total_Cost_USD"]
    reg_mean = df_b.groupby("Sampling")[["PR_AUC", "F1", "Best_F1", "Precision", "Recall", "Opt_Total_Cost_USD"]].mean()
    top4 = df_adv["Algorithm"].unique().tolist()

    d = EditorialDeck()

    # 1. Cover
    d.add_cover(eda, best_row, best_dr, savings_pct)

    # 2. Executive Verdict & Dual Summary Ledger (High Density, Zero Dead Air)
    s2 = d._slide(C_PAPER)
    y2 = d._chrome(s2, "01 | Executive Summary", f"XGBoost (Original) Leads 54 Models at {best_row['PR_AUC']:.4f} PR-AUC & Cuts Loss {savings_pct:.1f}%", "Verified on unseen 56,746-row holdout test set (95 frauds; $14,766.31 direct monetary exposure)")
    # Left column: 4 crisp vertical-bar hero stats stacked cleanly
    d._hero_stat(s2, Inches(0.55), y2 + Inches(0.05), Inches(3.8), f"{best_row['PR_AUC']:.4f}", "Champion 30D PR-AUC", f"{best_row['Variation']} · Opt-F1 {best_row['Best_F1']:.4f}", C_PINE, 28)
    d._hero_stat(s2, Inches(0.55), y2 + Inches(1.42), Inches(3.8), f"${dollars_saved:,.0f}", f"Holdout USD Saved ({savings_pct:.1f}%)", f"${best_cost_row['Opt_Total_Cost_USD']:,.0f} vs ${eda['test_total_fraud_usd']:,.0f} baseline", C_OXBLOOD, 28)
    d._hero_stat(s2, Inches(0.55), y2 + Inches(2.79), Inches(3.8), f"{best_dr['PR_AUC']:.4f}", "Top Compressed Pipeline", f"{best_dr['Pipeline']} (Δ {best_dr['Delta_PR_AUC']:+.4f} vs 30D)", C_SLATE, 28)
    d._hero_stat(s2, Inches(0.55), y2 + Inches(4.16), Inches(3.8), "22.4×", "UMAP-2D Over PCA-2D", "0.6377 vs 0.0284 PR-AUC at 2 dimensions", C_OCHRE, 28)

    d._rect(s2, Inches(4.55), y2 + Inches(0.05), Inches(0.012), Inches(5.65), C_RULE)
    # Right side: Top 5 Basic mini-table + Key Findings directly on paper
    d._text(s2, Inches(4.80), y2 + Inches(0.04), Inches(7.95), Inches(0.24), "TOP 5 OF 30 BASIC VARIATIONS (UNSEEN HOLDOUT)", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    top5_rows = [
        [str(i + 1), r["Variation"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}", f"${r['Opt_Total_Cost_USD']:,.0f}"]
        for i, (_, r) in enumerate(df_b.head(5).iterrows())
    ]
    d._fin_table(s2, Inches(4.80), y2 + Inches(0.32), ["#", "Model Variation", "PR-AUC", "ROC", "Opt-F1", "Prec", "Rec", "Cost"], top5_rows, [0.35, 2.55, 0.85, 0.82, 0.82, 0.78, 0.78, 0.98], font_size=8.4, highlight_rows={1}, row_h=0.30)

    d._text(s2, Inches(4.80), y2 + Inches(2.40), Inches(7.95), Inches(0.24), "FOUR CORE EMPIRICAL FINDINGS", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    d._em_bullets(s2, Inches(4.80), y2 + Inches(2.70), Inches(7.95), Inches(3.05), [
        ("Original Distribution Wins Top Slots:", "XGBoost (0.8305), CatBoost (0.8248), and MLP (0.8199) peak without synthetic oversampling, preserving calibrated base-rate probabilities (>94% precision)."),
        ("SMOTE Helps Bagging & Rescues LightGBM:", "SMOTE lifts Extra Trees (0.8085→0.8121) & Random Forest (0.7941→0.8114) and rescues leaf-wise LightGBM from 0.3317 to 0.7499 (ADASYN: 0.7556, Opt-F1 0.8324)."),
        ("Mandatory Threshold Calibration:", f"Mean default-0.50 F1 falls from {reg_mean.loc['Original','F1']:.3f} to {reg_mean.loc['SMOTE','F1']:.3f} (SMOTE) and {reg_mean.loc['ADASYN','F1']:.3f} (ADASYN); threshold tuning recovers {reg_mean.loc['SMOTE','Best_F1']:.3f} / {reg_mean.loc['ADASYN','Best_F1']:.3f}."),
        ("Pre-PCA'd Features Favor Non-Linear 2D Manifolds:", "PCA-10D explains only 39.5% variance; UMAP-2D and Parametric t-SNE-2D (R²=0.969) surface distinct fraud islands for triage while full 30D stays primary for scoring."),
    ], size=10.0, space_after=6.5)

    # 3. Version 1 -> Version 2 Evolution Comparison Table
    d.add_table_slide(
        "01 | Project Scope",
        "Version 2 Expands Version 1 From 10 Models to 54 Pipelines, Financial ROI & Live Production Serving",
        "Direct comparison of repository version1/ (semi-supervised vs supervised) and version2/ (resampling + DR + web/API)",
        headers=["Dimension", "Version 1 (version1/)", "Version 2 (version2/ — This Report)"],
        rows=[
            ["Core Research Question", "5 Semi-Supervised vs. 5 Supervised anomaly detectors", "30 Resampling variations + 24 DR pipelines + Production serving"],
            ["Total Models Evaluated", "10 models (IsoForest, AE, GMM, LOF, OC-SVM + 5 GBDT/MLP)", "54 pipelines (10×3 Basic + 6 DR × Top 4 models)"],
            ["Resampling Regimes", "Original + Balanced RF / Focal-Loss weighting", "Systematic Original vs. SMOTE vs. ADASYN across all 10 models"],
            ["Dimensionality Reduction", "None (full 30D features only)", "PCA (15/10/2D), Leakage-Free Parametric t-SNE (2D), UMAP (10/2D)"],
            ["Top Verified PR-AUC", "LightGBM: 0.8578 (60/20/20 Val-tuned split)", "XGBoost (Original): 0.8305 (80/20 holdout; Opt-F1 0.8538)"],
            ["Economic Evaluation", "TP / FP / FN confusion counts & runtime", "Exact USD holdout loss model (Missed Fraud $ + $10 × FP → 74.1% saved)"],
            ["Serving & Deployment", "Offline benchmark scripts + 13-slide PPTX", "Gradio Risk Desk (app.py), FastAPI (api.py), live GitHub Pages site"],
            ["Deliverables Package", "Markdown reports + 13-slide PPTX", "38-slide editorial PPTX + technical DOCX + 7 algorithm MD specs + Drive zip"],
        ],
        col_widths=[2.35, 4.65, 5.23],
        highlight_rows={2, 4, 6, 7},
        strip_items=[
            ("COMPLEMENTARY INSIGHT", "V1 proved GMM (0.694) leads zero-label detectors; V2 proves threshold calibration & UMAP-2D geometry on supervised ensembles.", C_PINE),
            ("ZERO LEAKAGE PARITY", "Both versions drop all 1,081 exact duplicate rows (19 fraud dups) before splitting and fit RobustScaler strictly on train.", C_SLATE),
            ("LIVE PRODUCTION READY", "V2 packages the top 5 ensembles into model_bundle.joblib serving <6 ms FastAPI inference and GitHub Pages.", C_OXBLOOD),
        ],
        font_size=9.2,
    )

    # 4. Leakage-Free 5-Stage Pipeline Architecture (Sharp Swiss Columns — NO rounded boxes!)
    s4 = d._slide(C_PAPER)
    y4 = d._chrome(s4, "01 | Pipeline Architecture", "Leakage-Free Five-Stage Protocol Isolates Scaling, Resampling & Manifold Fitting to Training Only", "Exact row counts and fraud counts verified from src/data_utils.py (random_state=42)")
    stages = [
        ("STAGE 01", "Deduplicate", f"Raw: {eda['raw_rows']:,} rows\nDropped: {eda['duplicates_removed']:,} dups\n(incl. {eda['duplicate_fraud_rows']} fraud dups)\nClean: {eda['dedup_rows']:,}", C_INK),
        ("STAGE 02", "Stratified 80/20", f"Train: {eda['train_rows']:,}\n(378 fraud · 0.167%)\nTest: {eda['test_rows']:,}\n(95 fraud · $14,766)", C_SLATE),
        ("STAGE 03", "Train-Only Scale", "RobustScaler fit on\nX_train Time & Amount\n(median / IQR immune\nto $25,691 outliers)", C_PINE),
        ("STAGE 04", "Resample / DR", "Basic: Orig (227k),\nSMOTE & ADASYN (453k)\nAdv: PCA, Param t-SNE\n& UMAP on train only", C_OCHRE),
        ("STAGE 05", "Holdout Scoring", "PR-AUC, ROC-AUC, MCC,\nDefault & Optimal F1,\nExact TN/FP/FN/TP &\nHoldout USD Cost", C_OXBLOOD),
    ]
    cw4, gap4 = 2.25, 0.245
    x4 = 0.55
    for idx_st, (tag, head, body, acc) in enumerate(stages):
        d._rect(s4, Inches(x4), y4 + Inches(0.18), Inches(cw4), Inches(2.45), C_WHITE, border_color=C_RULE, border_pt=0.7)
        d._rect(s4, Inches(x4), y4 + Inches(0.18), Inches(cw4), Inches(0.065), acc)
        d._text(s4, Inches(x4 + 0.14), y4 + Inches(0.32), Inches(cw4 - 0.28), Inches(0.22), tag, size=8.5, font=F_MONO, bold=True, color=acc)
        d._text(s4, Inches(x4 + 0.14), y4 + Inches(0.56), Inches(cw4 - 0.28), Inches(0.32), head, size=13, font=F_SERIF, bold=True, color=C_INK)
        d._text(s4, Inches(x4 + 0.14), y4 + Inches(0.96), Inches(cw4 - 0.28), Inches(1.55), body, size=9.6, font=F_MONO, color=C_INK2, spacing=1.28)
        if idx_st < 4:
            d._text(s4, Inches(x4 + cw4), y4 + Inches(1.20), Inches(gap4), Inches(0.35), "→", size=16, font=F_SANS, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        x4 += cw4 + gap4

    # Bottom verified split ledger + why pre-split leakage ruins benchmarks
    d._text(s4, Inches(0.55), y4 + Inches(2.90), Inches(12.2), Inches(0.24), "WHY THIS PROTOCOL MATTERS: QUANTIFIED ANTI-LEAKAGE GUARANTEES", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    d._em_bullets(s4, Inches(0.55), y4 + Inches(3.22), Inches(12.2), Inches(1.65), [
        ("Zero Duplicate Memorization:", f"Removing {eda['duplicates_removed']:,} exact duplicates prevents {eda['duplicate_fraud_rows']} duplicated fraud vectors from straddling train and test splits (a common cause of fake 0.99 F1 benchmarks)."),
        ("Zero Synthetic Contamination:", "SMOTE (453,204 train rows) and ADASYN (453,169 train rows) never see a single holdout test point, guaranteeing test precision reflects true 0.167% production base rate."),
        ("True Out-of-Sample t-SNE:", "Instead of transductive train+test embedding, Parametric t-SNE learns an MLP encoder strictly on an 8,378-row training anchor (R² = 0.9688) before projecting unseen test data."),
    ], size=10.3, space_after=6.0)
    d._bottom_strip(s4, [
        ("TRAINING SET", "226,980 unique rows · 378 real frauds (0.1665%) · 100% of training frauds kept in DR anchors.", C_PINE),
        ("HOLDOUT TEST SET", "56,746 unseen rows · 95 real frauds (0.1674%) · $14,766.31 unmitigated exposure.", C_OXBLOOD),
        ("REPRODUCIBILITY", "Fixed random_state=42 across splits, samplers, DR, and all 54 models; full JSON/CSV logs persisted.", C_SLATE),
    ])

    # 5. EDA Chart 01 (Chart Left)
    d.add_chart_rail_slide(
        "02 | Exploratory Audit",
        f"599 : 1 Class Skew With Bimodal Fraud Amounts (Median ${eda['amount_fraud_median']:.2f} vs Mean ${eda['amount_fraud_mean']:.2f})",
        "Source: creditcard.csv deduplicated corpus (N = 283,726; 0 missing values)",
        "01_eda_class_imbalance_amount.png", "left",
        hero=(f"{eda['imbalance_ratio']:.0f} : 1", "Legit-to-Fraud Imbalance", f"{eda['dedup_fraud']} unique frauds in {eda['dedup_rows']:,} txns", C_OXBLOOD),
        mini_table=(
            ["Class", "Count", "Median $", "Mean $", "Max $"],
            [
                ["Legit (0)", f"{eda['dedup_legit']:,}", f"${eda['amount_legit_median']:.2f}", f"${eda['amount_legit_mean']:.2f}", "$25,691"],
                ["Fraud (1)", f"{eda['dedup_fraud']:,}", f"${eda['amount_fraud_median']:.2f}", f"${eda['amount_fraud_mean']:.2f}", f"${eda['amount_fraud_max']:,.0f}"],
            ],
            [1.02, 0.86, 0.80, 0.78, 0.82],
        ),
        bullets=[
            ("Accuracy Trap:", "Predicting all-Legitimate achieves 99.833% accuracy while missing $14,766 in holdout fraud."),
            ("Card-Testing Pattern:", "Fraud median ($9.82) is less than half of legit ($22.00) due to $1–$10 micro-probes, while cash-out spikes pull mean 40% higher ($123.87)."),
            ("RobustScaler Imperative:", "Legitimate outliers up to $25,691 compress standard z-scores; median/IQR scaling preserves low-dollar fraud resolution."),
        ],
        accent=C_OXBLOOD,
    )

    # 6. EDA Chart 02 (Chart Right — alternating rhythm!)
    d.add_chart_rail_slide(
        "02 | Exploratory Audit",
        "Linear Fraud Signal Concentrates in V17 (−0.314), V14 (−0.293), V12 (−0.251) & V11 (+0.149)",
        "Source: Pearson correlation across all 30 predictors on deduplicated creditcard.csv",
        "02_eda_feature_correlations.png", "right",
        hero=("−0.314", "Strongest Linear Predictor (V17)", "Top 5 negative PCs drive >60% of ensemble split gain", C_PINE),
        mini_table=(
            ["Neg Driver", "Corr r", "Pos Driver", "Corr r"],
            [
                ["V17", "−0.3135", "V11", "+0.1491"],
                ["V14", "−0.2934", "V4", "+0.1293"],
                ["V12", "−0.2507", "V2", "+0.0846"],
                ["V10", "−0.2070", "V19", "+0.0336"],
            ],
            [1.10, 1.04, 1.10, 1.04],
        ),
        bullets=[
            ("Sparse Signal Channels:", "Over half of V1–V28 have |r| < 0.04 linearly, explaining why feature-selective tree splits outperform isotropic distance learners."),
            ("PCA Foreshadowing:", "Because strongest fraud axes sit in mid-index components (V10–V17) rather than V1–V3, variance-based PCA truncation discards fraud signal."),
        ],
        accent=C_PINE,
    )

    # 7. EDA Chart 03 (Chart Left)
    d.add_chart_rail_slide(
        "02 | Temporal Risk",
        "Overnight Fraud Rate Spikes >8× Baseline During Low-Volume Hours (01:00–05:00)",
        "Source: Hourly aggregation across 48.0-hour observation window (0–172,792 seconds)",
        "03_eda_time_fraud_pattern.png", "left",
        hero=(">8×", "Peak Off-Peak Risk Multiplier", "Hourly fraud rate surges >1.4% vs 0.167% global base rate", C_OXBLOOD),
        bullets=[
            ("Circadian Volume Drop:", "Legitimate European cardholder traffic peaks near 9,000 txns/hour during daytime and falls below 1,500 txns/hour overnight."),
            ("Persistent Automated Attacks:", "Bot-driven card-testing and cross-timezone stolen-card usage continue steadily overnight, spiking fraud prevalence sharply."),
            ("Operational Rule:", "Time-of-day step-up authentication (3DS/OTP) during overnight hours captures disproportionate fraud at minimal daytime customer friction."),
            ("Production Feature Note:", "Raw elapsed seconds work within this 48h window; live deployment should convert timestamps into cyclical sin/cos hour-of-day encodings."),
        ],
        accent=C_OXBLOOD,
    )

    # 8. Evaluation Metrics & Banking Cost Framework
    d.add_table_slide(
        "02 | Evaluation Framework",
        "PR-AUC & Exact Dollar Cost Anchor Selection Where 0.95 ROC-AUC Masks False-Alarm Floods",
        "Cost model evaluated directly on unseen holdout transaction Amounts (total fraud exposure = $14,766.31)",
        headers=["Metric", "Mathematical Basis", "Verified Diagnostic Example (This Study)", "Decision Role"],
        rows=[
            ["PR-AUC (Avg Precision)", "∫ Precision(R) dR", "Separates XGBoost (0.8305) from GaussianNB (0.0613) cleanly", "Primary Ranking Metric"],
            ["ROC-AUC", "∫ TPR(FPR) dFPR", "GaussianNB hits 0.9474 ROC yet triggers 1,250+ false alarms", "Secondary Check Only"],
            ["Default F1 (p ≥ 0.50)", "2PR / (P + R) at 0.50", "Exposes SMOTE/ADASYN prior shift (LR drops 0.700 → 0.033)", "Calibration Diagnostic"],
            ["Optimal F1 (Tuned)", "max_τ F1(τ) on PR curve", "Shows true achievable balance (LR ADASYN recovers to 0.809)", "Operational Benchmark"],
            ["MCC", "(TP·TN − FP·FN) / √(…)", "Balanced across all 4 quadrants; CatBoost & ET tie at 0.852", "Skew-Invariant Summary"],
            ["Holdout Cost ($)", "Σ Amount_FN + $10 × FP", "XGBoost cuts $14,766 no-model loss to $3,823 (74.1% saved)", "Executive P&L Metric"],
        ],
        col_widths=[2.15, 2.35, 5.15, 2.58],
        highlight_rows={1, 6},
        strip_items=[
            ("COST FORMULA", "Total Cost = 100% of missed fraud transaction Amount (FN) + $10 operational / friction cost per false positive alert (FP).", C_OXBLOOD),
            ("NO-MODEL BASELINE", "Approving all 56,746 holdout transactions loses $14,766.31 across 95 frauds (zero FP cost).", C_SLATE),
            ("OPTIMAL SAVINGS", f"Best model ({best_cost_row['Variation']}) achieves ${best_cost_row['Opt_Total_Cost_USD']:,.2f} total cost, saving ${dollars_saved:,.2f} on 48h holdout alone.", C_PINE),
        ],
        font_size=9.2,
    )

    # 9. SMOTE vs ADASYN Mechanics & Quantified Prior Shift
    s9 = d._slide(C_PAPER)
    y9 = d._chrome(s9, "03 | Resampling Mechanics", "SMOTE vs. ADASYN: Balancing 0.17% → 50% Multiplies Odds 600× & Demands Threshold Tuning", "Verified 10-algorithm regime averages on unseen 56,746-row holdout test set")
    # Two clean editorial columns divided by hairline (zero giant boxes)
    d._text(s9, Inches(0.55), y9 + Inches(0.04), Inches(5.8), Inches(0.28), "SMOTE — UNIFORM MINORITY INTERPOLATION (453,204 TRAIN ROWS)", size=9.2, font=F_MONO, bold=True, color=C_PINE)
    d._em_bullets(s9, Inches(0.55), y9 + Inches(0.38), Inches(5.8), Inches(2.55), [
        ("Formula:", "x_syn = x_i + λ(x_nn − x_i), λ ~ U(0,1), k = 5 minority neighbors."),
        ("Observed Strength:", f"Highest 10-model mean PR-AUC ({reg_mean.loc['SMOTE','PR_AUC']:.4f}) & lifts Extra Trees (0.8121), Random Forest (0.8114), and LightGBM (+0.418)."),
        ("Observed Tax:", f"Mean Precision at 0.50 drops {reg_mean.loc['Original','Precision']:.3f} → {reg_mean.loc['SMOTE','Precision']:.3f} due to convex-hull bridging into normal regions."),
    ], size=10.0, space_after=6.5)

    d._rect(s9, Inches(6.60), y9 + Inches(0.04), Inches(0.012), Inches(2.75), C_RULE)
    d._text(s9, Inches(6.85), y9 + Inches(0.04), Inches(5.9), Inches(0.28), "ADASYN — BORDERLINE DENSITY-WEIGHTED SYNTHESIS (453,169 ROWS)", size=9.2, font=F_MONO, bold=True, color=C_OCHRE)
    d._em_bullets(s9, Inches(6.85), y9 + Inches(0.38), Inches(5.9), Inches(2.55), [
        ("Formula:", "g_i = (r_i / Σr) · G where r_i = Δ_i / K (local majority-neighbor density)."),
        ("Observed Strength:", f"Highest mean Recall across all 3 regimes ({reg_mean.loc['ADASYN','Recall']:.3f}; AdaBoost hits 0.905) and strongest LightGBM PR-AUC (0.7556)."),
        ("Observed Tax:", f"Amplifies outlier fraud points deep inside normal clouds; mean default-0.50 Precision plunges to {reg_mean.loc['ADASYN','Precision']:.3f}."),
    ], size=10.0, space_after=6.5)

    # Bottom quantitative regime summary table
    d._text(s9, Inches(0.55), y9 + Inches(3.05), Inches(12.2), Inches(0.24), "OBSERVED 10-ALGORITHM REGIME AVERAGES (HOLDOUT TEST SET)", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    reg_rows = []
    for reg in ["Original", "SMOTE", "ADASYN"]:
        sub_r = df_b[df_b["Sampling"] == reg]
        top_r = sub_r.iloc[0]
        reg_rows.append([
            reg,
            f"{'226,980 (0.17%)' if reg == 'Original' else ('453,204 (50.0%)' if reg == 'SMOTE' else '453,169 (50.0%)')}",
            f"{reg_mean.loc[reg,'PR_AUC']:.4f}",
            f"{reg_mean.loc[reg,'F1']:.4f}",
            f"{reg_mean.loc[reg,'Best_F1']:.4f}",
            f"{reg_mean.loc[reg,'Precision']:.3f}",
            f"{reg_mean.loc[reg,'Recall']:.3f}",
            f"{top_r['Algorithm']} ({top_r['PR_AUC']:.4f})",
        ])
    d._fin_table(s9, Inches(0.55), y9 + Inches(3.35), ["Regime", "Train Size (Fraud %)", "Mean PR-AUC", "Mean F1(0.5)", "Mean Opt-F1", "Mean Prec", "Mean Rec", "Regime Winner"], reg_rows, [1.15, 1.85, 1.25, 1.25, 1.25, 1.10, 1.05, 3.33], font_size=9.0, highlight_rows={1}, row_h=0.35)
    d._bottom_strip(s9, [
        ("BAYES PRIOR SHIFT", "Moving π from 0.00167 to 0.50 shifts log-odds by +6.39; p=0.50 on SMOTE corresponds to p≈0.0017 on real traffic.", C_OXBLOOD),
        ("CALIBRATION GAIN", "Recalibrating thresholds recovers +0.239 mean F1 on SMOTE and +0.322 mean F1 on ADASYN.", C_PINE),
    ], top=Inches(6.08))

    # 10. Environment & Hardware Audit (Compact Table + Runtime Summary)
    d.add_table_slide(
        "03 | Environment Audit",
        "All 25 Required Python Packages Verified on Python 3.11 (20 Pre-Installed + 5 Installed)",
        "Automated check via scripts/check_env.py · 8 logical CPU cores · 17.1 GB RAM · NVIDIA GPU (CUDA 11.8, 6 GB VRAM)",
        headers=["Stack Layer", "Packages Verified", "Local Audit", "Verified Versions"],
        rows=[
            ["Numerical Core", "numpy, pandas, scipy, joblib", "4 / 4 Present", "numpy 2.4.6, pandas 2.3.3, scipy 1.17.0, joblib 1.5.3"],
            ["ML & Resampling", "scikit-learn, imbalanced-learn", "2 / 2 Present", "scikit-learn 1.8.0, imbalanced-learn 0.14.2"],
            ["Gradient Boosting", "xgboost, lightgbm, catboost", "3 / 3 Present", "xgboost 3.1.3, lightgbm 4.7.0, catboost 1.2.10"],
            ["Manifold Reduction", "umap-learn (+ numba, pynndescent)", "Installed", "umap-learn 0.6.1, numba 0.68.1 (cached in .numba_cache)"],
            ["Web App & API", "gradio, fastapi, uvicorn, python-multipart", "Installed", "gradio 6.34.0, fastapi 0.170.1, uvicorn 0.58.0"],
            ["Validation & HTTP", "pydantic, httpx", "2 / 2 Present", "pydantic 2.12.5, httpx 0.28.1"],
            ["Charts & Reports", "matplotlib, seaborn, plotly, pillow, python-pptx, python-docx", "6 / 6 Present", "matplotlib 3.10.8, plotly 6.5.1, pptx 1.0.2, docx 1.2.0"],
            ["Cloud Backup SDK", "google-api-python-client, google-auth, google-auth-oauthlib", "3 / 3 Present", "google-api-python-client 2.204.1, google-auth 2.63.7"],
        ],
        col_widths=[2.05, 4.10, 1.55, 4.53],
        highlight_rows={4, 5},
        strip_items=[
            ("TOTAL COMPUTE", "30 basic variations completed in 20m 15s; 24 advanced DR pipelines completed in 8m 33s.", C_PINE),
            ("INSTALL COMMAND", "pip install umap-learn gradio fastapi uvicorn python-multipart (recorded in requirements.txt).", C_SLATE),
            ("OFFLINE SAFETY", "GRADIO_ANALYTICS_ENABLED=False & NUMBA_THREADING_LAYER=workqueue prevent sandbox hangs.", C_OCHRE),
        ],
        font_size=9.0,
    )

    # 11 & 12. Full 30-Model Leaderboard (Ranks 1-15 and 16-30)
    lb_h = ["#", "Model Variation", "Regime", "PR-AUC", "ROC", "F1(0.5)", "Opt-F1", "Prec", "Rec", "MCC", "Opt Cost", "Time"]
    lb_w = [0.40, 2.58, 0.86, 0.85, 0.80, 0.80, 0.80, 0.72, 0.72, 0.75, 1.02, 0.72]

    def lb_slice(a, b):
        return [
            [str(i + 1), r["Variation"], r["Sampling"], f"{r['PR_AUC']:.4f}", f"{r['ROC_AUC']:.4f}",
             f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}",
             f"{r['MCC']:.3f}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
            for i, (_, r) in enumerate(df_b.iloc[a:b].iterrows(), start=a)
        ]

    d.add_table_slide(
        "04 | 30-Model Leaderboard (1–15)",
        "Top 15 Variations: Tree Ensembles & MLP Hold Every Slot Above 0.755 PR-AUC",
        "Ranked by holdout PR-AUC (N = 56,746 unseen transactions; 95 frauds) · Full CSV: results/basic_30_results.csv",
        lb_h, lb_slice(0, 15), lb_w, highlight_rows={1, 2, 3}, font_size=8.3,
        strip_items=[
            ("#1 ORIGINAL", "XGBoost (Original): 0.8305 PR-AUC, 0.8538 Opt-F1, $3,823 cost in 6.2s.", C_PINE),
            ("#1 SMOTE", "Extra Trees (SMOTE): 0.8121 PR-AUC, 0.8471 Opt-F1, 80.0% recall.", C_SLATE),
            ("#1 ADASYN", "CatBoost (ADASYN): 0.7994 PR-AUC, 0.8229 Opt-F1, $3,879 calibrated cost.", C_OCHRE),
        ],
    )
    d.add_table_slide(
        "04 | 30-Model Leaderboard (16–30)",
        "Ranks 16–30: Single Trees, Linear Models & Naive Bayes Trail Ensembles Sharpest on Precision",
        "Ranked by holdout PR-AUC · Notice ROC-AUC stays 0.94–0.97 even when default-0.50 F1 collapses below 0.12",
        lb_h, lb_slice(15, 30), lb_w, highlight_rows=set(), font_size=8.3,
        strip_items=[
            ("LIGHTGBM RESCUE", "LightGBM jumps from Rank #27 on Original (0.3317) to #15 on ADASYN (0.7556) & #16 on SMOTE (0.7499).", C_PINE),
            ("EXTREME RECALL", "AdaBoost (ADASYN) hits highest recall of all 30 models (90.5%), yet costs $38,739 uncalibrated vs $4,241 tuned.", C_OCHRE),
            ("NAIVE BAYES TRAP", "GaussianNB posts 0.946–0.951 ROC-AUC across all 3 regimes yet ranks #28–#30 (<0.062 PR-AUC).", C_OXBLOOD),
        ],
    )

    # 13. Chart 04: PR-AUC Matrix (Chart Left)
    d.add_chart_rail_slide(
        "04 | 10×3 Matrix",
        "PR-AUC Heatmap: Original Peaks for XGBoost/CatBoost/MLP; SMOTE Lifts Bagging & LightGBM",
        "Source: 10 algorithms × 3 sampling regimes evaluated on identical holdout split",
        "04_basic30_prauc_heatmap.png", "left",
        hero=("0.8305", "Peak PR-AUC Across 30 Models", "XGBoost (Original) edges CatBoost (0.8248) & MLP (0.8199)", C_PINE),
        bullets=[
            ("Mean Paradox Explained:", "SMOTE edges the 10-model average (0.6581 vs 0.6552 Original) strictly because it rescues LightGBM (+0.4182). Across the other 9 models, Original leads."),
            ("Bagging Loves SMOTE:", "Both Extra Trees (+0.0036) and Random Forest (+0.0173) gain PR-AUC under SMOTE as randomized trees average out interpolation noise."),
            ("SMOTE Beats ADASYN 7–3:", "Uniform minority interpolation outperforms borderline-weighted ADASYN on 7 of 10 algorithms."),
            ("Top 4 Advancing to DR:", f"{', '.join(top4)} all exceed 0.80 PR-AUC and advance to PCA / t-SNE / UMAP."),
        ],
        accent=C_PINE,
    )

    # 14. Chart 07: Top 15 Ranking (Full + Strip)
    d.add_chart_full_strip_slide(
        "04 | Top Performers",
        "Top 15 Variations Span All Three Regimes — Only Ensembles & MLP Clear 0.75 PR-AUC",
        "Source: results/basic_30_results.csv sorted by holdout PR-AUC with calibrated Optimal F1",
        "07_basic30_top12_ranking.png",
        [
            ("TOP TIER (>0.80 PR-AUC)", "8 of 30 variations exceed 0.80 PR-AUC: 4 Original, 4 SMOTE, 0 ADASYN (CatBoost ADASYN sits at 0.7994).", C_PINE),
            ("HIGHEST PRECISION", "Extra Trees (Original) hits 98.6% precision (only 1 false positive in 56,651 legit txns) at 73.7% recall.", C_SLATE),
            ("HIGHEST CALIBRATED F1", "XGBoost (Original) reaches 0.8538 Optimal F1, closely followed by Extra Trees (Original) at 0.8503.", C_OXBLOOD),
        ],
    )

    # 15. Chart 05: Default vs Optimal F1 (Full + Strip)
    d.add_chart_full_strip_slide(
        "04 | Prior-Shift Proof",
        "Threshold Calibration Rescues +0.20 to +0.78 F1 Lost to SMOTE/ADASYN Prior Shift",
        "Left: naive p >= 0.50 cutoff · Right: optimal F1 threshold selected along Precision–Recall curve",
        "05_basic30_f1_vs_bestf1_heatmap.png",
        [
            ("LOGISTIC REGRESSION", "ADASYN default F1 = 0.0331 (Precision 1.7%) → calibrated Opt-F1 = 0.8090 (+0.776 recovery!).", C_OXBLOOD),
            ("ADABOOST", "SMOTE default F1 = 0.1125 → calibrated Opt-F1 = 0.8000; ADASYN 0.0452 → 0.7778.", C_OCHRE),
            ("PRODUCTION RULE", "Always decouple training resampling from the operating probability threshold; never ship p >= 0.50 blindly.", C_PINE),
        ],
        accent=C_OXBLOOD,
    )

    # 16. Chart 06: Precision-Recall Shift (Chart Right)
    d.add_chart_rail_slide(
        "04 | Operating Points",
        "Resampling Pushes Every Model Rightward (+11 pp Recall) & Downward (−45 pp Precision)",
        "Source: Default 0.50 operating points across Original → SMOTE (solid) & Original → ADASYN (dashed)",
        "06_basic30_precision_recall_shift.png", "right",
        hero=("−44.8 pp", "Mean Precision Drop (ADASYN)", "0.774 (Original) → 0.438 (SMOTE) → 0.326 (ADASYN) @ 0.50", C_OXBLOOD),
        bullets=[
            ("Recall Gain:", "Mean Recall increases from 0.708 (Original) to 0.808 (SMOTE) and 0.815 (ADASYN), catching ~10 extra frauds per 95 holdout cases."),
            ("Precision Resilience:", "Extra Trees (SMOTE: 0.826) and Random Forest (SMOTE: 0.833) resist false-alarm collapse far better than linear or boosting models."),
            ("Customer Friction Risk:", "At 0.017–0.060 precision (LR / AdaBoost resampled @ 0.50), a bank would falsely decline 16 to 58 good customers per single fraud caught."),
        ],
        accent=C_OXBLOOD,
    )

    # 17. Chart 08: ROC vs PR Curves (Full + Strip)
    d.add_chart_full_strip_slide(
        "04 | Curve Diagnostics",
        "ROC Curves Cluster Tightly Near 0.96–0.98; PR Curves Reveal True Top-End Separation",
        "Best variation of each of the Top 6 distinct algorithms on unseen holdout test data",
        "08_basic30_roc_pr_curves.png",
        [
            ("HIGH-PRECISION PLATEAU", "XGBoost, CatBoost, and Extra Trees maintain >90% precision all the way to ~73% recall.", C_PINE),
            ("DECAY BEYOND 80% RECALL", "Precision drops steeply past 80% recall across all models, marking the ~15–20 stealth frauds indistinguishable from legit behavior.", C_OXBLOOD),
            ("WHY PR-AUC RULES", "ROC-AUC differs by just 0.021 between #1 XGBoost (0.978) and #6 LightGBM (0.956), whereas PR-AUC exposes a 0.075 separation.", C_SLATE),
        ],
    )

    # 18. Chart 09: Confusion Matrices (Full + Strip)
    d.add_chart_full_strip_slide(
        "04 | Error Counts",
        "Top-2 Ensembles Trigger Only 2–3 False Alarms Out of 56,651 Legitimate Transactions on Original Data",
        "Exact confusion matrix counts at default threshold 0.50 for XGBoost (#1) and CatBoost (#2)",
        "09_basic30_confusion_matrices.png",
        [
            ("ORIGINAL PRECISION", "XGBoost: 71 TP, 3 FP, 24 FN (0.005% FPR). CatBoost: 71 TP, 2 FP, 24 FN (0.0035% FPR).", C_PINE),
            ("SMOTE SHIFT", "XGBoost SMOTE catches +4 more frauds (75 TP) but multiplies false alarms 15× (3 → 45 FP) at 0.50 cutoff.", C_OCHRE),
            ("ADASYN SHIFT", "CatBoost ADASYN reaches 78 TP (82.1% recall) but raises FP from 2 → 109 until threshold is recalibrated.", C_OXBLOOD),
        ],
    )

    # 19–25: 7 HIGH-DENSITY PER-MODEL / FAMILY EMPIRICAL SCORECARDS
    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 1/7",
        "XGBoost (#1 Overall): L2-Regularized Histogram Trees Lead PR-AUC (0.8305) & Cost ($3,823)",
        "200 trees, max_depth=6, lr=0.08, subsample=0.8, colsample_bytree=0.8, tree_method='hist'",
        df_b, ["XGBoost"],
        hero=("0.8305", "#1 Overall PR-AUC", "3 FP in 56,651 legit · 6.2s train", C_PINE),
        insights=[
            ("Champion Calibration:", "Original XGBoost achieves 0.959 precision (71 TP, 3 FP) and optimal threshold 0.455 lifts F1 to 0.8538 while minimizing holdout cost to $3,823."),
            ("Resampling Trade-Off:", "SMOTE (+4 TP, 45 FP) and ADASYN (+5 TP, 68 FP) boost raw recall to 79–80% but dilute top-end precision; calibrated Opt-F1 remains strong (0.849 / 0.826)."),
            ("Production Fit:", "Trains on 227k rows in 6.2s and scores live FastAPI single requests in ~5 ms — unambiguous Champion choice."),
        ],
        verdict="Operational Verdict: Deploy XGBoost (Original) as Production Champion at calibrated threshold τ = 0.455 (74.1% dollar loss reduction, <0.01% false-decline rate).",
        accent=C_PINE,
    )

    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 2/7",
        "CatBoost (#2 Overall): Symmetric Oblivious Trees Post Only 2 False Positives & Best ADASYN Score",
        "250 iterations, depth=6, lr=0.08, Logloss · symmetric feature+threshold splits per level",
        df_b, ["CatBoost"],
        hero=("0.8248", "#2 Overall PR-AUC", "Only 2 FP on Original · #1 ADASYN (0.7994)", C_SLATE),
        insights=[
            ("Structural Regularization:", "Symmetric splits act as strong implicit regularizers — CatBoost (Original) ties Random Forest for highest default F1 (0.8452) with only 2 FP out of 56,651 legit rows."),
            ("Best Under ADASYN:", "CatBoost resists ADASYN boundary noise better than every other model (PR-AUC 0.7994, calibrated cost $3,879 — second lowest cost of all 30 models!)."),
            ("Shadow Challenger Role:", "Provides architectural diversity (oblivious trees vs XGBoost depth-wise trees) at 12.0s training time."),
        ],
        verdict="Operational Verdict: Deploy CatBoost (Original) as Shadow Challenger alongside XGBoost; use CatBoost (ADASYN) calibrated when maximizing recall (82.1%).",
        accent=C_SLATE,
    )

    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 3/7",
        "MLP Neural Network (#3 Overall): Oblique Hyperplanes Hit 0.8199 PR-AUC in 8.2 Seconds",
        "StandardScaler + MLP (64→32 ReLU, Adam lr=1e-3, L2 alpha=1e-3, batch=512, early stopping)",
        df_b, ["MLP Neural Net"],
        hero=("0.8199", "#3 Overall PR-AUC", "94.3% Precision on Original · 8.2s train", C_PINE),
        insights=[
            ("Non-Tree Diversity:", "Learns smooth diagonal combinations across V1–V28 instead of axis-aligned cuts, outperforming both Random Forest (0.794) and Extra Trees (0.809) on Original data."),
            ("Early Stopping Protection:", "Validation-monitored early stopping prevented overfitting on 378 minority cases, converging in just 8.2 seconds."),
            ("Resampling Sensitivity:", "SMOTE (0.7586) and ADASYN (0.7426) blur neural decision margins slightly, raising default FPs from 4 to 46 / 33."),
        ],
        verdict="Operational Verdict: Strong non-tree candidate for multi-paradigm ensemble stacking with XGBoost + CatBoost to reduce correlated blind spots.",
        accent=C_PINE,
    )

    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 4/7",
        "Bagging Ensembles (Extra Trees & Random Forest): Only Family Consistently Boosted by SMOTE",
        "100 trees, max_depth=18–20, min_samples_leaf=2, n_jobs=-1",
        df_b, ["Extra Trees", "Random Forest"],
        hero=("0.8121", "Best SMOTE PR-AUC", "Extra Trees SMOTE (#4) & RF SMOTE (#5)", C_PINE),
        insights=[
            ("Why SMOTE Helps Bagging:", "Unlike boosting (which chases synthetic residuals), randomized parallel trees average out synthetic outliers, lifting Extra Trees (+0.0036) & RF (+0.0173) PR-AUC and pushing Recall to 79–80%."),
            ("Ultra-Clean Original Precision:", "Extra Trees (Original) achieves the single highest precision of all 30 models (98.6% — only 1 FP in 56,651 legit txns!) and 0.8503 Opt-F1."),
            ("Speed Advantage of Extra Trees:", "Random split thresholds make Extra Trees 3.7×–7× faster than Random Forest (7.7s vs 54.7s Original; 30.1s vs 112.7s SMOTE) with higher PR-AUC."),
        ],
        verdict="Operational Verdict: Prefer Extra Trees over Random Forest in production — strictly higher PR-AUC across all 3 regimes at a fraction of training compute.",
        accent=C_PINE,
    )

    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 5/7",
        "LightGBM Case Study: Leaf-Wise Instability on 599:1 Skew Rescued (+0.424 PR-AUC) by Resampling",
        "200 trees, num_leaves=31, lr=0.06, subsample=0.8, colsample_bytree=0.8 (no custom scale_pos_weight)",
        df_b, ["LightGBM"],
        hero=("+0.424", "ADASYN PR-AUC Rescue", "0.3317 (Original) → 0.7499 (SMOTE) → 0.7556 (ADASYN)", C_OXBLOOD),
        insights=[
            ("Root Cause of Original Collapse:", "Without heavy L2 reg_lambda or lower learning_rate (as tuned in Version 1), leaf-wise best-first splits over-concentrate on tiny 378-sample minority leaves, causing gradient blow-up (228 FP, PR-AUC 0.3317)."),
            ("Dramatic Resampling Rescue:", "Balancing class gradients via SMOTE (0.7499, Opt-F1 0.8324) and ADASYN (0.7556, Opt-F1 0.8256, Cost $4,154) completely stabilizes training in just 7.3s."),
            ("Key Engineering Lesson:", "Default GBDT libraries are NOT drop-in interchangeable under 600:1 skew — LightGBM requires explicit class weighting, min_child_samples, or resampling."),
        ],
        verdict="Operational Verdict: Never run unregularized default LightGBM on extreme raw imbalance; use tuned reg_lambda/is_unbalance (as in V1) or SMOTE/ADASYN + calibration.",
        accent=C_OXBLOOD,
    )

    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 6/7",
        "AdaBoost & Decision Tree (CART): Extreme Recall (90.5%) Comes With Severe Uncalibrated Cost",
        "AdaBoost: 50 depth-2 trees, lr=0.5 · CART: max_depth=12, min_samples_leaf=4",
        df_b, ["AdaBoost", "Decision Tree"],
        hero=("90.5%", "Peak Recall (AdaBoost ADASYN)", "86/95 frauds caught · yet 3,663 FP @ 0.50!", C_OCHRE),
        insights=[
            ("AdaBoost Exponential Loss:", "Reweighting misclassified borderline synthetic samples drives AdaBoost (ADASYN) to 90.5% Recall (highest of all 30 models), but triggers 3,663 false positives ($38,739 uncalibrated cost) until threshold tuning cuts cost to $4,241."),
            ("Single-Tree Variance:", "CART (Original) is fast and interpretable (79.0% F1, 6 FP), but collapses on SMOTE (0.363 PR-AUC) and ADASYN (0.400) as synthetic points induce noisy axis splits."),
            ("Compute Bottleneck:", "Single-threaded AdaBoost on 453k rows took 288s (46× slower than XGBoost) with −0.087 lower PR-AUC."),
        ],
        verdict="Operational Verdict: Retire single CART and AdaBoost from production scoring; retain shallow CART strictly for human-readable rule-engine documentation.",
        accent=C_OCHRE,
    )

    d.add_model_scorecard_slide(
        "05 | Model Deep-Dive 7/7",
        "Linear & Generative Baselines: Logistic Regression Recovers 0.811 F1; Naive Bayes Fails Precision",
        "Logistic Regression (L2, C=1.0, L-BFGS) · Gaussian Naive Bayes (var_smoothing=1e-9)",
        df_b, ["Logistic Regression", "Gaussian Naive Bayes"],
        hero=("0.8114", "Calibrated LR Optimal F1", "SMOTE LR calibrated · trained in 2.8s", C_SLATE),
        insights=[
            ("Logistic Regression Value:", "Trains in 0.9–3.0s and achieves 0.802–0.811 calibrated Optimal F1 across all 3 regimes ($3,902 cost on SMOTE calibrated!) — ideal lightweight browser/fallback scorer."),
            ("Prior-Shift Textbook Proof:", "LR (ADASYN) gains PR-AUC over Original (0.7080 vs 0.6949), yet default-0.50 precision plunges to 1.7% (5,038 FP = $52,132 cost!) before calibration."),
            ("GaussianNB Heavy-Tail Failure:", "Despite V1–V28 global orthogonality, extreme fraud kurtosis violates Gaussianity — producing 1,250 to 2,400+ false positives across every regime (PR-AUC < 0.062)."),
        ],
        verdict="Operational Verdict: Use calibrated Logistic Regression as zero-latency fallback & browser explainer; disqualify Gaussian Naive Bayes despite its deceptive 0.95 ROC-AUC.",
        accent=C_SLATE,
    )

    # 26. Feature Importance Consensus (Chart Left)
    d.add_chart_rail_slide(
        "06 | Interpretability",
        "All Five Tree Ensembles Converge on V14, V17, V12, V10 & V11 as Structural Fraud Signals",
        "Source: Normalized feature importances extracted across XGBoost, LightGBM, CatBoost, RF & Extra Trees",
        "12_feature_importance_consensus.png", "left",
        hero=("5 / 5", "Cross-Ensemble Consensus", "Identical top-5 predictors across bagging & boosting", C_PINE),
        bullets=[
            ("Model-Agnostic Signal:", "Despite radically different split algorithms (depth-wise, leaf-wise, oblivious, random thresholds), all 5 ensembles anchor on V14, V17, V12, V10, and V11."),
            ("Non-Linear Amount/Time Lift:", "Although linearly uncorrelated with Class (|r| < 0.01), Amount and Time earn meaningful split gain inside interaction branches."),
            ("Audit & PSI Monitoring:", "Track daily Population Stability Index (PSI) specifically on V14, V17, V12, and V10 to detect concept drift before chargebacks spike."),
        ],
        accent=C_PINE,
    )

    # 27. Financial Cost Simulation (Full + Strip)
    d.add_chart_full_strip_slide(
        "06 | Banking Economics",
        f"Calibrated Ensembles Cut 48-Hour Holdout Loss From ${eda['test_total_fraud_usd']:,.0f} to ${best_cost_row['Opt_Total_Cost_USD']:,.0f} ({savings_pct:.1f}% Saved)",
        "Total Holdout Cost = Actual USD Amount of Missed Frauds (FN) + $10 Investigation/Friction Cost per False Positive",
        "10_basic30_financial_cost.png",
        [
            ("LOWEST COST MODEL", f"{best_cost_row['Variation']}: ${best_cost_row['Opt_Total_Cost_USD']:,.2f} calibrated cost (${dollars_saved:,.2f} saved on 56.7k txns).", C_PINE),
            ("RUNNER-UP SURPRISE", "CatBoost (ADASYN) calibrated ($3,879) and Logistic Regression (SMOTE) calibrated ($3,902) rival top GBDTs on pure USD loss.", C_SLATE),
            ("ANNUALIZED IMPACT", "Scaled linearly to 1M weekly transactions, cutting loss by 74.1% avoids ~$193k/week (~$10M/year) in net fraud + alert overhead.", C_OXBLOOD),
        ],
        accent=C_PINE,
    )

    # 28. Latency & Pareto Frontier (Chart Right)
    d.add_chart_rail_slide(
        "06 | Compute Efficiency",
        "Efficiency Frontier: XGBoost & CatBoost Hit >0.82 PR-AUC in 6–12s With Sub-6ms API Latency",
        "Training wall-clock seconds (log scale) vs. holdout PR-AUC; bubble area proportional to inference ms / 1k txns",
        "11_basic30_speed_vs_prauc.png", "right",
        hero=("6.2 sec", "Champion Training Time", "XGBoost (Original) · 4.5–5.3 ms live FastAPI latency", C_PINE),
        mini_table=(
            ["Model (Original)", "PR-AUC", "Train (s)", "ms / 1k"],
            [
                ["XGBoost", "0.8305", "6.2", "1.4"],
                ["CatBoost", "0.8248", "12.0", "1.1"],
                ["MLP Neural Net", "0.8199", "8.2", "0.9"],
                ["Extra Trees", "0.8085", "7.7", "6.8"],
                ["Random Forest", "0.7941", "54.7", "7.4"],
            ],
            [1.65, 0.85, 0.90, 0.88],
        ),
        bullets=[
            ("Real-Time SLA Margin:", "Payment authorization budgets allow ~50–100 ms end-to-end; histogram GBDTs consume <6 ms including HTTP & scaling."),
            ("Resampling Tax:", "Doubling rows to 453k via SMOTE/ADASYN adds 2×–4× training time (AdaBoost 288s, RF 113s) with net PR-AUC decline on GBDTs."),
        ],
        accent=C_PINE,
    )

    # 29. Advanced DR Methodology & Leakage-Free Parametric t-SNE
    s29 = d._slide(C_PAPER)
    y29 = d._chrome(s29, "07 | Dimensionality Reduction Protocol", "Leakage-Free Parametric t-SNE (R² = 0.9688) Enables True Out-of-Sample Testing Alongside PCA & UMAP", "All 24 DR pipelines evaluated on the identical unseen 56,746-row holdout test set")
    dr_stages = [
        ("1. Z-SCORE", "Train StandardScaler", "Zero-mean / unit-var fit\nstrictly on X_train\nacross all 30 features.", C_INK),
        ("2. ANCHOR", "Stratified Subset", "100% of train frauds (378)\n+ 8k (t-SNE) / 12k (UMAP)\nrandom legit train rows.", C_SLATE),
        ("3. FIT", "PCA / t-SNE / UMAP", "PCA on full train;\nt-SNE (perplexity=30) &\nUMAP (n_neighbors=15).", C_PINE),
        ("4. TRANSFORM", "Out-of-Sample Map", "PCA & UMAP: .transform()\nt-SNE: MLPRegressor\nencoder (R² = 0.9688).", C_OCHRE),
        ("5. CLASSIFY", "Top 4 Models", "XGBoost, CatBoost,\nMLP Neural Net &\nExtra Trees on Z_test.", C_OXBLOOD),
    ]
    x29 = 0.55
    for i, (tag, hd, bd, acc) in enumerate(dr_stages):
        d._rect(s29, Inches(x29), y29 + Inches(0.14), Inches(2.25), Inches(2.20), C_WHITE, border_color=C_RULE, border_pt=0.7)
        d._rect(s29, Inches(x29), y29 + Inches(0.14), Inches(2.25), Inches(0.065), acc)
        d._text(s29, Inches(x29 + 0.14), y29 + Inches(0.28), Inches(1.97), Inches(0.20), tag, size=8.5, font=F_MONO, bold=True, color=acc)
        d._text(s29, Inches(x29 + 0.14), y29 + Inches(0.50), Inches(1.97), Inches(0.30), hd, size=12.5, font=F_SERIF, bold=True, color=C_INK)
        d._text(s29, Inches(x29 + 0.14), y29 + Inches(0.86), Inches(1.97), Inches(1.40), bd, size=9.4, font=F_MONO, color=C_INK2, spacing=1.25)
        if i < 4:
            d._text(s29, Inches(x29 + 2.25), y29 + Inches(1.06), Inches(0.245), Inches(0.35), "→", size=16, font=F_SANS, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        x29 += 2.495

    # Summary comparison table of the 3 DR engines
    d._text(s29, Inches(0.55), y29 + Inches(2.58), Inches(12.2), Inches(0.24), "TECHNICAL COMPARISON OF THE THREE EVALUATED DIMENSIONALITY REDUCTION ENGINES", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    d._fin_table(
        s29, Inches(0.55), y29 + Inches(2.88),
        ["Method", "Geometry", "Dims Tested", "Out-of-Sample Map", "Fit+Transform (s)", "Best Pipeline PR-AUC"],
        [
            ["PCA", "Global linear orthogonal projection", "15D, 10D, 2D", "Native linear projection", "0.03 – 0.04 s", "0.7306 (PCA-10D + CatBoost)"],
            ["Parametric t-SNE", "Local Student-t neighborhood KL", "2D", "Train-only MLP (R²=0.9688)", "57.43 s", "0.4885 (t-SNE-2D + Extra Trees)"],
            ["UMAP", "Fuzzy simplicial Riemannian manifold", "10D, 2D", "Native .transform(X_test)", "29.5s (2D) / 251s (10D)", "0.6377 (UMAP-2D + Extra Trees)"],
        ],
        [1.85, 2.75, 1.35, 2.35, 1.75, 2.18],
        font_size=8.8, highlight_rows={1, 3}, row_h=0.35,
    )
    d._bottom_strip(s29, [
        ("ANCHOR DESIGN", "Preserving 100% of training frauds (378) inside the anchor avoids starving t-SNE/UMAP of minority manifold topology.", C_PINE),
        ("ZERO TEST PEEKING", "Unseen test transactions never enter PCA covariance, t-SNE perplexity graphs, or UMAP k-NN graphs.", C_SLATE),
    ])

    # 30. PCA Scree Plot (Chart Left)
    cum10 = dr_meta["pca_cumulative_variance"][9] * 100
    cum15 = dr_meta["pca_cumulative_variance"][14] * 100
    cum2 = dr_meta["pca_cumulative_variance"][1] * 100
    d.add_chart_rail_slide(
        "07 | PCA Discovery",
        f"Flat PCA Eigenspectrum Confirms V1–V28 Are Already Decorrelated (10D = {cum10:.1f}% Variance)",
        "Source: Standardized PCA across all 30 features fitted strictly on training split (N = 226,980)",
        "13_dr_pca_scree.png", "left",
        hero=(f"{cum10:.1f}%", "Variance Captured at PCA-10D", f"PCA-2D = {cum2:.1f}% · PCA-15D = {cum15:.1f}% (no elbow)", C_OXBLOOD),
        bullets=[
            ("Double-PCA Phenomenon:", "Because V1–V28 were already orthogonalized by the ULB publisher, each standardized PC carries ~3.3% uniform variance."),
            ("Unsupervised Blind Spot:", "PCA ranks axes by global variance, not fraud separability — dropping V14/V17 directions causes PCA-2D PR-AUC to collapse to 0.028."),
            ("10D Sweet Spot:", "Surprisingly, PCA-10D + CatBoost (0.7306) slightly beats PCA-15D + CatBoost (0.7262) by filtering noisy mid-spectrum components."),
        ],
        accent=C_OXBLOOD,
    )

    # 31. 2D Manifolds Comparison (Full + Strip)
    d.add_chart_full_strip_slide(
        "07 | 2D Manifold Geometry",
        "2D Holdout Maps: UMAP & Parametric t-SNE Isolate Fraud Pockets Invisible to Linear PCA-2D",
        "All 95 unseen holdout frauds (crimson) overlaid on 4,000 random holdout legitimate transactions (slate)",
        "14_dr_2d_manifolds.png",
        [
            ("PCA-2D COLLAPSE", "Linear 2D projection mixes frauds directly into the vertical legit axis → CatBoost PR-AUC = 0.0284, F1 = 0.000.", C_OXBLOOD),
            ("PARAMETRIC t-SNE-2D", "Out-of-sample MLP encoder (R²=0.969) cleanly isolates a dense left-hand fraud cluster → Extra Trees PR-AUC = 0.4885 (17.2× PCA).", C_SLATE),
            ("UMAP-2D WINNER", "Concentrates frauds into tight peripheral islands (top y≈14) → Extra Trees PR-AUC = 0.6377, Opt-F1 = 0.7296 (22.4× PCA!).", C_PINE),
        ],
        accent=C_PINE,
    )

    # 32. Complete Advanced DR Leaderboard (Top 16 of 24)
    adv_h = ["#", "DR Pipeline", "Method", "Dims", "PR-AUC", "Δ vs 30D", "ROC", "F1(0.5)", "Opt-F1", "Opt Cost", "Time"]
    adv_w = [0.38, 2.75, 1.85, 0.58, 0.86, 0.92, 0.80, 0.80, 0.80, 0.98, 0.72]
    adv_rows = [
        [str(i + 1), r["Pipeline"], r["DR_Method"], f"{int(r['Dimensions'])}D",
         f"{r['PR_AUC']:.4f}", f"{r['Delta_PR_AUC']:+.4f}", f"{r['ROC_AUC']:.4f}",
         f"{r['F1']:.4f}", f"{r['Best_F1']:.4f}", f"${r['Opt_Total_Cost_USD']:,.0f}", f"{r['Train_Time_Sec']:.1f}s"]
        for i, (_, r) in enumerate(df_adv.head(15).iterrows())
    ]
    d.add_table_slide(
        "07 | Advanced DR Leaderboard",
        "Top 15 of 24 Dimensionality Reduction Pipelines: PCA-10D Leads Rank; UMAP-2D Dominates 2D",
        "Full 24-row results saved in results/advanced_dr_results.csv · Δ PR-AUC relative to each model's Full 30D Original baseline",
        adv_h, adv_rows, adv_w, highlight_rows={1, 2, 9}, font_size=8.3,
        strip_items=[
            ("BEST COMPRESSED", "PCA-10D + CatBoost: 0.7306 PR-AUC (Δ −0.0941) while cutting feature dimensionality by 67%.", C_PINE),
            ("BEST 2D PIPELINE", "UMAP-2D + Extra Trees (Rank #9): 0.6377 PR-AUC & 0.7296 Opt-F1 using just 2 coordinates!", C_SLATE),
            ("BOTTOM 4 (PCA-2D)", "All four PCA-2D pipelines rank #21–#24 with PR-AUC 0.0016–0.0284 and F1 = 0.000.", C_OXBLOOD),
        ],
    )

    # 33. Chart 15: 30D vs DR Grouped Comparison (Full + Strip)
    d.add_chart_full_strip_slide(
        "07 | Compression Trade-Off",
        "Full 30D Features Outperform Pure Dimensionality Reduction Across All Four Top Classifiers",
        "Holdout PR-AUC comparing 30D Original baseline against PCA (15/10/2D), UMAP (10/2D), and Parametric t-SNE (2D)",
        "15_dr_performance_comparison.png",
        [
            ("TREE INVARIANCE", "Modern GBDTs & Extra Trees already ignore irrelevant features via split selection — discarding 30D inputs only removes signal.", C_PINE),
            ("UMAP-2D ≈ UMAP-10D", "Extra Trees on UMAP-2D (0.638) actually slightly edges UMAP-10D (0.628) while running 8.5× faster to fit (29.5s vs 251s).", C_SLATE),
            ("MLP SENSITIVITY", "MLP Neural Net drops sharpest on non-linear embeddings (UMAP-2D: 0.539; t-SNE-2D: 0.318) compared with tree ensembles.", C_OCHRE),
        ],
    )

    # 34. Chart 16: Delta PR-AUC Heatmap + Production DR Matrix (Chart Left)
    d.add_chart_rail_slide(
        "07 | DR Guidance",
        "Δ PR-AUC Matrix Quantifies Exact Signal Cost & Guides Production Role of Each Reducer",
        "Source: Reduced-dimension PR-AUC minus Full 30D Original baseline across Top 4 models",
        "16_dr_delta_heatmap.png", "left",
        hero=("−0.087", "Smallest Compression Loss", "PCA-10D + Extra Trees (67% fewer features)", C_SLATE),
        mini_table=(
            ["Method", "Best Production Role", "Avoid For"],
            [
                ["PCA", "Linear drift & storage", "Double-PCA 2D"],
                ["Param t-SNE", "Analyst fraud-ring map", "Raw 2D scoring"],
                ["UMAP-2D", "Visual triage + meta-feat", "Replacing 30D"],
            ],
            [1.15, 1.78, 1.35],
        ),
        bullets=[
            ("Hybrid Feature Augmentation:", "Rather than replacing 30D features, append UMAP-2D coordinates and PCA reconstruction error as *extra* signals alongside V1–V28."),
            ("Consistency Across Classifiers:", "Uniform red/yellow row bands prove performance loss is dictated by representation geometry, not classifier capacity."),
        ],
        accent=C_SLATE,
    )

    # 35. Unified Production Serving Architecture & Verified Test Results
    s35 = d._slide(C_PAPER)
    y35 = d._chrome(s35, "08 | Production Architecture", "Single Serialized Model Bundle Eliminates Train-Serving Skew Across FastAPI, Gradio & Static Web", "All endpoints verified via automated scripts/verify_services.py (FastAPI TestClient + Gradio Blocks)")
    arch_cols = [
        ("ARTIFACT", "model_bundle.joblib", "Top 5 distinct models\n+ fitted RobustScaler\n+ exact feature order\n+ calibrated cutoffs.", C_INK),
        ("REST API", "FastAPI (api.py)", "6 Pydantic v2 routes:\n/health, /models, /samples\n/predict, /batch, /csv\nSwagger UI at /docs.", C_SLATE),
        ("LOCAL UI", "Gradio (app.py)", "Editorial Risk Desk:\n5 tabs, Plotly charts,\nlive 5-model consensus\n& batch CSV scanner.", C_PINE),
        ("STATIC WEB", "GitHub Pages", "Zero-server docs/ build:\nKaTeX specs, Plotly.js\n& client CSV scorer\n(yuwind26.github.io).", C_OXBLOOD),
    ]
    x35 = 0.55
    for i, (tag, hd, bd, acc) in enumerate(arch_cols):
        d._rect(s35, Inches(x35), y35 + Inches(0.10), Inches(2.84), Inches(2.05), C_WHITE, border_color=C_RULE, border_pt=0.7)
        d._rect(s35, Inches(x35), y35 + Inches(0.10), Inches(2.84), Inches(0.065), acc)
        d._text(s35, Inches(x35 + 0.14), y35 + Inches(0.24), Inches(2.56), Inches(0.20), tag, size=8.5, font=F_MONO, bold=True, color=acc)
        d._text(s35, Inches(x35 + 0.14), y35 + Inches(0.46), Inches(2.56), Inches(0.28), hd, size=12.5, font=F_SERIF, bold=True, color=C_INK)
        d._text(s35, Inches(x35 + 0.14), y35 + Inches(0.80), Inches(2.56), Inches(1.25), bd, size=9.2, font=F_MONO, color=C_INK2, spacing=1.22)
        if i < 3:
            d._text(s35, Inches(x35 + 2.84), y35 + Inches(0.96), Inches(0.29), Inches(0.35), "→", size=16, font=F_SANS, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)
        x35 += 3.13

    d._text(s35, Inches(0.55), y35 + Inches(2.40), Inches(12.2), Inches(0.24), "AUTOMATED END-TO-END VERIFICATION LOG (scripts/verify_services.py)", size=8.5, font=F_MONO, bold=True, color=C_MUTED)
    d._fin_table(
        s35, Inches(0.55), y35 + Inches(2.70),
        ["Check / Endpoint", "Test Payload", "Verified Response Output", "Latency", "Status"],
        [
            ["GET /health", "Liveness probe", "status='ok', best_model='XGBoost (Original)', served=5", "< 1 ms", "PASS"],
            ["GET /models", "Registry query", "basic_30=30, advanced_dr=24, top-10 ledgers returned", "< 2 ms", "PASS"],
            ["POST /predict (Fraud)", "Real unseen holdout fraud ($1.00)", "prob=0.9997, label='FRAUD', tier='CRITICAL'", "5.25 ms", "PASS"],
            ["POST /predict (Legit)", "Real unseen holdout legit ($850)", "prob=0.0000, label='LEGITIMATE', tier='LOW'", "4.61 ms", "PASS"],
            ["POST /predict/batch", "5 real holdout cases (JSON)", "total=5, flagged=2, per-row risk tiers returned", "6.10 ms", "PASS"],
            ["POST /predict/csv", "Multipart CSV upload", "rows=5, flagged=2, top-k risk table ranked", "8.40 ms", "PASS"],
            ["Gradio build_app()", "Full 5-tab editorial Risk Desk", "77 Gradio blocks + 10 interactive Plotly charts built", "Boot OK", "PASS"],
        ],
        [2.15, 2.55, 5.25, 1.15, 1.13],
        font_size=8.4, highlight_rows={3, 4}, row_h=0.31,
    )

    # 36. Live Editorial Risk-Desk Web App Screenshot Showcase!
    d.add_chart_rail_slide(
        "08 | Live Web App",
        "Handcrafted Editorial Risk-Desk UI Deployed Live to GitHub Pages (Zero Heavy Frameworks)",
        "Live URL: https://yuwind26.github.io/G140A004CreditCardAnomalyDetection/  ·  Local Gradio: python app.py (port 7860)",
        "17_risk_desk_web_ui.png", "left",
        hero=("Live", "GitHub Pages Deployment", "gh-pages branch · zero-server static + local Gradio parity", C_PINE),
        bullets=[
            ("Editorial Fintech Visual System:", "Warm paper canvas (#F7F5F0), Deep Pine (#164436) & Oxblood (#8E1F18), Newsreader serif + JetBrains Mono tabular figures, forced light-mode contrast immunity."),
            ("Live Interactive Workbench:", "One-click unseen holdout presets, threshold slider, live feature overrides, probability gauge, and Plotly log-odds attribution chart."),
            ("Complete Analytics + KaTeX Specs:", "Interactive 10×3 heatmap, SMOTE calibration dumbbell, switchable 2D manifolds (UMAP/t-SNE/PCA), ROC/PR/Cost charts, and KaTeX-typeset algorithm formulas."),
            ("Zero-Error Browser CSV Scanner:", "gradio-lite.html runs calibrated scoring & CSV batch uploads natively in-browser with zero Pyodide wheel breakage."),
        ],
        accent=C_PINE,
    )

    # 37. FastAPI Contract & Real Verified JSON Output
    s37 = d._slide(C_PAPER)
    y37 = d._chrome(s37, "08 | FastAPI Microservice", "Typed FastAPI Contract Delivers Sub-6ms Single Scoring & Multipart Forensic CSV Screening", "Run locally: uvicorn api:app --host 127.0.0.1 --port 8000  ·  OpenAPI Swagger UI: /docs")
    d._fin_table(
        s37, Inches(0.55), y37 + Inches(0.05),
        ["Route", "Schema / Input", "Response Fields", "Primary Use Case"],
        [
            ["GET /health", "None", "status, best_model, served_models_count", "K8s / LB readiness probe"],
            ["GET /models", "None", "served_models, top_10_basic, top_10_advanced_dr", "Model registry inspection"],
            ["GET /samples", "None", "5 real unseen holdout transactions", "QA smoke testing & demos"],
            ["POST /predict", "TransactionInput + model_name + threshold", "fraud_probability, label, risk_tier, latency_ms", "Real-time card authorization"],
            ["POST /predict/batch", "List[TransactionInput] + config", "total_transactions, flagged_fraud_count, results[]", "Micro-batch settlement check"],
            ["POST /predict/csv", "Multipart CSV + top_k", "total_rows, flagged_fraud_count, top_highest_risk[]", "Forensic analyst batch scan"],
        ],
        [1.95, 3.00, 4.15, 3.13],
        font_size=8.6, highlight_rows={4}, row_h=0.33,
    )

    # Bottom verified JSON payload & curl panel (dark crisp code block on left, risk tiering policy table on right)
    code_top = y37 + Inches(2.58)
    d._text(s37, Inches(0.55), code_top, Inches(6.2), Inches(0.22), "VERIFIED LIVE RESPONSE (POST /predict — REAL HOLDOUT FRAUD)", size=8.3, font=F_MONO, bold=True, color=C_MUTED)
    d._rect(s37, Inches(0.55), code_top + Inches(0.26), Inches(6.25), Inches(2.70), C_DARK)
    sample_resp = (
        '{\n'
        '  "model_used": "XGBoost (Original)",\n'
        '  "threshold_used": 0.45464,\n'
        '  "fraud_probability": 0.999708,\n'
        '  "prediction": 1,\n'
        '  "label": "FRAUD",\n'
        '  "risk_tier": "CRITICAL",\n'
        '  "latency_ms": 5.251\n'
        '}'
    )
    d._text(s37, Inches(0.75), code_top + Inches(0.38), Inches(5.85), Inches(2.45), sample_resp, size=10.5, font=F_MONO, color=RGBColor(235, 231, 222), spacing=1.24)

    d._text(s37, Inches(7.05), code_top, Inches(5.7), Inches(0.22), "OPERATIONAL RISK TIERING POLICY", size=8.3, font=F_MONO, bold=True, color=C_MUTED)
    d._fin_table(
        s37, Inches(7.05), code_top + Inches(0.26),
        ["Risk Tier", "Probability Band", "Automated Action"],
        [
            ["CRITICAL", "p >= 0.85", "Hard decline + immediate cardholder SMS"],
            ["HIGH", "τ_opt <= p < 0.85", "Step-up 3DS2 / OTP biometric challenge"],
            ["MODERATE", "0.15 <= p < τ_opt", "Approve + log to async analyst queue"],
            ["LOW", "p < 0.15", "Straight-through approve (<6 ms SLA)"],
        ],
        [1.25, 1.65, 2.83],
        font_size=8.6, highlight_rows={1}, row_h=0.45,
    )
    d._text(s37, Inches(7.05), code_top + Inches(2.60), Inches(5.73), Inches(0.45), "Deliverables archived in GitHub (main + gh-pages) and packaged in CreditCardAnomalyDetection_G140A004.zip (73 files).", size=9.0, font=F_SANS, italic=True, color=C_MUTED)

    # 38. Closing Editorial Recommendations Slide
    d.add_closing(best_row, best_cost_row, savings_pct)

    out_path = REPORTS_DIR / "G140A004_CreditCardAnomalyDetection_Report.pptx"
    d.save(out_path)


if __name__ == "__main__":
    generate_pptx_report()
