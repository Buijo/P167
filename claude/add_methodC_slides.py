"""Appends the Method C (original + edit) results slides to the progress deck,
matching its existing style (white, Arial, black outlined boxes), and moves them
before the final 'Question!' slide."""
import sys
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE

deck, summary_csv, out = sys.argv[1], sys.argv[2], sys.argv[3]
BLACK = RGBColor(0, 0, 0)
GRAY = RGBColor(0x59, 0x59, 0x59)
COLORS = {"latent_z": RGBColor(0x1F, 0x77, 0xB4), "output_csi": RGBColor(0xFF, 0x7F, 0x0E),
          "residual_edit": RGBColor(0x2C, 0xA0, 0x2C)}

prs = Presentation(deck)
layout = next(l for l in prs.slide_layouts if l.name == "DEFAULT")
s = pd.read_csv(summary_csv)
lambdas = sorted(s["lambda"].unique())


def new_slide(notes):
    slide = prs.slides.add_slide(layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def text(slide, x, y, w, h, paras, size=15, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
    """paras: list of str or (str, bold) or list of (str, bold) runs."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        if i:
            para.space_before = Pt(6)
        runs = p if isinstance(p, list) else [p if isinstance(p, tuple) else (p, False)]
        for t, bold in runs:
            r = para.add_run()
            r.text = t
            r.font.name = "Arial"
            r.font.size = Pt(size)
            r.font.bold = bold
            r.font.color.rgb = BLACK
    return tb


def box(slide, x, y, w, h):
    shp = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.background()
    shp.line.color.rgb = BLACK
    shp.line.width = Pt(1)
    shp.shadow.inherit = False
    return shp


def title(slide, t, sub=None):
    text(slide, 0.5, 0.35, 9.0, 0.6, [(t, True)], size=28, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        text(slide, 0.5, 1.05, 9.0, 0.4, [sub], size=15)


def rng(method, col, scale=1.0, fmt="{:.1f}", lam_pos=False):
    v = s[s["method"] == method]
    if lam_pos:
        v = v[v["lambda"] > 0]
    v = v[col] * scale
    lo, hi = fmt.format(v.min()), fmt.format(v.max())
    return lo if lo == hi else f"{lo}–{hi}"


# ---------------- slide 1: results table ----------------
sl = new_slide(
    "We built the edit model from the previous slide (Method C) and tested it with exactly the same data, "
    "encoder, lambda values, epochs and attackers as Methods A and B. The only change: the decoder outputs an "
    "edit, and the released CSI is the original plus that edit.\n\n"
    "Movement kept is dynamic R-squared: how much of the time-varying part of the CSI survives in the released "
    "CSI (100% = all of it). Height error is from a NEW attacker trained from scratch on the released CSI. "
    "Distortion is the mean squared difference between released and original CSI (normalized units).\n\n"
    "Result: movement is fixed (about 97%), but height is no longer hidden - the new attacker does as well as "
    "on raw CSI.")
title(sl, "Results: old models vs the new edit model",
      "Same data, encoder, λ values and attackers. Only change: released CSI = original + edit.")

rows = [
    ["Averaged over 3 room setups", "Raw CSI", "A (old)", "B (old)", "C (new)"],
    ["Movement kept (for presence)", "100%", "≈ 0%", "≈ 0%",
     rng("residual_edit", "dynamic_r2", 100, "{:.0f}", lam_pos=True) + "%"],
    ["Height error, new attacker", f"{s['raw_best_mae'].iloc[0]:.1f} cm",
     rng("latent_z", "best_csi_mae") + " cm", rng("output_csi", "best_csi_mae") + " cm",
     rng("residual_edit", "best_csi_mae") + " cm"],
    ["Distortion from original", "0", rng("latent_z", "recon_mse", fmt="{:.2f}"),
     rng("output_csi", "recon_mse", fmt="{:.2f}"),
     "≤ " + f"{s[s['method'] == 'residual_edit']['recon_mse'].max():.3f}"],
]
col_w = [3.3, 1.35, 1.45, 1.45, 1.45]
tbl = sl.shapes.add_table(len(rows), 5, Inches(0.5), Inches(1.6), Inches(sum(col_w)), Inches(1.6)).table
for j, w in enumerate(col_w):
    tbl.columns[j].width = Inches(w)
for i, row in enumerate(rows):
    tbl.rows[i].height = Inches(0.4)
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.fill.background()
        cell.margin_left = cell.margin_right = Inches(0.1)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.text = ""
        r = tf.paragraphs[0].add_run()
        r.text = val
        r.font.name = "Arial"
        r.font.size = Pt(13)
        r.font.bold = i == 0 or j == 4
        r.font.color.rgb = BLACK
# Black 1pt grid like the A vs B table.
from pptx.oxml.ns import qn
from lxml import etree
for i in range(len(rows)):
    for j in range(5):
        tcPr = tbl.cell(i, j)._tc.get_or_add_tcPr()
        for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
            ln = etree.SubElement(tcPr, qn(side), w="12700", cap="flat", cmpd="sng")
            sf = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(sf, qn("a:srgbClr"), val="000000")
        # Fill must come after the borders in the schema; move noFill to the end.
        for nf in tcPr.findall(qn("a:noFill")):
            tcPr.remove(nf)
            tcPr.append(nf)
tbl_shape = sl.shapes[-1]
tbl_shape.table.first_row = False
tbl_shape.table.horz_banding = False

text(sl, 0.5, 3.45, 9.0, 0.3, ["Guessing the average height gives 8 cm of error. That is what fully hidden looks like."],
     size=13)
text(sl, 0.5, 3.9, 9.0, 1.3, [
    [("Movement is fixed: ", True), ("about 97% of it now survives (old models: none).", False)],
    [("But height is no longer hidden: ", True), ("a new attacker does as well as on raw CSI (2.7 cm).", False)],
    [("Why: ", True), ("the edit is tiny, about 30× smaller than the old model's changes.", False)],
], size=15)

# ---------------- slide 2: charts vs lambda ----------------
sl = new_slide(
    "Same numbers as the table, shown for every privacy strength lambda (averaged over the 3 room setups).\n\n"
    "Left: the old models (A blue, B orange) keep essentially no movement at any lambda, because they rebuild "
    "the whole window from 64 numbers. The edit model (C, green) keeps nearly all of it; it only drops a little "
    "as lambda grows.\n\n"
    "Right: higher is more private. 8 cm means height is fully hidden (mean-height guess); 2.7 cm is what an "
    "attacker gets on raw CSI. The old models sit about 1 cm above raw; the edit model sits right on the raw line "
    "at every lambda.")
title(sl, "Movement is kept, but height still leaks",
      "Averaged over 3 room setups, for each privacy strength λ.")

cats = [f"{l:g}" for l in lambdas]
names = {"latent_z": "A (old)", "output_csi": "B (old)", "residual_edit": "C (new): original + edit"}


def series(method, col, scale):
    v = s[s["method"] == method].sort_values("lambda")
    return [round(float(x) * scale, 2) for x in v[col]]


def line_chart(x, y, w, h, chart_title, col, scale, refs, ymin, ymax, unit):
    cd = CategoryChartData()
    cd.categories = cats
    for m in names:
        cd.add_series(names[m], series(m, col, scale))
    for name, val in refs:
        cd.add_series(name, [val] * len(cats))
    gf = sl.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.has_title = True
    ch.chart_title.text_frame.text = chart_title
    p = ch.chart_title.text_frame.paragraphs[0]
    p.runs[0].font.size = Pt(13)
    p.runs[0].font.bold = True
    p.runs[0].font.name = "Arial"
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size = Pt(10)
    ch.legend.font.name = "Arial"
    va = ch.value_axis
    va.minimum_scale, va.maximum_scale = ymin, ymax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
    va.tick_labels.font.size = Pt(10)
    va.tick_labels.font.name = "Arial"
    va.has_title = True
    va.axis_title.text_frame.text = unit
    va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    va.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(10)
    ca.tick_labels.font.name = "Arial"
    ca.has_title = True
    ca.axis_title.text_frame.text = "Privacy strength λ"
    ca.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    ca.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
    plot = ch.plots[0]
    for i, ser in enumerate(plot.series):
        ser.smooth = False
        ln = ser.format.line
        if i < 3:
            m = list(names)[i]
            ln.color.rgb = COLORS[m]
            ln.width = Pt(2.25 if m == "residual_edit" else 1.5)
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 6
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = COLORS[m]
            ser.marker.format.line.color.rgb = COLORS[m]
        else:
            ln.color.rgb = BLACK if "guess" in refs[i - 3][0] else GRAY
            ln.width = Pt(1)
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH if "guess" in refs[i - 3][0] else MSO_LINE_DASH_STYLE.SOLID
            ser.marker.style = XL_MARKER_STYLE.NONE


line_chart(0.4, 1.5, 4.5, 3.9, "Movement kept (%)  ↑ better", "dynamic_r2", 100,
           [("Raw CSI", 100)], -10, 110, "% of movement kept")
line_chart(5.1, 1.5, 4.5, 3.9, "Height error of a new attacker  ↑ more private", "best_csi_mae", 1,
           [("Raw CSI", round(float(s["raw_best_mae"].iloc[0]), 2)), ("Mean-height guess (fully hidden)", 8.0)],
           0, 9, "cm")

# ---------------- slide 3: why + what next ----------------
sl = new_slide(
    "Why the edit model leaks: the reconstruction loss MSE(released, original) is now exactly the size of the "
    "edit, so training pushes the edit towards zero. The edits it learned are about 30 times smaller than the "
    "changes the old models made. That is enough to confuse its own training adversary (its height error rises "
    "to about 5.5 cm), but a new attacker trained on the released CSI is not fooled.\n\n"
    "What we are trying now: lower the reconstruction weight (1.0 -> 0.1 and 0.01) so the edit is allowed to be "
    "bigger, then check that movement is still kept and whether a new attacker's error moves toward 8 cm. "
    "Same notebook, same everything else; results go into the same comparison.")
title(sl, "Why the edit model leaks, and what we're trying next")

stats = [
    (rng("residual_edit", "dynamic_r2", 100, "{:.0f}", lam_pos=True) + "%", "movement kept", "old models: ≈ 0%"),
    (f"{s[s['method'] == 'residual_edit']['best_csi_mae'].mean():.1f} cm", "height error, new attacker",
     f"raw CSI: {s['raw_best_mae'].iloc[0]:.1f} cm · hidden: 8 cm"),
    (f"{rng('residual_edit', 'adversary_mae', lam_pos=True)} cm", "height error, its own adversary",
     "fooled its own adversary, not a new one"),
]
for k, (big, label, small) in enumerate(stats):
    x = 0.5 + k * 3.1
    box(sl, x, 1.2, 2.8, 1.75)
    text(sl, x + 0.15, 1.3, 2.5, 0.65, [(big, True)], size=28, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    text(sl, x + 0.15, 2.0, 2.5, 0.35, [(label, True)], size=13, align=PP_ALIGN.CENTER)
    text(sl, x + 0.15, 2.4, 2.5, 0.45, [small], size=11, align=PP_ALIGN.CENTER)

text(sl, 0.5, 3.15, 9.0, 0.7, [
    [("The cause: ", True),
     ("the training loss penalises the size of the edit, so it learns tiny edits (about 30× smaller than "
      "the old model's changes). Tiny edits leave the height information in place.", False)],
], size=14)
box(sl, 0.5, 4.05, 9.0, 1.15)
text(sl, 0.7, 4.15, 8.6, 0.95, [
    [("Now running: ", True), ("let the edit be bigger", False)],
    "Lower the reconstruction weight from 1.0 to 0.1 and 0.01, then check movement kept "
    "and whether a new attacker's error moves toward 8 cm.",
], size=14)

# ---------------- move the 3 new slides before the last original slide ----------------
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
question = ids[-4]  # last original slide ("Question!")
sldIdLst.remove(question)
sldIdLst.append(question)

prs.save(out)
print("saved", out, "slides:", len(prs.slides))
