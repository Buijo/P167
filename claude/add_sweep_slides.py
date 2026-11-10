"""Adds the reconstruction-weight sweep slides (after 'Why the edit model leaks...',
before 'Question!'), in the deck's existing style."""
import sys
from pathlib import Path
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.oxml.ns import qn
from lxml import etree

deck, res_dir, picture, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4]
BLACK, GRAY = RGBColor(0, 0, 0), RGBColor(0x59, 0x59, 0x59)

RUNS = {  # key: (csv stem, label, color)
    "A": ("results_latent_z", "A (old)", RGBColor(0x1F, 0x77, 0xB4)),
    "B": ("results_output_csi", "B (old)", RGBColor(0xFF, 0x7F, 0x0E)),
    "C1": ("results_residual_edit", "C, weight 1", RGBColor(0x2C, 0xA0, 0x2C)),
    "C0.1": ("results_residual_edit_rw0.1", "C, weight 0.1", RGBColor(0x94, 0x67, 0xBD)),
    "C0.01": ("results_residual_edit_rw0.01", "C, weight 0.01", RGBColor(0xD6, 0x27, 0x28)),
}
# Average over the 3 room setups for each λ; MAE in cm, movement in %.
avg = {}
for k, (stem, _, _) in RUNS.items():
    d = pd.read_csv(res_dir / f"{stem}.csv").groupby("lambda").mean(numeric_only=True).reset_index()
    for c in ("best_csi_mae", "adversary_mae", "raw_best_mae", "baseline_mae"):
        d[c] *= 100
    d["dynamic_r2"] *= 100
    avg[k] = d
lambdas = list(avg["A"]["lambda"])
RAW = float(avg["A"]["raw_best_mae"].iloc[0])

prs = Presentation(deck)
layout = next(l for l in prs.slide_layouts if l.name == "DEFAULT")


def new_slide(notes):
    slide = prs.slides.add_slide(layout)
    for ph in list(slide.placeholders):
        ph._element.getparent().remove(ph._element)
    slide.background.fill.solid()
    slide.background.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    slide.notes_slide.notes_text_frame.text = notes
    return slide


def text(slide, x, y, w, h, paras, size=15, anchor=MSO_ANCHOR.TOP, align=PP_ALIGN.LEFT):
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
            r.text, r.font.name, r.font.size, r.font.bold = t, "Arial", Pt(size), bold
            r.font.color.rgb = BLACK
    return tb


def box(slide, x, y, w, h):
    shp = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.background()
    shp.line.color.rgb = BLACK
    shp.line.width = Pt(1)
    shp.shadow.inherit = False


def title(slide, t, sub=None):
    text(slide, 0.5, 0.35, 9.0, 0.6, [(t, True)], size=28, anchor=MSO_ANCHOR.MIDDLE)
    if sub:
        text(slide, 0.5, 1.05, 9.0, 0.4, [sub], size=15)


def table(slide, rows, col_w, x, y, row_h=0.4, size=13, bold_col=None):
    tbl = slide.shapes.add_table(len(rows), len(col_w), Inches(x), Inches(y),
                                 Inches(sum(col_w)), Inches(row_h * len(rows))).table
    tbl.first_row = tbl.horz_banding = False
    for j, w in enumerate(col_w):
        tbl.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.background()
            cell.margin_left = cell.margin_right = Inches(0.1)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.text_frame.text = ""
            r = cell.text_frame.paragraphs[0].add_run()
            r.text, r.font.name, r.font.size = val, "Arial", Pt(size)
            r.font.bold = i == 0 or j == 0 or j == bold_col
            r.font.color.rgb = BLACK
            tcPr = cell._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                ln = etree.SubElement(tcPr, qn(side), w="12700", cap="flat", cmpd="sng")
                etree.SubElement(etree.SubElement(ln, qn("a:solidFill")), qn("a:srgbClr"), val="000000")
            for nf in tcPr.findall(qn("a:noFill")):
                tcPr.remove(nf)
                tcPr.append(nf)


def rng(k, col, fmt="{:.1f}", floor=None):
    v = avg[k][avg[k]["lambda"] > 0][col]
    lo, hi = v.min(), v.max()
    lo_s = f"below {fmt.format(floor)}" if floor is not None and lo < floor else fmt.format(lo)
    hi_s = fmt.format(hi)
    if lo_s == hi_s:
        return lo_s
    return f"{hi_s} → {lo_s}" if floor is not None else f"{lo_s}–{hi_s}"


# ---------------- slide 1: the sweep table ----------------
sl = new_slide(
    "We tried letting the edit be bigger by lowering the reconstruction weight (how much training is punished "
    "for changing the CSI) from 1 to 0.1 and 0.01. Everything else is identical to the earlier runs.\n\n"
    "Numbers are averaged over the 3 room setups, across the privacy strengths lambda > 0. Movement kept goes "
    "from the smallest lambda to the largest. A negative movement score means the edit adds more fake motion "
    "(noise) than real motion it keeps.\n\n"
    "Takeaway: a bigger edit does not hide height. It only adds noise that destroys the movement. The new "
    "attacker stays at about 2.7 cm, the same as raw CSI, in every setting, even though the model's own "
    "training adversary is fooled (4-6 cm).")
title(sl, "Letting the edit be bigger does not hide height",
      "Edit model (C) with 3 reconstruction weights. Lower weight = bigger edit allowed.")
rows = [["Reconstruction weight", "Distortion", "Movement kept", "New attacker", "Own adversary"]]
for k in ("C1", "C0.1", "C0.01"):
    rows.append([k[1:], rng(k, "recon_mse", "{:.3f}") if k == "C1" else rng(k, "recon_mse", "{:.2f}"),
                 rng(k, "dynamic_r2", "{:.0f}%", floor=0), rng(k, "best_csi_mae") + " cm",
                 rng(k, "adversary_mae") + " cm"])
table(sl, rows, [2.3, 1.5, 1.9, 1.65, 1.65], 0.5, 1.6, bold_col=3)
text(sl, 0.5, 3.3, 9.0, 0.3, [f"Raw CSI: new attacker gets {RAW:.1f} cm. Fully hidden (mean-height guess): 8 cm. "
                              "Movement kept goes from smallest to largest λ."], size=12)
text(sl, 0.5, 3.8, 9.0, 1.4, [
    [("A bigger edit only adds noise: ", True), ("movement drops (below 0% means more fake motion than real).", False)],
    [("Height still leaks: ", True), ("the new attacker stays at about 2.7 cm in every setting.", False)],
    [("Only the training adversary is fooled ", True), ("(4–6 cm), never a new attacker.", False)],
], size=15)

# ---------------- slide 2: chart of height error for everything ----------------
sl = new_slide(
    "Height error of a NEW attacker (trained from scratch on the released CSI) for every model we have tried, "
    "at every privacy strength lambda, averaged over the 3 room setups. Higher is more private.\n\n"
    "The grey line is raw CSI with no obfuscation (2.7 cm); the dashed black line is the mean-height guess "
    "(8 cm, fully hidden). Every version of the edit model sits on the raw line. The old models A and B sit "
    "about 1 cm higher, but they do that by throwing away all movement. Nothing gets close to 8 cm.")
title(sl, "No model gets close to hiding height",
      "Height error of a new attacker, averaged over 3 room setups. Higher = more private.")
cd = CategoryChartData()
cd.categories = [f"{l:g}" for l in lambdas]
for k, (_, label, _) in RUNS.items():
    cd.add_series(label, [round(float(v), 2) for v in avg[k]["best_csi_mae"]])
cd.add_series("Raw CSI", [round(RAW, 2)] * len(lambdas))
cd.add_series("Fully hidden (mean guess)", [8.0] * len(lambdas))
ch = sl.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.5), Inches(9.0), Inches(3.9), cd).chart
ch.has_title = False
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.RIGHT
ch.legend.include_in_layout = False
ch.legend.font.size, ch.legend.font.name = Pt(11), "Arial"
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 9, 1
va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
for ax, t in ((va, "Height error (cm)"), (ca, "Privacy strength λ")):
    ax.tick_labels.font.size, ax.tick_labels.font.name = Pt(11), "Arial"
    ax.has_title = True
    ax.axis_title.text_frame.text = t
    ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
    ax.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
for i, ser in enumerate(ch.plots[0].series):
    ser.smooth = False
    ln = ser.format.line
    if i < len(RUNS):
        color = list(RUNS.values())[i][2]
        ln.color.rgb, ln.width = color, Pt(2 if i >= 2 else 1.5)
        if i < 2:
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH
        ser.marker.style, ser.marker.size = XL_MARKER_STYLE.CIRCLE, 6
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = color
    else:
        ln.color.rgb = GRAY if i == len(RUNS) else BLACK
        ln.width = Pt(1.5 if i == len(RUNS) else 1)
        if i > len(RUNS):
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH
        ser.marker.style = XL_MARKER_STYLE.NONE

# ---------------- slide 3: picture ----------------
sl = new_slide(
    "One test window from room setup MC1_04 at lambda = 0.5. Top row: the movement in the window (each "
    "subcarrier's time-average removed), across 25 packets and 241 subcarriers. Bottom row: one subcarrier over "
    "the 25 packets, compared with raw (grey).\n\n"
    "The old model (B) outputs an almost flat window: no movement, because it rebuilds everything from 64 "
    "numbers. The edit model with weight 1 is almost identical to raw, which is why movement is kept but height "
    "leaks too. With weight 0.1 the edit becomes noise on top of the real signal: the movement is still there "
    "but noisier, and height still leaks.")
title(sl, "What the released CSI looks like")
pic = sl.shapes.add_picture(picture, Inches(0.5), Inches(1.05), width=Inches(9.0))
if pic.height > Inches(4.0):
    ratio = Inches(4.0) / pic.height
    pic.height, pic.width = Inches(4.0), int(pic.width * ratio)
    pic.left = int((prs.slide_width - pic.width) / 2)
text(sl, 0.5, 5.15, 9.0, 0.3, ["Old model: flat, no movement · Weight 1: same as raw · Weight 0.1: raw plus noise (the noise pushes its score to 0%)"],
     size=12)

# ---------------- slide 4: what we learned + next ----------------
sl = new_slide(
    "Summary of everything so far. In every model we trained (A, B, and the edit model at three weights), the "
    "gradient-reversal adversary used during training ends up fooled, but a new attacker trained from scratch "
    "on the released CSI still predicts height about as well as on raw CSI. So the adversarial training is "
    "teaching the encoder to fool one specific network, not to remove the height information.\n\n"
    "Next steps: (1) the training-free baseline from our earlier next-steps slide: blur each window's average "
    "signal shape across subcarriers (where height lives) and keep the movement; score it with the same "
    "attackers. In our separate 2-second-window activity pipeline (README), a similar step called "
    "static_coarse cut height information to roughly the mean-guess level, so this is promising. (2) Make the "
    "adversary harder to fool: several adversaries, or re-start the adversary from scratch during training. "
    "(3) Test on people the attacker has never seen (leave-one-person-out).")
title(sl, "What we've learned so far")
cards = [
    ("Old models", "Hide about 1 cm of height, but throw away all movement."),
    ("Edit model", "Keeps movement, but height leaks as much as from raw CSI."),
    ("Every model", "Fools its own training adversary, never a new attacker."),
]
for k, (h, body) in enumerate(cards):
    x = 0.5 + k * 3.1
    box(sl, x, 1.2, 2.8, 1.55)
    text(sl, x + 0.2, 1.35, 2.4, 0.35, [(h, True)], size=16)
    text(sl, x + 0.2, 1.8, 2.4, 0.85, [body], size=13)
box(sl, 0.5, 3.0, 9.0, 2.2)
text(sl, 0.7, 3.12, 8.6, 2.0, [
    [("Next steps", True)],
    [("1. Training-free baseline: ", True),
     ("blur each window's average signal shape (where height is), keep the movement, same attackers.", False)],
    [("2. A harder-to-fool adversary: ", True), ("several adversaries, or restart it during training.", False)],
    [("3. New people: ", True), ("test on people the attacker has never seen.", False)],
], size=14)

# ---------------- order: new slides before the last original slide ----------------
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
question = ids[-5]
sldIdLst.remove(question)
sldIdLst.append(question)
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
