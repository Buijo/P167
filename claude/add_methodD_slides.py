"""Adds the Method D (training-free static blur) evidence slides before 'Question!', in the deck's style.
All numbers are read from height_attacker_comparison/static_blur and results_height_blur."""
import sys, glob, json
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

deck, out = sys.argv[1], sys.argv[2]
D = Path("height_attacker_comparison/static_blur")
BLACK, GRAY = RGBColor(0, 0, 0), RGBColor(0x59, 0x59, 0x59)
BLUE, ORANGE = RGBColor(0x1F, 0x77, 0xB4), RGBColor(0xFF, 0x7F, 0x0E)

# ---------------- numbers ----------------
att = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "attacks_*.csv"))], ignore_index=True)
for c in ("mae", "ci_lo", "ci_hi"):
    att[c] *= 100
seen, lopo = att[att.protocol == "seen"], att[att.protocol == "lopo"]
best = seen.loc[seen.groupby(["config", "method"]).mae.idxmin()]
best_mean = best.groupby("method").mae.mean()
best_lo, best_hi = best.groupby("method").ci_lo.mean(), best.groupby("method").ci_hi.mean()
matched = (seen[seen.attacker.isin(["ridge_meanstd", "cnn_seed43"])]
           .groupby(["config", "method"]).mae.min().groupby("method").mean())
ident = (seen[seen.attacker.str.startswith("identity")]
         .groupby(["config", "method"]).id_acc.max().groupby("method").mean())
meth = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "methods_*.csv"))]).groupby("method").mean(numeric_only=True)
cross = pd.read_csv(D / "cross_setup.csv")
cross["mae"] *= 100
cross_best = cross.groupby(["test_config", "method"]).mae.min().groupby("method").mean()
cross_med = cross.groupby(["test_config", "method"]).mae.median().groupby("method").mean()
cross_id = cross.groupby(["test_config", "method"]).id_acc.max().groupby("method").max()
abc = pd.read_csv(D / "vs_ABC.csv").set_index("model")
d2 = {r["method"]: r for r in json.load(open("results_height_blur/results.json"))["results"]}

ORDER = ["raw", "blur_4", "blur_8", "blur_16", "blur_30", "blur_60", "blur_120", "blur_241", "remove_static", "static_only"]
NICE = {"raw": "Raw", "blur_30": "Blur 30", "blur_241": "Blur 241", "remove_static": "Remove static",
        "static_only": "Static only (control)"}
f1 = lambda v: f"{v:.1f}"
pct = lambda v: f"{v * 100:.0f}%"

prs = Presentation(deck)
layout = next(l for l in prs.slide_layouts if l.name == "DEFAULT")
n_before = len(prs.slides)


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


def arrow(slide, x, y):
    shp = slide.shapes.add_shape(33, Inches(x), Inches(y), Inches(0.35), Inches(0.3))  # right arrow
    shp.fill.solid()
    shp.fill.fore_color.rgb = BLACK
    shp.line.fill.background()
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


# ---------------- 1: what Method D is ----------------
sl = new_slide(
    "Method D needs no training. Each window is 25 packets x 241 subcarriers. We split it into two parts: the "
    "static part (each subcarrier's average over the 25 packets, i.e. the window's average signal shape across "
    "frequency) and the movement part (what is left after removing that average). Body size and height mostly "
    "change the static shape, while activities show up as movement.\n\n"
    "We blur only the static part: we average it over bands of k neighbouring subcarriers, so fine detail in the "
    "shape is lost, then add the movement back untouched. k = 4 is a light blur and k = 241 flattens the shape to a "
    "single number. 'Remove static' deletes the static part entirely.\n\n"
    "Control: 'static only' keeps the static part and deletes all movement. If height lived only in the static "
    "shape, blurring should hide it, and 'static only' should leak as much as raw.")
title(sl, "Method D: blur the shape, keep the movement",
      "No training. The same release rule is applied to every window.")
steps = [("1. Split", "Static = each subcarrier's average over the window. Movement = the rest."),
         ("2. Blur static", "Average the static shape over bands of k subcarriers (k = 4 … 241)."),
         ("3. Add back", "Released CSI = blurred static + untouched movement.")]
for k, (h, body) in enumerate(steps):
    x = 0.5 + k * 3.15
    box(sl, x, 1.6, 2.75, 1.7)
    text(sl, x + 0.2, 1.75, 2.35, 0.35, [(h, True)], size=16)
    text(sl, x + 0.2, 2.2, 2.35, 1.0, [body], size=13)
    if k < 2:
        arrow(sl, x + 2.77, 2.3)
text(sl, 0.5, 3.6, 9.0, 1.7, [
    [("Why it might work: ", True), ("body size changes the signal's average shape across frequency; activity shows up as movement.", False)],
    [("Movement is kept exactly, ", True), ("so activity sensing loses nothing (100% movement kept).", False)],
    [("Controls: ", True), ("'remove static' deletes the static part entirely; 'static only' deletes the movement.", False)],
], size=14)

# ---------------- 2: how we tested ----------------
sl = new_slide(
    "Because this kind of method has not been proven in papers, we tested it much more thoroughly than A, B and C.\n\n"
    "Attackers: 9 per method, all trained from scratch on the released CSI. Ridge regression on mean/std features "
    "(same as before), a CNN with 3 different seeds (same CNN as before), Ridge on richer features (also the "
    "frame-to-frame change and range), boosted trees, k-nearest neighbours, and two 'identity' attackers that first "
    "recognise WHO it is and then output that person's height.\n\n"
    "Uncertainty: 95% confidence intervals from a block bootstrap (1000 resamples, blocks of 10 windows, so "
    "neighbouring windows are not treated as independent).\n\n"
    "Four test settings. (1) Same recording: the chronological 60/20/20 split we used for A/B/C. (2) New person: "
    "leave one person out. (3) New recording: train on two room setups, test on the third, with the same 5 people. "
    "(4) A second dataset (MC1-05/06, 7 people) where we also measure presence detection, i.e. whether the "
    "released CSI is still useful.")
title(sl, "How we tested it: 9 attackers, 4 settings",
      "Everything runs on all 3 room setups, with 95% confidence intervals.")
box(sl, 0.5, 1.6, 4.3, 3.6)
text(sl, 0.7, 1.72, 3.9, 3.4, [
    [("Attackers (trained fresh)", True)],
    "Ridge on mean/std (as for A/B/C)",
    "CNN × 3 seeds (as for A/B/C)",
    "Ridge on rich features",
    "Boosted trees · k-nearest neighbours",
    "2 identity attackers: recognise who, output their height",
], size=13)
box(sl, 5.2, 1.6, 4.3, 3.6)
text(sl, 5.4, 1.72, 3.9, 3.4, [
    [("Test settings", True)],
    [("Same recording: ", True), ("split in time (as for A/B/C)", False)],
    [("New person: ", True), ("leave one person out", False)],
    [("New recording: ", True), ("train on 2 room setups, test on the 3rd", False)],
    [("Second dataset: ", True), ("7 people, plus presence detection", False)],
], size=13)

# ---------------- 3: dose-response chart ----------------
sl = new_slide(
    "Same-recording setting, averaged over the 3 room setups. Blue: the best of all 9 attackers for each method "
    "(the honest worst case). Orange: the best of the same two attackers we used for A/B/C (Ridge mean/std and "
    "CNN seed 43). Higher means more private; 8 cm means fully hidden (guessing the average height).\n\n"
    f"More blur hides a little more height, but slowly. The best attacker goes from {f1(best_mean['raw'])} cm on raw "
    f"to {f1(best_mean['blur_241'])} cm with full blur and {f1(best_mean['remove_static'])} cm with the static part "
    f"removed. Against A/B/C's attackers the gain looks bigger ({f1(matched['raw'])} -> {f1(matched['blur_241'])} cm), "
    "which shows why we need the stronger attackers.\n\n"
    f"The control 'static only' (no movement at all) still gives {f1(best_mean['static_only'])} cm, about the same as raw. "
    "So the static part does carry height, but so does the movement part: removing the static part entirely still "
    "leaves height recoverable. Movement kept is 100% for every blur.")
title(sl, "More blur hides a bit more, never all of it",
      "Same-recording test, 3 room setups averaged. Higher = more private.")
cd = CategoryChartData()
cd.categories = ["raw", "4", "8", "16", "30", "60", "120", "241", "remove", "static only"]
cd.add_series("Best of 9 attackers", [round(float(best_mean[m]), 2) for m in ORDER])
cd.add_series("Same attackers as A/B/C", [round(float(matched[m]), 2) for m in ORDER])
cd.add_series("Fully hidden (mean guess)", [8.0] * len(ORDER))
ch = sl.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.5), Inches(1.5), Inches(9.0), Inches(3.9), cd).chart
ch.has_title = False
ch.has_legend = True
ch.legend.position = XL_LEGEND_POSITION.RIGHT
ch.legend.include_in_layout = False
ch.legend.font.size, ch.legend.font.name = Pt(11), "Arial"
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 0, 9, 1
va.major_gridlines.format.line.color.rgb = RGBColor(0xD9, 0xD9, 0xD9)
for ax, t in ((va, "Height error (cm)"), (ca, "Blur width k (subcarriers)")):
    ax.tick_labels.font.size, ax.tick_labels.font.name = Pt(11), "Arial"
    ax.has_title = True
    ax.axis_title.text_frame.text = t
    ax.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(11)
    ax.axis_title.text_frame.paragraphs[0].runs[0].font.bold = False
for i, ser in enumerate(ch.plots[0].series):
    ser.smooth = False
    ln = ser.format.line
    if i < 2:
        color = (BLUE, ORANGE)[i]
        ln.color.rgb, ln.width = color, Pt(2)
        if i == 1:
            ln.dash_style = MSO_LINE_DASH_STYLE.DASH
        ser.marker.style, ser.marker.size = XL_MARKER_STYLE.CIRCLE, 6
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = color
        ser.marker.format.line.color.rgb = color
    else:
        ln.color.rgb, ln.width = BLACK, Pt(1)
        ln.dash_style = MSO_LINE_DASH_STYLE.DASH
        ser.marker.style = XL_MARKER_STYLE.NONE

# ---------------- 4: per-room picture with CIs ----------------
sl = new_slide(
    "The same curves for each room setup separately. The blue band is the 95% bootstrap confidence interval of the "
    "best attacker; the grey line is raw CSI with the best attacker.\n\n"
    "The pattern is the same in all three rooms: light blurs (4-16) change nothing, and heavy blurs (120, 241, "
    "remove static) add some error. For the heavy blurs the blue band sits above the raw line in every room, so the "
    "gain is real, but it is small: about +0.5 cm in MC1_01B and about +1 cm in MC1_03 and MC1_04 (blur 241 in "
    "MC1_01B is the exception: its band still touches the raw line). No room comes near the 8 cm line.")
title(sl, "Same pattern in every room")
pic = sl.shapes.add_picture(str(D / "dose_response.png"), Inches(0.5), Inches(1.2), width=Inches(9.0))
text(sl, 0.5, 1.2 + pic.height / 914400 + 0.2, 9.0, 0.6, [
    "Blue band: 95% confidence interval (block bootstrap). Grey line: raw CSI. Dashed line: fully hidden (8 cm).",
    [("Heavy blur gives a real but small gain: about +0.5 cm in MC1_01B and +1 cm in MC1_03 and MC1_04.", True)],
], size=12)

# ---------------- 5: vs A/B/C ----------------
sl = new_slide(
    "Fair comparison: every model scored with exactly the same two attackers (Ridge mean/std and CNN seed 43), "
    "averaged over the 3 room setups. For A, B and C this is the average over the privacy strengths lambda; D has no "
    "lambda.\n\n"
    "Against these attackers, Method D is the best trade-off we have: it hides more height than every trained "
    "model AND keeps all of the movement, with no training at all. A and B hid about 1 cm but destroyed the "
    "movement; C kept the movement but hid nothing.\n\n"
    "But the next slide shows that stronger attackers close most of this gap, so this table alone overstates D.")
title(sl, "D is the best trade-off so far",
      "Scored with A/B/C's two attackers, 3 room setups averaged. Raw CSI: "
      f"{f1(matched['raw'])} cm.")
rows = [["Model", "Height error", "Movement kept", "Training"]]
for label, key in [("A (old): adversary on Z", "A (old)"), ("B (old): adversary on output", "B (old)"),
                   ("C: original + edit", "C, weight 1"), ("D: blur 30", "D: blur 30 (no training)"),
                   ("D: blur 241", "D: blur 241 (no training)"), ("D: remove static", "D: remove static (no training)")]:
    rows.append([label, f1(abc.loc[key, "height_cm"]) + " cm", pct(abc.loc[key, "movement_kept"]),
                 "none" if key.startswith("D") else "yes"])
table(sl, rows, [3.4, 1.9, 1.9, 1.8], 0.5, 1.6, row_h=0.42, bold_col=1)
text(sl, 0.5, 4.75, 9.0, 0.5, [[("Fully hidden would be 8 cm. ", True),
                               ("D adds about 1–2 cm of error with no loss of movement.", False)]], size=14)

# ---------------- 6: identity ----------------
sl = new_slide(
    "The strongest attackers are the identity attackers: they learn to recognise which of the 5 people it is "
    "(chance = 20%), then output that person's height. In the same-recording test they recognise the person "
    "50-70% of the time, whatever we do to the static shape.\n\n"
    "Most telling: 'remove static', which keeps ONLY the movement, still lets them recognise the person "
    f"{pct(ident['remove_static'])} of the time on average. So the movement itself carries a personal fingerprint: "
    "how a person moves, or the recording's own noise. Blurring the static shape cannot remove that.\n\n"
    f"Best-attacker height error: raw {f1(best_mean['raw'])}, blur 241 {f1(best_mean['blur_241'])}, remove static "
    f"{f1(best_mean['remove_static'])} cm. Confidence intervals are averages of the per-room 95% intervals.")
title(sl, "Movement alone still identifies the person",
      "Same recording, best of 9 attackers, 3 rooms averaged. Chance = 20%.")
rows = [["Released CSI", "Height error (95% CI)", "Person recognised", "Movement kept"]]
for m in ["raw", "blur_30", "blur_241", "remove_static", "static_only"]:
    rows.append([NICE[m], f"{f1(best_mean[m])} cm ({f1(best_lo[m])}–{f1(best_hi[m])})", pct(ident[m]),
                 pct(meth.loc[m, "dynamic_r2"])])
table(sl, rows, [2.6, 2.5, 2.1, 1.8], 0.5, 1.6, row_h=0.42, bold_col=2)
text(sl, 0.5, 4.3, 9.0, 1.0, [
    [("Movement alone ", True), ("still identifies the person 3× more often than chance.", False)],
    [("No movement at all ", True), ("(static only) leaks height as much as raw. Height is in both parts.", False)],
], size=14)

# ---------------- 7: cross-setup ----------------
sl = new_slide(
    "This is the most important finding of this round. In our dataset every person has exactly ONE recording per "
    "room setup. In the same-recording test the attacker trains on the first 60% of that recording and tests on "
    "the last 20%, so it can win by recognising the recording itself (the room, the antenna placement, that day's "
    "noise) rather than anything about the body.\n\n"
    "To check this we trained the attackers on two room setups and tested them on the third: the same 5 people, "
    "but recordings the attacker has never seen. Then raw CSI only gives "
    f"{f1(cross_best['raw'])} cm with the best of 7 attackers ({f1(cross_med['raw'])} cm for a typical attacker), "
    f"close to the 8 cm guess, and the person is recognised at most {pct(cross_id['raw'])} of the time (chance 20%).\n\n"
    "So most of the 2.5 cm 'height leak' we have been fighting with A, B, C and D is really a recording fingerprint. "
    "The best-of-7 numbers are slightly optimistic, because picking the luckiest of 7 attackers near the guess level "
    "pulls the number down by chance. Blurring brings both numbers closer to the guess level, but the effect is "
    "small and noisy with only 3 test rooms. One surprise: 'static only' is recognised most often across recordings "
    "(44% in MC1_01B), so the static shape carries a fingerprint that survives a change of room setup.")
title(sl, "Key finding: we were measuring the recording",
      "Train on 2 room setups, test on the 3rd: same people, a recording never seen.")
rows = [["Released CSI", "Best of 7 attackers", "Typical attacker", "Person recognised (max)"]]
for m in ["raw", "blur_30", "blur_241", "remove_static", "static_only"]:
    rows.append([NICE[m], f1(cross_best[m]) + " cm", f1(cross_med[m]) + " cm", pct(cross_id[m])])
table(sl, rows, [2.6, 2.1, 2.0, 2.3], 0.5, 1.6, row_h=0.4, bold_col=1)
text(sl, 0.5, 4.2, 9.0, 1.1, [
    [("Same recording: 2.5 cm and 70% recognised. New recording: ", True),
     (f"{f1(cross_best['raw'])} cm and {pct(cross_id['raw'])}.", False)],
    [("Fully hidden = 8 cm, chance = 20%. ", True),
     ("Our main test has been measuring the recording, not the body.", False)],
], size=14)

# ---------------- 8: LOPO ----------------
lo = lopo.groupby(["method", "config"]).mae.min().unstack()
sl = new_slide(
    "Leave one person out: the attacker never sees the test person at all. With only 4 training people (heights "
    "1.58-1.88 m) no attacker can learn a height rule, even from raw CSI. For reference, always guessing the "
    "average of the other 4 people gives 10 cm.\n\n"
    "Raw CSI gives 9-20 cm, i.e. no better (and in MC1_01B much worse) than that guess. Blurred CSI gives about "
    "10 cm, the guess level. Blurring does make the attacker less wildly wrong in MC1_01B, but since raw CSI "
    "already reveals nothing here, this test cannot show that D helps.\n\n"
    "Takeaway: with 5 people, height of a new person is not recoverable either way. To measure that properly we "
    "need many more people.")
title(sl, "New people: height can't be learned at all",
      "Leave one person out, best of 3 attackers. Guessing the others' average: 10 cm.")
rows = [["Released CSI", "MC1_01B", "MC1_03", "MC1_04"]]
for m in ["raw", "blur_30", "blur_241", "remove_static"]:
    rows.append([NICE[m]] + [f1(lo.loc[m, c]) + " cm" for c in ["MC1_01B", "MC1_03", "MC1_04"]])
table(sl, rows, [2.7, 2.1, 2.1, 2.1], 0.5, 1.6, row_h=0.42)
text(sl, 0.5, 3.95, 9.0, 1.2, [
    [("Raw CSI is already at or above the guess level, ", True), ("so there is nothing for D to hide here.", False)],
    [("With 5 people, ", True), ("a new person's height cannot be learned. We need more people to test this.", False)],
], size=14)

# ---------------- 9: dataset 2 ----------------
sl = new_slide(
    "Second dataset (MC1-05/06): 7 people, 2-second windows, 60 subcarrier groups, run through our separate "
    "height_privacy.py pipeline. The same blur idea is called static_coarse there: k is the number of neighbouring "
    "groups averaged (60 = the whole shape flattened), and static removal deletes the static part.\n\n"
    "Utility: presence detection (is someone in the room?) is measured as balanced accuracy. It goes UP with the "
    "blur, from 0.85 to 0.93-0.97, because the empty room's own static shape no longer distracts the detector. The "
    "one cost is people sitting still ('seated'), which is detected less often (0.95 -> 0.68 with k = 60), because "
    "a still person shows almost no movement and the static part is what gave them away.\n\n"
    "Privacy: for people the attacker has seen, height error goes from 2.4 cm to about 5.5 cm (guess 7.1 cm). For "
    "new people it is already at the guess level on raw (7.6 vs 8.3 cm) and stays there (8.0 cm).")
title(sl, "Second dataset: better presence, less leak",
      "MC1-05/06, 7 people. The same blur idea (static_coarse); k = groups averaged.")
rows = [["Released CSI", "Presence (bal. acc.)", "Seated detected", "Height, seen", "Height, new people"]]
for key, label in [("none", "Raw"), ("static_coarse:4", "Blur 4"), ("static_coarse:60", "Blur 60 (all)"),
                   ("static_removal", "Remove static")]:
    r = d2[key]
    rows.append([label, f"{r['presence_bal_acc']:.2f}", f"{r['occupied_recall_by_activity']['seated']:.2f}",
                 f1(r["height_seen_best_cm"]) + " cm", f1(r["height_unseen_best_cm"]) + " cm"])
table(sl, rows, [2.0, 2.0, 1.7, 1.55, 1.75], 0.5, 1.6, row_h=0.42)
text(sl, 0.5, 3.95, 9.0, 1.3, [
    "Fully hidden: 7.1 cm for seen people, 8.3 cm for new people.",
    [("Presence goes up ", True), ("(0.85 → 0.93–0.97). The cost is people sitting still.", False)],
    [("Height for seen people: ", True), ("2.4 → about 5.5 cm. Better than A, B or C, but still not fully hidden.", False)],
], size=14)

# ---------------- 10: verdict ----------------
sl = new_slide(
    "Verdict. Does Method D improve on our model? Partly.\n\n"
    "What it does better: it is the best privacy/utility trade-off we have found. It hides more height than A, B "
    "or C against the same attackers, keeps 100% of the movement, needs no training, and on the second dataset "
    "presence detection even improves.\n\n"
    "What it does not do: against the strongest attackers on the same recording it only moves height error from "
    "2.5 to about 3.2-3.5 cm (8 cm = hidden), a real but small gain. Movement alone still identifies "
    "the person.\n\n"
    "The bigger lesson: our test setup has a flaw. Each person has only one recording per room, so the "
    "same-recording test rewards recognising the recording. Across recordings even raw CSI is close to the guess "
    "level. Before building more models we should fix the test.\n\n"
    "Next steps: (1) make the cross-recording test our main test; (2) get more recordings per person and more "
    "people (if possible), so that 'hiding height' can actually be measured; (3) use D (blur 30-60) as the "
    "baseline every trained model must beat; (4) if we keep the same-recording test, add something that also "
    "breaks the recording fingerprint in the movement, e.g. small random per-window gain/phase changes.")
title(sl, "Is Method D an improvement? Partly")
cards = [
    ("Better", "Best trade-off so far: more height hidden than A/B/C, 100% movement, no training."),
    ("Not enough", "Strong attackers: 2.5 → 3.2–3.5 cm (8 = hidden). Movement alone still identifies people."),
    ("Bigger lesson", "One recording per person: our main test mostly measures the recording."),
]
for k, (h, body) in enumerate(cards):
    x = 0.5 + k * 3.1
    box(sl, x, 1.2, 2.8, 1.65)
    text(sl, x + 0.2, 1.35, 2.4, 0.35, [(h, True)], size=16)
    text(sl, x + 0.2, 1.8, 2.4, 1.0, [body], size=13)
box(sl, 0.5, 3.1, 9.0, 2.15)
text(sl, 0.7, 3.22, 8.6, 1.95, [
    [("Next steps", True)],
    [("1. Fix the test: ", True), ("make 'train on 2 rooms, test on the 3rd' our main test.", False)],
    [("2. More data: ", True), ("more recordings per person, and more people if we can.", False)],
    [("3. D as the baseline: ", True), ("every trained model must beat blur 30–60.", False)],
    [("4. Break the fingerprint: ", True), ("small random changes per window, on top of D.", False)],
], size=14)

# ---------------- order: new slides before 'Question!' ----------------
sldIdLst = prs.slides._sldIdLst
ids = list(sldIdLst)
n_new = len(prs.slides) - n_before
question = ids[-(n_new + 1)]
sldIdLst.remove(question)
sldIdLst.append(question)
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
for m in ORDER:
    print(m, round(best_mean[m], 2), round(matched[m], 2), round(ident.get(m, float('nan')), 2))
print(cross_best.round(1).to_dict(), cross_med.round(1).to_dict(), cross_id.round(2).to_dict())
