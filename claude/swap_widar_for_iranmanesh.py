"""Replaces Widar3.0 with Iranmanesh et al. (IEEE Access 2026) on the two literature slides.
Run from the project folder: python claude/swap_widar_for_iranmanesh.py P167_10.28.pptx out.pptx"""
import sys
from pptx import Presentation

deck, out = sys.argv[1], sys.argv[2]
prs = Presentation(deck)


def slide_titled(t):
    return next(s for s in prs.slides
                if any(sh.has_text_frame and sh.text_frame.text.strip() == t for sh in s.shapes))


def set_cell(cell, value):
    run = cell.text_frame.paragraphs[0].runs[0]
    run.text = value
    for extra in cell.text_frame.paragraphs[0].runs[1:]:
        extra.text = ""


def replace_runs(text_frame, pairs):
    n = 0
    for p in text_frame.paragraphs:
        for r in p.runs:
            for a, b in pairs:
                if a in r.text:
                    r.text, n = r.text.replace(a, b), n + 1
    return n


# ---- slide: Related work for Method D ----
sl = slide_titled("Related work for Method D")
tbl = next(sh.table for sh in sl.shapes if sh.has_table)
row = next(r for r in tbl.rows if r.cells[0].text_frame.text.startswith("Widar3.0"))
for cell, value in zip(row.cells, ["Iranmanesh et al. 2026 (IEEE Access)",
                                   "CSI = static + posture + noise; subtracting the mean removes static",
                                   "Same split as D; random splits hide shortcuts"]):
    set_cell(cell, value)
n = replace_runs(sl.notes_slide.notes_text_frame, [(
    "Widar3.0 (Zheng et al., MobiSys 2019): body-coordinate velocity profiles, a motion-only feature that works "
    "across people and rooms. Related in spirit to D's 'keep only the movement', but built for recognition, not "
    "privacy.",
    "Iranmanesh, Ayub, Sharifi Sani, Khanmohammadi, Raad, 'Analytical Study on Raw CSI for Posture-Based Wi-Fi "
    "Sensing', IEEE Access 14 (2026). Not a privacy paper. Its Proposition 3 models CSI as a position-dependent "
    "static part plus a posture part plus noise, and shows that subtracting the mean removes the static part: the "
    "same split Method D uses. It finds that random 10-fold splits let classifiers use position shortcuts (98%), "
    "while holding out a whole position shows the static-removed features generalise better (96% vs 94%), which "
    "matches our recording-fingerprint lesson. Its Theorem 1 shows per-subcarrier normalisation removes mean "
    "differences entirely, which suggests a stronger D variant. Limits: one subject, two postures, an anechoic "
    "chamber; it says nothing about height or identity.")])
assert n == 1, "notes paragraph not found"

# ---- slide: What the literature means for Method D ----
sl = slide_titled("What the literature means for Method D")
n = 0
for sh in sl.shapes:
    if sh.has_text_frame:
        n += replace_runs(sh.text_frame, [(
            "Static removal and motion-only features are standard, but used to improve sensing, not for privacy.",
            "Static/dynamic splits and static removal are standard (e.g. Iranmanesh et al. 2026), used to improve "
            "sensing, not privacy.")])
n += replace_runs(sl.notes_slide.notes_text_frame, [
    ("Static or background removal is a standard preprocessing step in WiFi sensing, and motion-only features such "
     "as Widar3.0's velocity profiles are well established.",
     "Static or background removal is a standard preprocessing step in WiFi sensing, and Iranmanesh et al. (IEEE "
     "Access 2026) formalise the same static + dynamic split that D uses."),
    ("Both are used to make sensing work better across people and rooms, not for privacy.",
     "It is used to make sensing work better across positions and rooms, not for privacy.")])
assert n == 3, n
prs.save(out)
print("saved", out)
