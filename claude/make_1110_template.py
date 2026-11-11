"""Builds the empty template for the 11/10 progress deck: the paper's findings (the paper's method is Method D)
-> changing the training -> results. Titles and placeholder boxes only, no content.
Reuses the cover slide of the previous deck so the style matches.
Run from the project folder:
  python claude/make_1110_template.py P167_10.28.pptx P167_11.10.pptx [docs/Recap_MethodC_Slide.pptx docs/Training_Change_Slide.pptx docs/Next_Steps_Slide.pptx]"""
import sys
from pathlib import Path
from pptx import Presentation
from pptx.opc.packuri import PackURI
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_helpers import new_slide, text, title, box, arrow, card

src, out = sys.argv[1], sys.argv[2]
prs = Presentation(src)

# ---- keep only the cover slide and the Method C results table (old slide 8), and update the date ----
lst = prs.slides._sldIdLst
C_RESULTS_TITLE = "Results: old models vs the new edit model"
keep = {0} | {i for i, s in enumerate(prs.slides)
              if any(sh.has_text_frame and sh.text_frame.text.strip() == C_RESULTS_TITLE for sh in s.shapes)}
assert len(keep) == 2, "Method C results slide not found"
for i, sld_id in reversed(list(enumerate(lst))):
    if i not in keep:
        prs.part.drop_rel(sld_id.rId)
        lst.remove(sld_id)
# python-pptx names new slides slide<N+1>.xml, so renumber the kept ones to avoid a clash with old slide8.xml
for n, sl in enumerate(prs.slides, 1):
    sl.part.partname = PackURI(f"/ppt/slides/slide{n}.xml")
# ---- turn the Method C results slide into the recap (slide 2) ----
rec = prs.slides[1]
retext = {C_RESULTS_TITLE: "Recap: Method C, the edit model",
          "Same data, encoder": "Method C: released CSI = original + a small edit, so movement passes through."}
for sh in rec.shapes:
    if not sh.has_text_frame:
        continue
    for key, new in retext.items():
        if sh.text_frame.text.strip().startswith(key):
            runs = [r for p in sh.text_frame.paragraphs for r in p.runs]
            runs[0].text = new
            for r in runs[1:]:
                r.text = ""
assert sum(sh.has_text_frame and sh.text_frame.text.strip() in
           (v for v in retext.values()) for sh in rec.shapes) == 2, "recap title/subtitle not replaced"
# more specific "Why:" line (what the edit is and why it stays tiny)
why = next(p for sh in rec.shapes if sh.has_text_frame for p in sh.text_frame.paragraphs
           if p.runs and p.runs[0].text.startswith("Why"))
why.runs[1].text = ("the edit is a learned offset added to every value in the window, and training penalises "
                    "its size, so it stays tiny (about 30× smaller than A/B's changes).")
rec_notes = rec.notes_slide.notes_text_frame
rec_notes.paragraphs[0].runs[0].text = (
    "Recap of last week: Method C, the edit model, and how it compares with the old models A and B. "
    + rec_notes.paragraphs[0].runs[0].text.replace(" from the previous slide (Method C)", ""))
for line in ["What the edit is: the decoder turns Z (64 numbers) into an edit with the same shape as the CSI window "
             "(25 packets x 241 subcarriers x 2 channels), i.e. one offset per value, and the released CSI is the "
             "original plus that edit. Why it stays tiny: the reconstruction loss MSE(released, original) is now exactly "
             "the average squared size of the edit, with weight 1.0, so training pushes the edit toward zero. The height "
             "adversary pulls the other way through gradient reversal, but only enough to fool that one adversary "
             "(its error rises to 3.6-5.5 cm). Distortion is <= 0.005, versus 0.05-0.18 for A/B.",
             "Also: every model fooled its own training adversary, never a new attacker trained from scratch. "
             "That is what sent us looking for a paper.", "",
             "Source: our own results, P167_10.28.pptx slides 7, 8 and 10."]:
    rec_notes.add_paragraph().text = line
for sh in prs.slides[0].shapes:
    if sh.has_text_frame:
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                if "10/28/26" in r.text:
                    r.text = r.text.replace("10/28/26", "11/10/26")

PH = "[ ... ]"


def placeholder(slide, x, y, w, h, label):
    """Empty outlined box with a bracketed label saying what goes there."""
    box(slide, x, y, w, h)
    text(slide, x + 0.15, y + 0.1, w - 0.3, h - 0.2, [f"[{label}]"], size=12,
         anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)


def section(t, sub, notes):
    s = new_slide(prs, notes)
    text(s, 0.5, 2.0, 9.0, 0.8, [(t, True)], size=36, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    text(s, 0.5, 2.9, 9.0, 0.5, [sub], size=16, align=PP_ALIGN.CENTER)
    return s


def two_col(t, left, right, notes):
    s = new_slide(prs, notes)
    title(s, t, PH)
    placeholder(s, 0.5, 1.6, 4.35, 3.6, left)
    placeholder(s, 5.15, 1.6, 4.35, 3.6, right)
    return s


def one_fig(t, fig, take, notes):
    s = new_slide(prs, notes)
    title(s, t, PH)
    placeholder(s, 0.5, 1.6, 9.0, 2.9, fig)
    placeholder(s, 0.5, 4.65, 9.0, 0.6, take)
    return s


def three_col(t, labels, notes):
    s = new_slide(prs, notes)
    title(s, t, PH)
    w = (9.0 - 2 * 0.25) / 3
    for i, lab in enumerate(labels):
        placeholder(s, 0.5 + i * (w + 0.25), 1.6, w, 3.6, lab)
    return s


def flow(t, steps, below, notes):
    s = new_slide(prs, notes)
    title(s, t, PH)
    n, gap = len(steps), 0.45
    w = (9.0 - gap * (n - 1)) / n
    for i, lab in enumerate(steps):
        x = 0.5 + i * (w + gap)
        placeholder(s, x, 1.65, w, 1.5, lab)
        if i < n - 1:
            arrow(s, x + w + 0.05, 2.25)
    placeholder(s, 0.5, 3.45, 9.0, 1.8, below)
    return s


# ---------------- filled-in slides (2-8) ----------------
PAPER = ("Iranmanesh, Ayub, Sharifi Sani, Khanmohammadi, Raad, 'Analytical Study on Raw CSI for Posture-Based "
         "Wi-Fi Sensing', IEEE Access, vol. 14, 2026.")
PAPER_SRC = ("\n\nSource: " + PAPER + " Paper details here are taken from the summary of this paper recorded in "
             "the speaker notes of P167_10.28.pptx (slide 31); check figures and "
             "numbers against the PDF before presenting.")
OWN = "\n\nSource: our own results, P167_10.28.pptx "


def b(items):
    return ["• " + i for i in items]


def cards2(t, sub, left, right, notes, size=13):
    s = new_slide(prs, notes)
    title(s, t, sub)
    card(s, 0.5, 1.6, 4.35, 3.6, left[0], b(left[1]), size=size)
    card(s, 5.15, 1.6, 4.35, 3.6, right[0], b(right[1]), size=size)
    return s


def cards3(t, sub, cols, notes, y=1.6, h=3.6, size=12):
    s = new_slide(prs, notes)
    title(s, t, sub)
    w = (9.0 - 2 * 0.25) / 3
    for i, (head, body) in enumerate(cols):
        card(s, 0.5 + i * (w + 0.25), y, w, h, head, b(body), size=size)
    return s


# (slide 2, the recap, is the kept Method C results slide edited above)

# ================= 2. The paper =================
section("The paper", "Iranmanesh et al., 'Analytical Study on Raw CSI for Posture-Based Wi-Fi Sensing', "
        "IEEE Access 2026",
        "Section divider for the paper we found this week." + PAPER_SRC)
cards2("What problem the paper solves", "Not a privacy paper: it asks what raw CSI actually contains.",
       ("Their setting", [
           "Posture sensing from raw Wi-Fi CSI.",
           "Asks which part of the CSI a classifier really learns from: the body, or where things are.",
           "Small, controlled study: one subject, two postures, an anechoic chamber."]),
       ("How it matches ours", [
           "Same signal: CSI across subcarriers and packets.",
           "Same trap: models can learn the position or recording instead of the body (our recording fingerprint).",
           "Different goal: they want to sense posture; we want to hide height but keep movement.",
           "Says nothing about height or identity."]),
       "The paper studies raw CSI for posture sensing. It is not about privacy, but it explains what is in the "
       "signal, which is exactly what we need to decide what to remove." + PAPER_SRC)

s = new_slide(prs, "Their model of the signal. Proposition 3: CSI = a position-dependent static part + a posture "
              "part + noise, and subtracting the mean removes the static part. Theorem 1: per-subcarrier "
              "normalisation removes mean differences entirely." + PAPER_SRC)
title(s, "How their method works", "Split the CSI into what stays still and what moves.")
steps = [("Raw CSI", "packets × subcarriers"),
         ("Model it", "static + posture + noise"),
         ("Subtract mean", "per subcarrier, over time"),
         ("Static-free CSI", "posture part (+ noise)")]
gap = 0.45
w = (9.0 - gap * 3) / 4
for i, (head, body) in enumerate(steps):
    x = 0.5 + i * (w + gap)
    card(s, x, 1.65, w, 1.3, head, [body], size=11)
    if i < 3:
        arrow(s, x + w + 0.05, 2.15)
card(s, 0.5, 3.25, 9.0, 2.0, "Key idea", b([
    "Static part = depends on where things are (room, position); it doesn't change over time (Proposition 3).",
    "Subtracting each subcarrier's mean removes it and leaves the posture part.",
    "Per-subcarrier normalisation goes further: it removes mean differences entirely (Theorem 1)."]), size=13)

cards3("What the paper found", "How you split the data decides what you measure.",
       [("Random splits cheat", [
           "Random 10-fold splits: 98% accuracy.",
           "But classifiers use position shortcuts, not the posture."]),
        ("Hold out a position", [
            "Testing on a position never seen in training is the honest test.",
            "There, the static-removed features generalise better: 96% vs 94%."]),
        ("Normalisation", [
            "Per-subcarrier normalisation removes the mean differences entirely (Theorem 1).",
            "Points to a stronger version of static removal."])],
       "Headline findings. The 98% with random splits is inflated by position shortcuts; holding out a whole "
       "position is the fair test. For us: A, B and C were trained and tested on the same recording, so an "
       "attacker could be recognising the recording rather than the body." + PAPER_SRC, h=2.9)
text(prs.slides[-1], 0.5, 4.7, 9.0, 0.5,
     [("For us: A, B and C were tested on the same recording they trained on, so they may have the same "
       "shortcut.", True)], size=13)

cards3("What we take from the paper", "Its signal model becomes the base of Method D.",
       [("Keep as is", [
           "Split each window into static (each subcarrier's average) and movement (the rest).",
           "Test on held-out recordings, not random splits."]),
        ("Change for our problem", [
            "Goal is privacy: hide height, keep the movement.",
            "[Our change to the static part]",
            "Score privacy with freshly trained attackers."]),
        ("Limitations", [
            "One subject, two postures, an anechoic chamber.",
            "Not a privacy paper: no height, no identity, no attacker."])],
       "Bridge from the paper to Method D. The static/movement split and the mean subtraction come from the paper. "
       "Our goal is different (privacy), so the release has to hide height while keeping the movement, and it is "
       "checked with attackers trained from scratch. Per-subcarrier normalisation (Theorem 1) is a candidate "
       "stronger variant. TO FILL: the exact change Method D makes to the static part." + PAPER_SRC)

# ================= 4. Changing the training =================
cards2("Changing up the training", "What changes is the data we train and test on.",
       ("Before", [
           "Each person has one recording per room setup.",
           "Train on the first 60% of a recording, test on the last 20% of the same recording.",
           "Risk: a model can recognise the recording (room, antennas, that day's noise) instead of the body."]),
       ("Now", [
           "Train on 2 room setups, test on the 3rd; each room is the test room once (3 folds).",
           "Same 5 people, but the test recording is never seen in training.",
           "Attackers are trained fresh on the training rooms' released CSI and tested on the test room."]),
       "What changes in training, for every model: the data split. Before, training and testing used the same "
       "recording (first 60% / last 20%), so a model could win by recognising the recording rather than learning "
       "about the body. Now we hold out a whole room setup: train on two, test on the third, and rotate so each "
       "room is the test room once. Any adversary used during training also only sees the training rooms. This "
       "follows the paper's finding that random splits let classifiers use position shortcuts, while holding out a "
       "whole position is the honest test."
       + "\n\nSource: notebooks/A-C (TRAIN_FRACTION = 0.60, VAL_FRACTION = 0.20, test = the rest of the same "
       "recording). Held-out split motivated by: " + PAPER)

# ================= 5. Testing and results =================
one_fig("Results: Method D vs A, B and C",
        "Results table / trade-off plot", "Takeaway",
        "TEMPLATE. Main comparison.")
two_col("What Method D tells us",
        "What worked", "What didn't / caveats",
        "TEMPLATE. Interpretation of the results.")

# ================= 6. Wrap-up =================
ns = new_slide(prs,
    "Plan for next week, in order; each step depends on the one before.\n\n"
    "1) Re-train Method C (then A and B if there is time) with the held-out split: train on 2 room setups, "
    "test on the 3rd. On the old same-recording split a new attacker found height to 2.7-2.8 cm, the same as raw "
    "CSI. The question is whether that number changes when the attacker can no longer recognise the recording.\n\n"
    "2) Unless step 1 shows a problem, use the held-out split for Method D: a result on recordings the attacker has "
    "never seen says what the release hides about the body. The old split is kept only to compare with last week.\n\n"
    "3) Build Method D from the paper's split: static = each subcarrier's average over the window, movement = the "
    "rest. Only the static part is changed and the movement is kept exactly. Method D itself has nothing to train; "
    "the attackers that score it are trained with the split from step 2.\n\n"
    "Check: raw CSI must still leak height on the held-out split (a new attacker beats the 8 cm guess). If it "
    "doesn't, the test can't show Method D hiding anything, so we need a stronger attacker (e.g. the CNN from A-C)."
    "\n\nSources: Method C numbers from P167_10.28.pptx slide 8; held-out split motivated by " + PAPER)
title(ns, "Next steps", "First check the training change, then build Method D on top of it.")
steps = [("1. Test the new training", [
             "Re-train Method C with the held-out split.",
             "Does it change how much height a new attacker finds (2.7–2.8 cm now)?",
             "Because the old split tests on the same recording, so attackers can recognise the recording, "
             "not the body."]),
         ("2. Pick the training", [
             "Use the new (held-out) training for Method D,",
             "because a result on unseen recordings shows what the release hides about the body.",
             "Keep the old split only to compare with last week."]),
         ("3. Build Method D", [
             "From the paper: split each window into static (each subcarrier's average) + movement.",
             "Change only the static part; keep the movement exactly.",
             "Score it with attackers trained using the step 2 split."])]
gap = 0.4
w = (9.0 - gap * 2) / 3
for i, (head, body) in enumerate(steps):
    x = 0.5 + i * (w + gap)
    card(ns, x, 1.55, w, 2.75, head, b(body), size=11)
    if i < 2:
        arrow(ns, x + w + 0.025, 2.75)
card(ns, 0.5, 4.4, 9.0, 0.95, "We'll know it worked if",
     ["Raw CSI still leaks height on the held-out split (beats the 8 cm guess), and Method D pushes a new "
      "attacker toward 8 cm and identity toward 20%, with movement kept."], size=12)
q = new_slide(prs, "TEMPLATE. Questions for the advisor / team.")
text(q, 0.5, 2.0, 9.0, 0.8, [("Questions?", True)], size=36, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)

# ================= What is Z (goes right after the cover, before the recap) =================
zs = new_slide(prs,
    "Professor asked last week what Z is and how we chose its size.\n\n"
    "What Z is: the encoder (a CNN) squeezes each CSI window, 25 packets x 241 subcarriers x 2 channels "
    "(amplitude and phase) = 12,050 values, into Z, a vector of 64 numbers. In A and B the decoder rebuilds the "
    "whole released CSI from Z alone. In C the decoder turns Z into an edit that is added to the original, so the "
    "original skips Z.\n\n"
    "How we chose 64: we did not derive it. 64 is a common default (a power of two) and we never tested other "
    "sizes. A principled first estimate is PCA: find the smallest number of components that explains 95% of the "
    "variance in the CSI windows (v_i = variance captured by component i). That says how many numbers the data "
    "really needs; it does not say how much height leaks, so the final choice comes from testing several sizes.\n\n"
    "Is 64 too small? At lambda = 0 there is no privacy push, yet A and B keep only 2-3% of the movement and a new "
    "attacker's height error is already 3.7-3.8 cm (raw CSI: 2.7 cm). Raising lambda to 1 barely changes it "
    "(3.6-4.1 cm). So the squeeze through the bottleneck, not the adversary, is what removes the movement and "
    "about 1 cm of height. The bottleneck is Z (64) and the decoder's 256-unit hidden layer; a test with a bigger "
    "Z and a wider decoder tells us which. Another possible cause: movement is a small part of each window, so the "
    "reconstruction loss is already low without it.\n\n"
    "Sources: LATENT_DIM = 64 and Dense(256) in notebooks/A-C; numbers from "
    "results/dataset1_height/summary_old_vs_new.csv (averaged over 3 room setups).")
title(zs, "What is Z? How did we pick 64?",
      "Z = the 64 numbers the encoder squeezes each CSI window into.")
zsteps = [("CSI window", "25 × 241 × 2 = 12,050 values"), ("Encoder", "CNN"), ("Z", "64 numbers"),
          ("Decoder", "A/B: rebuilt CSI · C: edit")]
gap = 0.45
w = (9.0 - gap * 3) / 4
for i, (head, body) in enumerate(zsteps):
    x = 0.5 + i * (w + gap)
    card(zs, x, 1.5, w, 0.95, head, [body], size=11)
    if i < 3:
        arrow(zs, x + w + 0.05, 1.83)
card(zs, 0.5, 2.6, 4.35, 2.75, "How we chose 64", b([
    "Not derived: 64 is a common default (a power of two); we never tested other sizes.",
    "Maths check (PCA): smallest k whose top components explain 95% of the variance: "
    "k = min{ k : (v₁+…+vₖ) / (v₁+…+vₙ) ≥ 0.95 }",
    "Then test Z = 32 / 64 / 128 / 256 and keep the smallest that loses no movement or privacy."]), size=11)
card(zs, 5.15, 2.6, 4.35, 2.75, "Is 64 too small? Our data says maybe", b([
    "At λ = 0 (no privacy push), A and B keep only 2–3% of the movement.",
    "Height error is already 3.7–3.8 cm (raw: 2.7): the squeeze, not the adversary, hides about 1 cm.",
    "C keeps 94–100%: its original skips Z.",
    "Could also be the decoder's 256-unit layer; a bigger Z test tells us which."]), size=11)
z_id = list(lst)[-1]
lst.remove(z_id)
lst.insert(1, z_id)

prs.save(out)
print(f"saved {out} with {len(prs.slides)} slides")

# also save single slides on their own, for importing into another deck: argv[3] = recap, argv[4] = training
for path, wanted in zip(sys.argv[3:7], ["Recap: Method C, the edit model", "Changing up the training",
                                        "Next steps", "What is Z? How did we pick 64?"]):
    one = Presentation(out)
    ids = list(one.slides._sldIdLst)
    keep_i = next(i for i, s in enumerate(one.slides)
                  if any(sh.has_text_frame and sh.text_frame.text.strip() == wanted for sh in s.shapes))
    for i, sld_id in reversed(list(enumerate(ids))):
        if i != keep_i:
            one.part.drop_rel(sld_id.rId)
            one.slides._sldIdLst.remove(sld_id)
    one.save(path)
    print(f"saved {path} ({wanted!r} only)")
