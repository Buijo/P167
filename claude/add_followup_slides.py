"""Adds the slides for the discussions after the Method D verdict (reading the results, the cross-recording
test plan, the mmHSense dataset review, where everything is) before 'Question!', and a detailed appendix
after it. Run from the project folder: python claude/add_followup_slides.py P167_10.28.pptx out.pptx"""
import sys, glob, json
from pathlib import Path
import pandas as pd
from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_helpers import new_slide, text, box, arrow, title, card, table, replace_in_notes

deck, out = sys.argv[1], sys.argv[2]
ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "results" / "dataset1_height" / "static_blur"

# ---------------- numbers (same definitions as the Method D slides) ----------------
att = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "attacks_*.csv"))], ignore_index=True)
for c in ("mae", "ci_lo", "ci_hi"):
    att[c] *= 100
seen = att[att.protocol == "seen"]
best = seen.loc[seen.groupby(["config", "method"]).mae.idxmin()].set_index(["config", "method"])
best_mean = best.groupby("method").mae.mean()
ident = (seen[seen.attacker.str.startswith("identity")]
         .groupby(["config", "method"]).id_acc.max().groupby("method").mean())
meth = pd.concat([pd.read_csv(f) for f in glob.glob(str(D / "methods_*.csv"))], ignore_index=True)
cross = pd.read_csv(D / "cross_setup.csv")
cross["mae"] *= 100
cross_best = cross.groupby(["test_config", "method"]).mae.min()
cross_med = cross.groupby(["test_config", "method"]).mae.median()
cross_id = cross.groupby(["test_config", "method"]).id_acc.max()
d2 = json.load(open(ROOT / "results" / "dataset2_height_blur" / "results.json"))["results"]

ORDER = ["raw", "blur_4", "blur_8", "blur_16", "blur_30", "blur_60", "blur_120", "blur_241", "remove_static", "static_only"]
SHORT = {"raw": "Raw", "remove_static": "Remove static", "static_only": "Static only"}
nice = lambda m: SHORT.get(m, m.replace("blur_", "Blur "))
ROOMS = ["MC1_01B", "MC1_03", "MC1_04"]
f1 = lambda v: f"{v:.1f}"
pct = lambda v: f"{v * 100:.0f}%"
xb, xm, xi = (lambda m: cross_best.groupby("method").mean()[m]), (lambda m: cross_med.groupby("method").mean()[m]), \
    (lambda m: cross_id.groupby("method").max()[m])

prs = Presentation(deck)
n_before = len(prs.slides)
question_id = list(prs.slides._sldIdLst)[-1]

# ============ 1. Reading the results correctly ============
sl = new_slide(prs,
    "After the Method D results it is easy to draw conclusions that go further than the data. This slide "
    "lists the four we discussed and what the evidence actually supports.\n\n"
    f"1. 'Method D hides height': only a little. Against the strongest attackers on the same recording, the height "
    f"error goes from {f1(best_mean['raw'])} cm (raw) to {f1(best_mean['blur_241'])}-{f1(best_mean['remove_static'])} cm. "
    "Fully hidden would be 8 cm.\n\n"
    f"2. 'Raw CSI leaks height': mostly only on the same recording. When the attacker is tested on a recording it has "
    f"never seen, raw CSI gives {f1(xb('raw'))} cm with the best of 7 attackers and {f1(xm('raw'))} cm with a typical "
    "one. The leak we measured is mostly the attacker recognising the recording, and our test made that easy.\n\n"
    "3. 'Movement is kept': yes. Method D keeps 100% of the movement, and on dataset 2 presence detection improved "
    "(0.85 -> 0.93-0.97). People sitting still are detected less often.\n\n"
    f"4. 'Gait identifies people': not shown. Movement alone identifies the person {pct(ident['remove_static'])} of the time "
    f"on the same recording, but at most {pct(xi('remove_static'))} across recordings (chance 20%). That points to a "
    "recording fingerprint, not gait. Also, most of our data is not walking (jumping, sitting, lying down), so this "
    "isn't a gait test.")
title(sl, "Reading the results correctly",
      "What the Method D results support, and what they don't.")
rows = [["It might look like…", "What the data shows", "Evidence"],
        ["Method D hides height", f"Only a little: {f1(best_mean['raw'])} → {f1(best_mean['blur_241'])}–"
         f"{f1(best_mean['remove_static'])} cm (8 = hidden)", "Best of 9 attackers"],
        ["Raw CSI leaks height", f"Mostly within one recording. New recording: {f1(xb('raw'))} cm best, "
         f"{f1(xm('raw'))} cm typical", "Cross-recording test"],
        ["Movement is kept", "Yes, 100%. Presence on dataset 2: 0.85 → 0.93–0.97", "Movement score, dataset 2"],
        ["Gait identifies people", f"Not shown: {pct(ident['remove_static'])} same recording, ≤ "
         f"{pct(xi('remove_static'))} across (chance 20%)", "Identity attackers"]]
table(sl, rows, [2.4, 4.4, 2.2], 0.5, 1.6, row_h=0.6, size=12)
text(sl, 0.5, 4.85, 9.0, 0.4, [[("The leak we measured was mostly the recording, ", True),
                                ("so the next step is a test that removes it.", False)]], size=14)

# ============ 2. The cross-recording test: design ============
sl = new_slide(prs,
    "Recommended next step: make the cross-recording test our main test.\n\n"
    "Why: every person has exactly one recording per room setup. Our current split trains on the first 60% of a "
    "recording and tests on the last 20% of the same recording (same antenna placement, same furniture, same day's "
    "noise). An attacker can win by learning 'this session is person C' and outputting C's height: a lookup, not "
    "learning about bodies.\n\n"
    "Design: 3 folds. Each room setup is the test room once, and the attackers train on the other two. The same 5 "
    "people appear everywhere, so recognising the person is still possible, but recognising the session is not. "
    "The trained models (A, B, C) are trained only on the two training rooms; their built-in adversary never sees the "
    "test room. Method D has no training, so the same rule is just applied to the test room. Attackers are trained "
    "fresh on released CSI from the training rooms and tested on released CSI from the test room.\n\n"
    "Measures: height error per person (8.0 cm = guessing the average), identity accuracy (20% = chance), movement "
    "kept in the test room, and distortion. Report each test room as well as the average: with 3 rooms one odd "
    "room can dominate.")
title(sl, "Next test: train on 2 rooms, test on the 3rd",
      "Same 5 people, but a recording the attacker has never seen.")
folds = [("Fold 1", "MC1_03 + MC1_04", "MC1_01B"), ("Fold 2", "MC1_01B + MC1_04", "MC1_03"),
         ("Fold 3", "MC1_01B + MC1_03", "MC1_04")]
for k, (f, tr, te) in enumerate(folds):
    y = 1.6 + k * 0.62
    text(sl, 0.5, y, 0.9, 0.5, [(f, True)], size=13)
    box(sl, 1.4, y - 0.05, 2.5, 0.48)
    text(sl, 1.5, y + 0.02, 2.3, 0.4, [[("Train: ", True), (tr, False)]], size=12)
    arrow(sl, 4.0, y + 0.04)
    box(sl, 4.45, y - 0.05, 1.6, 0.48)
    text(sl, 4.55, y + 0.02, 1.4, 0.4, [[("Test: ", True), (te, False)]], size=12)
table(sl, [["Measure", "Hidden level"], ["Height error per person", "8.0 cm"], ["Identity accuracy", "20%"],
           ["Movement kept (test room)", "100% = all kept"], ["Distortion", "0 = unchanged"]],
      [2.1, 1.1], 6.3, 1.55, row_h=0.37, size=11)
text(sl, 0.5, 3.6, 9.0, 1.6, [
    [("A, B and C ", True), ("train only on the 2 training rooms; their adversary never sees the test room.", False)],
    [("Method D ", True), ("needs no training: the same rule is applied to the test room.", False)],
    [("Attackers ", True), ("are trained fresh on the training rooms' released CSI, tested on the test room.", False)],
], size=14)

# ============ 3. Making it trustworthy ============
sl = new_slide(prs,
    "Four ways this test could mislead us, and the fix for each.\n\n"
    "1. The lucky attacker. Near the 8 cm guess level, some of 7 attackers will land below 8 by pure chance. Picking "
    f"the best one afterwards biases the result down; our '{f1(xb('raw'))} cm best' is partly that. Fix: decide in "
    "advance which attackers count, or pick the attacker using the training rooms only (hold one training room out "
    "for the choice).\n\n"
    "2. Confidence intervals that are too narrow. Our bootstrap resamples windows, but the real sample is only 5 "
    "people x 3 rooms. Fix: an exact permutation test. There are 5! = 120 ways to assign the 5 heights to the 5 "
    "people; rerun the attacker for each and see where the true assignment ranks. If it is not in about the best 5%, "
    "there is no detectable leak. Cheap with Ridge and kNN, heavier with the CNN.\n\n"
    "3. The weak attacker. If attackers fail across rooms, it might be because the room changed the signal too much, "
    "not because there is no body information. A failure only shows what a lazy attacker can do. Fix: give the "
    "attacker room-robust tools: standardise each recording by its own mean and std (the most important one), "
    "movement-only features (frame-to-frame change, spectra), and identity attackers.\n\n"
    "4. One odd room. Our earlier run already differs a lot between rooms (raw about 5 cm in MC1_01B and MC1_04, "
    "7.6 cm in MC1_03). Fix: report each room, not just the average.")
title(sl, "Making the test trustworthy",
      "Four ways it could mislead us, and the fix for each.")
cards = [("1. The lucky attacker", "Picking the best of 7 near the guess level biases it down. "
          "Fix: choose the attacker on the training rooms only."),
         ("2. Intervals too narrow", "Only 5 people × 3 rooms. Fix: exact permutation test, all 120 ways to "
          "assign the 5 heights."),
         ("3. The weak attacker", "Failing across rooms may be the room, not privacy. Fix: standardise each "
          "recording, movement-only features."),
         ("4. One odd room", "Rooms already differ (about 5 cm vs 7.6 cm on raw). Fix: report every room, "
          "not just the average.")]
for k, (h, b) in enumerate(cards):
    card(sl, 0.5 + (k % 2) * 4.6, 1.6 + (k // 2) * 1.85, 4.4, 1.7, h, b, size=13)

# ============ 4. How we'll decide ============
sl = new_slide(prs,
    "What we already have: the Method D cross-setup run (raw and D only, without the permutation test or "
    "per-recording normalisation). Raw reaches about 5 cm in MC1_01B and MC1_04, and 'static only' is recognised "
    "44% of the time in MC1_01B. So there are hints of a real leak, but they are noisy and untested, which is "
    "exactly why this test has to be done properly.\n\n"
    "How to read the outcome, for raw CSI:\n"
    "- Clearly below 8 cm / above 20% AND the permutation test passes: a real body leak that survives a change of "
    "recording. Score A, B, C and D against it; that becomes the honest privacy number for the project.\n"
    "- Near 8 cm / 20% even with the stronger attackers: no detectable height or identity leak with this data. "
    "Height privacy is not the bottleneck here; get data with more people and sessions, or move to "
    "re-identification.\n"
    "- Mixed: leaks in some rooms only. The leak depends on the room; report per room and find out what is special "
    "about the leaky rooms.\n\n"
    "Cost: raw and D take about 2 hours on this CPU (code already exists). A, B and C must be retrained per test "
    "room: 3 rooms x 3 models x 7 privacy strengths is about a day; 3 strengths (low, mid, high) brings it to a few "
    "hours. Limits that remain: only 5 people, and the room and the recording change together, so this is stricter "
    "than 'same room, a different day'.")
title(sl, "How we'll read the result",
      "Decided in advance, for raw CSI on the cross-recording test.")
rows = [["Raw CSI result", "What it means", "What we do next"],
        ["Below 8 cm / above 20%, permutation test passes", "A real body leak across recordings",
         "Score A, B, C, D against it: the honest privacy number"],
        ["Near 8 cm / 20%, even with strong attackers", "No detectable leak in this data",
         "More people and sessions, or move to re-identification"],
        ["Leaks in some rooms only", "The leak depends on the room", "Report per room; find out why"]]
table(sl, rows, [3.2, 2.6, 3.2], 0.5, 1.6, row_h=0.62, size=12)
text(sl, 0.5, 4.25, 9.0, 1.0, [
    [("Already seen (raw, best attacker): ", True),
     (f"MC1_01B {f1(cross_best[('MC1_01B', 'raw')])}, MC1_03 {f1(cross_best[('MC1_03', 'raw')])}, "
      f"MC1_04 {f1(cross_best[('MC1_04', 'raw')])} cm: hints, not yet tested.", False)],
    [("Cost: ", True), ("raw + D ≈ 2 h; A, B, C at 3 privacy strengths ≈ a few hours (all 7 ≈ a day).", False)],
], size=13)

# ============ 5. mmHSense ============
sl = new_slide(prs,
    "We looked at mmHSense (University of Antwerp, IEEE Access 2026, CC BY 4.0): six 60 GHz ISAC datasets "
    "(two gesture, two pose, localisation, gait ID). The relevant one is mmW-GaitID: 20 people walking a straight "
    "path for 2 minutes per session, recorded over 3 days; 60 GHz CSI from 30 antenna elements at about 10 Hz on two "
    "transmitter-receiver pairs; 5-second windows; empty-room recordings included; with and without background "
    "subtraction.\n\n"
    "For: 20 people instead of 5; re-identification is a real, large leak (their paper reaches 91-96% person "
    "identification); presence detection is possible from the empty-room data.\n\n"
    "It also supports our own finding from outside: their 'background subtraction' (subtracting the empty-room "
    "signal) is essentially our 'remove static', and at 60 GHz it RAISED identification (roughly 30-88% without, "
    "85-96% with, depending on the model). Removing the static part does not protect people, because the movement "
    "carries identity.\n\n"
    "Against: probably no height labels (identity only), so it cannot measure our main goal. Their split is random "
    "70/15/15 over 5-second windows, so windows from the same 2-minute walk sit in both training and test: the same "
    "one-session problem we found. The files seem to hold only data and person labels (no day/session tag). "
    "Different data shape (30 antenna elements at 10 Hz, not 241 subcarriers), and downloading needs an IEEE "
    "DataPort login.\n\n"
    "Decision: not now. Height stays the main goal on EHUNAM. mmW-GaitID could become a side check of 'does our "
    "method also stop re-identification?' if the scope widens. Identity covers height: if an attacker knows who "
    "you are, they can look up your height. The real gap is a dataset with height labels, more people and several "
    "sessions per person.")
title(sl, "Other dataset checked: mmHSense (60 GHz)",
      "mmW-GaitID: 20 people walking, 60 GHz CSI. Not used for now.")
card(sl, 0.5, 1.55, 4.4, 2.45, "For", [
    "20 people instead of 5",
    "Large, real identity leak (91–96% in their paper)",
    "Empty-room data for presence detection",
    "Their background subtraction ≈ our 'remove static', and it raised identification",
], size=11)
card(sl, 5.1, 1.55, 4.4, 2.45, "Against", [
    "Probably no height labels: can't measure our goal",
    "Random window split: the same one-session problem",
    "No day/session tag in the files",
    "Different data shape; needs an IEEE DataPort login",
], size=11)
text(sl, 0.5, 4.2, 9.0, 1.1, [
    [("Decision: not now. ", True), ("Height stays the main goal on EHUNAM; mmW-GaitID could later test "
                                     "re-identification.", False)],
    [("The real gap: ", True), ("a dataset with height labels, more people, and several sessions each.", False)],
], size=14)

# ============ 6. Where everything is ============
sl = new_slide(prs,
    "The project folder was reorganised so that long training can run on a separate computer. RUN_ME.md is the "
    "one file to follow: setup (packages, a few-minute smoke test), the 7 long jobs with copy-paste commands, rough "
    "times and the files each writes, and the one quick analysis to run when the results come back.\n\n"
    "The notebooks were renamed with method prefixes (A_height_attacker_on_Z, B_height_attacker_on_output_CSI, "
    "C_residual_edit, D_static_blur, D_static_blur_analysis). Every notebook and script finds data/ and results/ "
    "from wherever the folder is copied to. Smoke tests (QUICK_RUN=1) write to results/dataset1_height/quick_test/, "
    "so they can never overwrite real results.\n\n"
    "Times are from this PC's CPU with several jobs running at once: A, B and C about 1 hour each, Method D about "
    "1.5 hours per room setup plus 1.5 hours for the cross-recording run, dataset 2 about 1-2 hours each.")
title(sl, "Where everything is", "RUN_ME.md lists every job: 7 long ones (1–2 h each), 1 quick analysis.")
rows = [["Folder / file", "What's in it"],
        ["RUN_ME.md", "What to run, with commands, times and outputs"],
        ["notebooks/", "A, B, C, D experiments and the D analysis"],
        ["src/", "Dataset-2 pipeline scripts and the EHUNAM zip reader"],
        ["data/", "mat_files/ (dataset 1, 15 recordings), cache/ (dataset 2)"],
        ["results/", "dataset1_height/ (A–D), dataset2_*/, executed notebooks"],
        ["docs/", "Reference PDFs, extra slides, deck backups"],
        ["claude/", "Claude's helper scripts (slide and notebook builders)"]]
table(sl, rows, [2.2, 6.8], 0.5, 1.6, row_h=0.42, size=13)

# ---------------- main slides go before 'Question!' ----------------
lst = prs.slides._sldIdLst
lst.remove(question_id)
lst.append(question_id)

# ============ Appendix ============
sl = new_slide(prs,
    "The appendix has the full numbers behind the Method D slides, for anyone who wants to check them. Every "
    "number is computed from the CSV files in results/dataset1_height/static_blur/ and "
    "results/dataset2_height_blur/.")
title(sl, "Appendix: detailed Method D results")
text(sl, 0.5, 1.4, 9.0, 3.0, [
    "A1. Every attacker against every release (same recording)",
    "A2. Best attacker per room, with 95% confidence intervals",
    "A3. Cross-recording test, per test room",
    "A4. Dataset 2: the full blur sweep",
], size=16)

# A1: all attackers grid
NAMES = [("ridge_meanstd", "Ridge mean/std"), ("ridge_rich", "Ridge rich"), ("cnn_seed43", "CNN seed 43"),
         ("cnn_seed44", "CNN seed 44"), ("cnn_seed45", "CNN seed 45"), ("boosted_trees", "Boosted trees"),
         ("knn", "kNN (PCA 50)"), ("identity_logreg", "Identity log. reg."), ("identity_cnn", "Identity CNN")]
grid = seen.groupby(["attacker", "method"]).mae.mean()
idg = seen.groupby(["attacker", "method"]).id_acc.mean()
hdr = ["Attacker"] + ["Raw", "4", "8", "16", "30", "60", "120", "241", "Rem.", "Stat."]
rows = [hdr] + [[label] + [f1(grid[(a, m)]) for m in ORDER] for a, label in NAMES]
rows += [["ID acc. (log. reg.)"] + [pct(idg[("identity_logreg", m)]) for m in ORDER],
         ["ID acc. (CNN)"] + [pct(idg[("identity_cnn", m)]) for m in ORDER],
         ["Movement kept"] + [pct(meth.groupby("method").dynamic_r2.mean()[m]) for m in ORDER]]
sl = new_slide(prs,
    "Height error in cm for every attacker (rows) against every release (columns), on the same-recording test, "
    "averaged over the 3 room setups. Columns 4-241 are the blur width k; 'Rem.' = remove static; 'Stat.' = static "
    "only (no movement, the control). The two identity rows are how often the identity attackers recognise the "
    "person (chance 20%).\n\n"
    "Reading it: the identity attackers are the strongest almost everywhere, and they stay at 50-70% recognition "
    "whatever we do to the static part. The CNN seeds mostly agree within 0.3 cm (0.8 cm for remove static), so "
    "the results are not seed luck. Ridge mean/std (the attacker we used for A, B and C) is among the weakest under heavy blur, which is "
    "why A/B/C's attackers overstate D's privacy.")
title(sl, "A1. Every attacker against every release",
      "Height error (cm), same recording, 3 rooms averaged. Columns = blur width k.")
table(sl, rows, [1.9] + [0.71] * 10, 0.5, 1.5, row_h=0.29, size=10)

# A2: per room with CI
rows = [["Release", "MC1_01B", "MC1_03", "MC1_04", "Distortion"]]
for m in ORDER:
    cells = []
    for r in ROOMS:
        b = best.loc[(r, m)]
        cells.append(f"{f1(b.mae)} ({f1(b.ci_lo)}–{f1(b.ci_hi)})")
    rows.append([nice(m)] + cells + [f"{meth.groupby('method').distortion.mean()[m]:.2f}"])
sl = new_slide(prs,
    "For each room setup: the best attacker's height error in cm, with its 95% confidence interval from the block "
    "bootstrap (1000 resamples, blocks of 10 windows). Distortion is the mean squared change from the original "
    "(normalised units), averaged over the rooms.\n\n"
    "Heavy blurs (120, 241, remove static) sit above raw in every room, but the gain is small (about 0.5 cm in "
    "MC1_01B, about 1 cm in MC1_03 and MC1_04). Distortion grows to about 0.95 for full blur. That is a big change "
    "to the static part, but the movement is untouched.\n\n"
    "Caveat: these intervals resample windows, so they are too narrow for claims about people (only 5 people).")
title(sl, "A2. Best attacker per room, with 95% intervals",
      "Height error (cm), same recording. Fully hidden = 8 cm.")
table(sl, rows, [1.8, 1.95, 1.95, 1.95, 1.35], 0.5, 1.5, row_h=0.33, size=11)

# A3: cross-recording per room
CM = ["raw", "blur_30", "blur_241", "remove_static", "static_only"]
rows = [["Release"] + [f"{r[4:]} {h}" for r in ROOMS for h in ("best", "typ.", "ID")]]
for m in CM:
    rows.append([nice(m)] + [v for r in ROOMS for v in (f1(cross_best[(r, m)]), f1(cross_med[(r, m)]),
                                                         pct(cross_id[(r, m)]))])
sl = new_slide(prs,
    "Cross-recording test, per test room: the attackers train on the other two room setups. 'best' = the best of 7 "
    "attackers (biased low near the guess level), 'typ.' = the median attacker, 'ID' = the best identity "
    "attacker's recognition rate (chance 20%). Height in cm; fully hidden = 8 cm.\n\n"
    "MC1_03 shows no leak at all, even on raw. MC1_01B and MC1_04 show some (about 5 cm best on raw), and in MC1_01B "
    "'static only' is recognised 44% of the time, so the static shape carries a fingerprint that survives a change of "
    "room setup there. Typical attackers are close to or above the 8 cm guess, except in MC1_01B (about 7 cm). "
    "These are the hints the next test has to confirm or rule out.")
title(sl, "A3. Cross-recording test, per test room",
      "Train on the other 2 rooms. Height error (cm) and identity (chance 20%).")
table(sl, rows, [1.55] + [0.83] * 9, 0.5, 1.5, row_h=0.42, size=11)

# A4: dataset 2 full sweep
LAB = {"none": "Raw", "static_removal": "Remove static"}
rows = [["Release", "Distortion", "Presence", "Empty", "Seated", "Height seen", "Height new"]]
for r in d2:
    rows.append([LAB.get(r["method"], r["method"].replace("static_coarse:", "Blur ")), f"{r['distortion_mse']:.2f}",
                 f"{r['presence_bal_acc']:.2f}", f"{r['empty_recall']:.2f}",
                 f"{r['occupied_recall_by_activity']['seated']:.2f}", f1(r["height_seen_best_cm"]) + " cm",
                 f1(r["height_unseen_best_cm"]) + " cm"])
sl = new_slide(prs,
    "Dataset 2 (MC1-05/06, 7 people, 2-second windows, 60 subcarrier groups), the full sweep from "
    "src/height_privacy.py. 'Blur k' averages the static shape over k neighbouring groups (60 = flattened). "
    "Presence = balanced accuracy of detecting someone in the room. Empty = how often an empty room is called empty. "
    "Seated = how often a seated person is detected. Height seen = people the attacker trained on (guess 7.1 cm); "
    "Height new = people it never saw (guess 8.3 cm).\n\n"
    "Presence improves with every blur, mostly because empty rooms are recognised better (0.76 -> 0.84-0.97). The "
    "cost is seated people (0.95 -> 0.55-0.91). Height for seen people only moves once the blur is wide (15+ groups): "
    "2.4 -> 4.0-5.6 cm. For new people even raw is at the guess level.")
title(sl, "A4. Dataset 2: the full blur sweep",
      "MC1-05/06, 7 people. Guess level: 7.1 cm seen, 8.3 cm new people.")
table(sl, rows, [1.7, 1.15, 1.1, 1.0, 1.0, 1.5, 1.55], 0.5, 1.5, row_h=0.4, size=12)

# ---------------- old file names in earlier speaker notes ----------------
n_notes = replace_in_notes(prs, [("height_privacy.py pipeline", "src/height_privacy.py pipeline"),
                                 ("2.5 to about 3.2-3.5 cm", "2.5 to about 3.2-3.4 cm")])
# slide 24's card used 3.5; the tables round remove static to 3.4
for slide in prs.slides:
    for shp in slide.shapes:
        if shp.has_text_frame:
            for p in shp.text_frame.paragraphs:
                for r in p.runs:
                    if "2.5 → 3.2–3.5 cm" in r.text:
                        r.text = r.text.replace("2.5 → 3.2–3.5 cm", "2.5 → 3.2–3.4 cm")
                        n_notes += 1
prs.save(out)
print("saved", out, "slides:", len(prs.slides), "added:", len(prs.slides) - n_before, "notes fixed:", n_notes)
