"""Adds two slides on the literature related to Method D before 'Question!'.
Run from the project folder: python claude/add_literature_slides.py P167_10.28.pptx out.pptx"""
import sys
from pathlib import Path
from pptx import Presentation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_helpers import new_slide, text, title, card, table

deck, out = sys.argv[1], sys.argv[2]
prs = Presentation(deck)
lst = prs.slides._sldIdLst
ids = list(lst)
question_id = next(i for i, s in zip(ids, prs.slides)
                   if any(sh.has_text_frame and sh.text_frame.text.strip() == "Question!" for sh in s.shapes))
n_before = len(prs.slides)

# ============ 1. Related work table ============
sl = new_slide(prs,
    "A literature search (November 2026) for work related to Method D. It was a handful of web searches plus "
    "reading the papers below, not a systematic review. Full texts were read for Shi et al., the SoK, Chu et al. "
    "and AntiSense; only abstracts or partial text for the others.\n\n"
    "Shi, Zhang, Fu, Zhang, 'An investigation of the private-attribute leakage in WiFi sensing', High-Confidence "
    "Computing 4 (2024) 100209. Widar (16 people) and WiAR (10 people). A CNN+GRU predicts height with under 4 cm "
    "error versus 7.2-7.4 cm for guessing the mean, plus weight and gender. The paper only says the data was 'split "
    "into training and test sets', so it may have the same recording-fingerprint problem as our same-recording test. "
    "The journal page marks this article as retracted (the authors disagree); check before citing.\n\n"
    "Sun, Chen, Gong, 'SoK: Secure Human-centered Wireless Sensing', PoPETs 2024(2). Its taxonomy of prevention "
    "defenses is all physical-layer: shielding (geofencing, nulling), obfuscating signals (randomising, jamming) and "
    "obfuscating the channel (metasurfaces such as IRShield, full-duplex relays such as PhyCloak). It states that "
    "existing defenses have no formal privacy guarantees and may be broken by adaptive attackers, and recommends "
    "differential privacy.\n\n"
    "Chu, Li, Meng, Li, Zeng, 'Privacy-preserving WiFi sensing in WSNs via CSI obfuscation', Computers & Security 157 "
    "(2025). A transmitter-side filter perturbs the CSI; the filter taps act as a key, and legitimate users undo it "
    "with a learned de-obfuscation network. Task: localisation. Eavesdropper below 50%, legitimate above 90%.\n\n"
    "Cominelli et al., AntiSense, Computer Communications (2022). Standard-compliant obfuscation against CSI-based "
    "localisation, using an active device.\n\n"
    "Yilmaz et al., 'Differentially Private Feature Release for Wireless Sensing', arXiv 2512.20323 (Dec 2025). DP "
    "noise on CSI spectrogram features, allocated by task importance. On WiMANS (6 people), identity drops from about "
    "82% to roughly 27-38% while activity stays at about 83-88% (from about 90%). These numbers come from a partial "
    "read and were not checked against the full results section.\n\n"
    "IEEE Internet of Things Journal 8(3), 2000-2010: 'Understanding and Modeling of WiFi Signal-Based Indoor Privacy "
    "Protection' uses adversarial autoencoders to hide one attribute of CSI while keeping others (abstract only). "
    "This is the same family as our Methods A-C.\n\n"
    "Widar3.0 (Zheng et al., MobiSys 2019): body-coordinate velocity profiles, a motion-only feature that works "
    "across people and rooms. Related in spirit to D's 'keep only the movement', but built for recognition, not "
    "privacy.")
title(sl, "Related work for Method D", "No paper found that does exactly what D does. These are the closest.")
rows = [["Work", "What it does", "How it relates to D"],
        ["Shi et al. 2024 (HCC)", "Height < 4 cm from CSI (guess 7.2 cm), 26 people", "Same threat; split not stated"],
        ["Sun et al. SoK 2024 (PoPETs)", "Survey: shielding, jamming, channel obfuscation", "No data-level static blur listed"],
        ["Chu et al. 2025; AntiSense 2022", "Transmitter-side CSI obfuscation (localisation)", "Stops eavesdroppers; D can't"],
        ["Yilmaz et al. 2025 (arXiv)", "DP noise on CSI spectrograms; identity ↓", "Same release setting: a baseline"],
        ["IEEE IoT-J 8(3) (AAEN)", "Adversarial autoencoder hides one attribute", "Same family as our A–C"],
        ["Bhat et al. 2025 (gait)", "Static removal raised person ID at 60 GHz", "Matches our 'remove static' result"],
        ["Widar3.0 2019 (MobiSys)", "Motion-only velocity features", "Like keeping only movement"]]
table(sl, rows, [2.55, 3.5, 2.95], 0.5, 1.5, row_h=0.45, size=11)

# ============ 2. What it means for D ============
sl = new_slide(prs,
    "What the search means for Method D.\n\n"
    "1. The parts are not new. Static or background removal is a standard preprocessing step in WiFi sensing, and "
    "motion-only features such as Widar3.0's velocity profiles are well established. Both are used to make sensing "
    "work better across people and rooms, not for privacy. The 60 GHz gait paper even found that background "
    "subtraction made people easier to identify, which matches our 'remove static' result.\n\n"
    "2. We found no paper that blurs the static shape across subcarriers to hide body attributes while keeping "
    "movement, and evaluates it against retrained attackers. That is a narrow claim: the search was small, so "
    "'not found' is not 'does not exist'.\n\n"
    "3. Most published defenses work at the physical layer (shielding, jamming, metasurfaces, relays) against an "
    "eavesdropper who measures the channel themselves. That is a different threat model: D only protects CSI that we "
    "measure and then release. For our release setting, the comparable published approaches are differential "
    "privacy on CSI features and adversarial autoencoders. Our Methods A-C are adversarial; we have no DP baseline "
    "yet.\n\n"
    "4. Evaluation. The SoK warns that defenses without formal guarantees can be broken by adaptive attackers, which "
    "is what we saw with A-C. The height-leak paper does not say how it split train and test, so its 'under 4 cm' "
    "may also partly be recognising the recording. Our cross-recording finding is a useful point to make in a "
    "write-up.\n\n"
    "Next: add a differential-privacy baseline (noise calibrated to the static part, or to the whole window) and "
    "compare it with D under the same attackers and the cross-recording test.")
title(sl, "What the literature means for Method D")
cards = [("The parts aren't new", "Static removal and motion-only features are standard, but used to improve "
          "sensing, not for privacy."),
         ("No exact match found", "No paper blurs the static shape to hide body traits and tests retrained "
          "attackers. Small search, so not proof."),
         ("Different threat models", "Most defenses fight eavesdroppers at the radio. D only protects CSI we "
          "release; DP is the comparable baseline."),
         ("Evaluation matters", "The SoK warns of adaptive attackers. The height-leak paper doesn't say how it "
          "split data.")]
for k, (h, b) in enumerate(cards):
    card(sl, 0.5 + (k % 2) * 4.6, 1.2 + (k // 2) * 1.75, 4.4, 1.6, h, b, size=13)
text(sl, 0.5, 4.85, 9.0, 0.4, [[("Next: ", True), ("add a differential-privacy baseline and compare it with D "
                                                  "under the same attackers.", False)]], size=14)

# final order: main slides, the 2 new slides, 'Question!', then the appendix
new_ids = list(lst)[n_before:]
qpos = ids.index(question_id)
for x in list(lst):
    lst.remove(x)
for x in ids[:qpos] + new_ids + ids[qpos:]:
    lst.append(x)
prs.save(out)
print("saved", out, "slides:", len(prs.slides))
