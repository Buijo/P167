"""Builds height_static_blur.ipynb (experiments) and height_static_blur_analysis.ipynb
(statistics + figures) from the Method B notebook, so data loading, splits, normalization,
the CNN attacker and the person-level MAE are the exact same code as Methods A/B/C."""
import sys
import nbformat

src, exp_path, ana_path = sys.argv[1:4]
base = nbformat.read(src, as_version=4)


def cell_with(text):
    hits = [c for c in base.cells if c.cell_type == "code" and text in c.source]
    assert len(hits) == 1, text
    return hits[0].source


settings = cell_with('METHOD = "output_csi"').replace('METHOD = "output_csi"', 'METHOD = "static_blur"')
data_cell = cell_with("def build_config_data(config):")
models_cell = cell_with("def build_cnn_height_attacker(")
eval_cell = cell_with("def fresh_csi_attackers(")

md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

# ======================================================================
# EXPERIMENT NOTEBOOK
# ======================================================================
exp = nbformat.v4.new_notebook()
exp.metadata = base.metadata
exp.cells = [
    md(r"""# Method D: training-free static blur

```
CSI window x  (25 packets × 241 subcarriers × amp/phase)
   │
   ├── static profile  s = time-average of each subcarrier   ← body shape / height lives here (hypothesis)
   └── movement        d = x − s                             ← what presence detection needs

released x̂ = d + blur_k(s)      blur_k = average over bands of k neighbouring subcarriers
```

No training. The movement is passed through **unchanged**, and only the fine detail of the static
profile across subcarriers is removed. `k = 241` flattens the static profile to one level per
channel; `remove_static` drops it completely; `static_only` is the opposite control (keeps only the
static profile, no movement).

**Why it needs a lot of evidence.** This is not an established method, so this notebook measures it
against many attackers, not only the two used for Methods A/B/C:

| attacker | input | why |
|---|---|---|
| Ridge, mean/std per subcarrier | features | same as A/B/C (apples-to-apples) |
| CNN × 3 seeds | released CSI | same as A/B/C, plus training-seed variability |
| Ridge, rich features | mean, std, std of change, range per subcarrier | sees motion statistics too |
| Gradient-boosted trees | rich features | non-linear |
| k-nearest neighbours | rich features (PCA) | "find the most similar window" |
| Identity: logistic regression, CNN | features / CSI | knowing *who* it is gives away height |

Plus: block-bootstrap 95 % confidence intervals over test windows, leave-one-person-out
(attacker never saw the person), and the motion kept / distortion of every release.

Same data, splits, windows and normalization as Methods A/B/C. Set `CONFIG_ONLY=MC1_03` (env) to run
one room setup (the three are run in parallel); `QUICK_RUN=1` for a smoke test. Results go to
`height_attacker_comparison/static_blur/`, and `height_static_blur_analysis.ipynb` makes the figures."""),
    code(settings),
    code(r'''# ============================================================
# EXTRA SETTINGS FOR METHOD D
# ============================================================
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsRegressor

BLUR_WIDTHS = [4, 8, 16, 30, 60, 120, 241]      # subcarriers per band; 241 = one flat level
ATTACKER_SEEDS = [SEED + 1, SEED + 2, SEED + 3]  # SEED + 1 is the seed A/B/C used
LOPO_METHODS = ["raw", "blur_30", "blur_241", "remove_static"]
N_BOOT = 1000
BOOT_BLOCK = 10                                  # consecutive test windows per bootstrap block

if os.environ.get("CONFIG_ONLY"):
    CONFIGS = [os.environ["CONFIG_ONLY"]]
# CROSS_SETUP=1: only the cross-setup test (train on two room setups, test on the third).
CROSS_SETUP = os.environ.get("CROSS_SETUP", "0") == "1"
CROSS_METHODS = ["raw", "blur_30", "blur_241", "remove_static", "static_only"]
if CROSS_SETUP:
    CONFIGS = ["MC1_01B", "MC1_03", "MC1_04"]
if QUICK_RUN:
    BLUR_WIDTHS = [30, 241]
    ATTACKER_SEEDS = [SEED + 1]
    LOPO_METHODS = ["raw", "blur_241"]
    N_BOOT = 50

OUT_DIR = RESULTS_DIR / "static_blur"
OUT_DIR.mkdir(exist_ok=True)
print("Configs:", CONFIGS, "| widths:", BLUR_WIDTHS, "| seeds:", ATTACKER_SEEDS)
'''),
    md("## Data and attacker (same code as Methods A/B/C)"),
    code(data_cell),
    code(models_cell),
    code(eval_cell),
    md("## The release methods"),
    code(r'''# ============================================================
# STATIC BLUR (Method D) AND CONTROLS
# ============================================================

def band_average(S, k):
    # Average consecutive bands of k subcarriers; S has shape (n, t, 241, channels).
    n, t, f, c = S.shape
    n_bands = int(np.ceil(f / k))
    pad = n_bands * k - f
    Sp = np.pad(S, ((0, 0), (0, 0), (0, pad), (0, 0)), mode="edge")
    bands = Sp.reshape(n, t, n_bands, k, c).mean(axis=3)
    return np.repeat(bands, k, axis=2)[:, :, :f]


def static_blur(X, k):
    static = X.mean(axis=1, keepdims=True)
    return ((X - static) + band_average(static, k)).astype(np.float32)


def remove_static(X):
    return (X - X.mean(axis=1, keepdims=True)).astype(np.float32)


def static_only(X):
    # Control: only the static profile, no movement at all.
    return np.repeat(X.mean(axis=1, keepdims=True), X.shape[1], axis=1).astype(np.float32)


METHODS = {"raw": lambda X: X}
METHODS.update({f"blur_{k}": (lambda X, k=k: static_blur(X, k)) for k in BLUR_WIDTHS})
METHODS["remove_static"] = remove_static
METHODS["static_only"] = static_only
print(list(METHODS))
'''),
    md("## Attackers"),
    code(r'''# ============================================================
# ATTACK SUITE  (every attacker is trained from scratch on the released CSI)
# ============================================================

def rich_features(X):
    # Per subcarrier and channel: level, motion energy, speed of change, range.
    d = np.diff(X, axis=1)
    feats = [X.mean(axis=1), X.std(axis=1), d.std(axis=1), X.max(axis=1) - X.min(axis=1)]
    return np.concatenate(feats, axis=-1).reshape(len(X), -1)


def train_cnn_height(X_tr, y_tr, X_va, y_va, seed):
    tf.keras.backend.clear_session()
    set_seed(seed)
    cnn = build_cnn_height_attacker("fresh_cnn_attacker")
    cnn.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss="mse")
    cnn.fit(X_tr, (y_tr - HEIGHT_MEAN) / HEIGHT_STD,
            validation_data=(X_va, (y_va - HEIGHT_MEAN) / HEIGHT_STD),
            epochs=ATTACKER_EPOCHS, batch_size=BATCH_SIZE, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                                        restore_best_weights=True)])
    return cnn


def train_cnn_identity(X_tr, p_tr, X_va, p_va, seed):
    tf.keras.backend.clear_session()
    set_seed(seed)
    base = build_cnn_height_attacker("fresh_cnn_identity")
    # Same body as the height attacker; 5-way softmax head instead of the height output.
    logits = layers.Dense(len(PEOPLE))(base.layers[-2].output)
    cnn = Model(base.input, logits)
    cnn.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
                loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cnn.fit(X_tr, p_tr, validation_data=(X_va, p_va), epochs=ATTACKER_EPOCHS,
            batch_size=BATCH_SIZE, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                                        restore_best_weights=True)])
    return cnn


def attack_suite(R, data, seeds):
    """R: released CSI per split. Returns {attacker_name: window-level height predictions on test}
    and identity predictions."""
    stats = get_normalization(R["train"])
    Xtr, Xva, Xte = (normalize_X(R[s], stats) for s in ("train", "val", "test"))
    ytr, yva = data["train"]["y"], data["val"]["y"]
    ptr = np.array([PEOPLE.index(p) for p in data["train"]["people"]])
    pva = np.array([PEOPLE.index(p) for p in data["val"]["people"]])
    preds, ident = {}, {}

    # Same attackers as Methods A/B/C.
    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    ridge.fit(csi_features(Xtr), ytr)
    preds["ridge_meanstd"] = ridge.predict(csi_features(Xte))
    for seed in seeds:
        cnn = train_cnn_height(Xtr, ytr, Xva, yva, seed)
        preds[f"cnn_seed{seed}"] = (cnn.predict(Xte, batch_size=BATCH_SIZE, verbose=0).ravel()
                                    * HEIGHT_STD + HEIGHT_MEAN)

    # Stronger feature attackers.
    Ftr, Fte = rich_features(Xtr), rich_features(Xte)
    ridge2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 15)))
    ridge2.fit(Ftr, ytr)
    preds["ridge_rich"] = ridge2.predict(Fte)
    hgb = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)
    hgb.fit(Ftr, ytr)
    preds["boosted_trees"] = hgb.predict(Fte)
    knn = make_pipeline(StandardScaler(), PCA(50, random_state=SEED), KNeighborsRegressor(10))
    knn.fit(Ftr, ytr)
    preds["knn"] = knn.predict(Fte)

    # Identity attackers: predicted person -> that person's height.
    heights = np.array([HEIGHTS[p] for p in PEOPLE])
    logreg = make_pipeline(StandardScaler(), PCA(100, random_state=SEED),
                           LogisticRegression(max_iter=3000))
    logreg.fit(Ftr, ptr)
    ident["identity_logreg"] = logreg.predict(Fte)
    cnn_id = train_cnn_identity(Xtr, ptr, Xva, pva, seeds[0])
    ident["identity_cnn"] = cnn_id.predict(Xte, batch_size=BATCH_SIZE, verbose=0).argmax(axis=1)
    for name, pid in ident.items():
        preds[name] = heights[pid]
    return preds, ident


def block_bootstrap_ci(pred, people, rng):
    # Resample blocks of consecutive test windows within each person; 95 % CI of person MAE.
    idx = {p: np.where(people == p)[0] for p in PEOPLE}
    maes = np.empty(N_BOOT)
    for b in range(N_BOOT):
        errs = []
        for p in PEOPLE:
            ix = idx[p]
            starts = rng.integers(0, len(ix) - BOOT_BLOCK + 1, int(np.ceil(len(ix) / BOOT_BLOCK)))
            sel = np.concatenate([ix[s:s + BOOT_BLOCK] for s in starts])[:len(ix)]
            errs.append(abs(pred[sel].mean() - HEIGHTS[p]))
        maes[b] = np.mean(errs)
    return np.percentile(maes, [2.5, 97.5])
'''),
    md("## Run"),
    code(r'''# ============================================================
# MAIN: every method × every attacker, seen-people protocol + LOPO
# ============================================================

check_files()
rng = np.random.default_rng(SEED)

for config in ([] if CROSS_SETUP else CONFIGS):
    data = build_config_data(config)
    stats = get_normalization(data["train"]["X"])
    for name in ("train", "val", "test"):
        data[name]["X"] = normalize_X(data[name]["X"], stats)
    test_people = data["test"]["people"]
    pid_test = np.array([PEOPLE.index(p) for p in test_people])

    method_rows, attack_rows, person_rows = [], [], []
    for method, release in METHODS.items():
        print(f"\n=== {config} | {method} ===", flush=True)
        R = {s: release(data[s]["X"]) for s in ("train", "val", "test")}
        method_rows.append({
            "config": config, "method": method,
            "distortion": float(np.mean((R["test"] - data["test"]["X"]) ** 2)),
            "dynamic_r2": dynamic_r2(data["test"]["X"], R["test"]),
        })

        preds, ident = attack_suite(R, data, ATTACKER_SEEDS)
        for attacker, pred in preds.items():
            lo, hi = block_bootstrap_ci(pred, test_people, rng)
            row = {"config": config, "method": method, "protocol": "seen", "attacker": attacker,
                   "mae": person_mae(pred, test_people), "ci_lo": lo, "ci_hi": hi}
            if attacker in ident:
                row["id_acc"] = float(np.mean(ident[attacker] == pid_test))
            attack_rows.append(row)
            for p in PEOPLE:
                person_rows.append({"config": config, "method": method, "protocol": "seen",
                                    "attacker": attacker, "person": p, "true": HEIGHTS[p],
                                    "pred": float(pred[test_people == p].mean())})
        print({k: round(person_mae(v, test_people) * 100, 1) for k, v in preds.items()}, "cm")

        # Leave-one-person-out: the attacker never saw the person it is tested on.
        if method in LOPO_METHODS:
            lopo = {"ridge_meanstd": [], "ridge_rich": [], "cnn": []}
            for p_out in PEOPLE:
                tr = data["train"]["people"] != p_out
                va = data["val"]["people"] != p_out
                te = test_people == p_out
                Rtr, Rva, Rte = R["train"][tr], R["val"][va], R["test"][te]
                st = get_normalization(Rtr)
                Rtr, Rva, Rte = (normalize_X(x, st) for x in (Rtr, Rva, Rte))
                ytr, yva = data["train"]["y"][tr], data["val"]["y"][va]
                m1 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
                m1.fit(csi_features(Rtr), ytr)
                m2 = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 5, 15)))
                m2.fit(rich_features(Rtr), ytr)
                cnn = train_cnn_height(Rtr, ytr, Rva, yva, ATTACKER_SEEDS[0])
                lopo["ridge_meanstd"].append(float(m1.predict(csi_features(Rte)).mean()))
                lopo["ridge_rich"].append(float(m2.predict(rich_features(Rte)).mean()))
                lopo["cnn"].append(float(cnn.predict(Rte, verbose=0).mean() * HEIGHT_STD + HEIGHT_MEAN))
            true_h = np.array([HEIGHTS[p] for p in PEOPLE])
            for attacker, pr in lopo.items():
                attack_rows.append({"config": config, "method": method, "protocol": "lopo",
                                    "attacker": attacker,
                                    "mae": float(np.mean(np.abs(np.array(pr) - true_h)))})
                for p, v in zip(PEOPLE, pr):
                    person_rows.append({"config": config, "method": method, "protocol": "lopo",
                                        "attacker": attacker, "person": p, "true": HEIGHTS[p],
                                        "pred": v})
            print("LOPO:", {k: round(float(np.mean(np.abs(np.array(v) - true_h))) * 100, 1)
                            for k, v in lopo.items()}, "cm")

        pd.DataFrame(method_rows).to_csv(OUT_DIR / f"methods_{config}.csv", index=False)
        pd.DataFrame(attack_rows).to_csv(OUT_DIR / f"attacks_{config}.csv", index=False)
        pd.DataFrame(person_rows).to_csv(OUT_DIR / f"persons_{config}.csv", index=False)

print("\nSaved to", OUT_DIR)
'''),
    md(r"""## Cross-setup test (separates *person* from *recording*)

In the main test each person has **one recording per room setup**, and train/test are earlier/later
parts of that same recording. An attacker can then score well by recognising the *recording*
(its noise, drift, receiver state) rather than anything about the *person*. Here the attacker trains
on two room setups and is tested on the third: same five people, different recordings."""),
    code(r'''# ============================================================
# CROSS-SETUP: train on 2 room setups, test on the 3rd (runs only with CROSS_SETUP=1)
# ============================================================
if CROSS_SETUP:
    all_data = {}
    for config in CONFIGS:
        d = build_config_data(config)
        st = get_normalization(d["train"]["X"])
        for name in ("train", "val", "test"):
            d[name]["X"] = normalize_X(d[name]["X"], st)
        all_data[config] = d

    rows, prow = [], []
    for test_cfg in CONFIGS:
        train_cfgs = [c for c in CONFIGS if c != test_cfg]
        for method in CROSS_METHODS:
            release = METHODS[method]
            R = {s: np.concatenate([release(all_data[c][s]["X"]) for c in train_cfgs])
                 for s in ("train", "val")}
            R["test"] = release(all_data[test_cfg]["test"]["X"])
            data = {s: {k: np.concatenate([all_data[c][s][k] for c in train_cfgs])
                        for k in ("y", "people")} for s in ("train", "val")}
            data["test"] = {k: all_data[test_cfg]["test"][k] for k in ("y", "people")}
            preds, ident = attack_suite(R, data, ATTACKER_SEEDS[:1])
            test_people = data["test"]["people"]
            pid_test = np.array([PEOPLE.index(p) for p in test_people])
            for attacker, pred in preds.items():
                row = {"test_config": test_cfg, "method": method, "attacker": attacker,
                       "mae": person_mae(pred, test_people)}
                if attacker in ident:
                    row["id_acc"] = float(np.mean(ident[attacker] == pid_test))
                rows.append(row)
                for p in PEOPLE:
                    prow.append({"test_config": test_cfg, "method": method, "attacker": attacker,
                                 "person": p, "true": HEIGHTS[p], "pred": float(pred[test_people == p].mean())})
            print(test_cfg, method, {k: round(person_mae(v, test_people) * 100, 1) for k, v in preds.items()},
                  flush=True)
            pd.DataFrame(rows).to_csv(OUT_DIR / "cross_setup.csv", index=False)
            pd.DataFrame(prow).to_csv(OUT_DIR / "cross_setup_persons.csv", index=False)
'''),
]

# ======================================================================
# ANALYSIS NOTEBOOK
# ======================================================================
ana = nbformat.v4.new_notebook()
ana.metadata = base.metadata
ana.cells = [
    md(r"""# Method D (static blur): evidence

Reads what `height_static_blur.ipynb` saved for each room setup, plus the Method A/B/C results and the
second dataset (`results_height_blur/`, MC1-05/06 classroom, 7 people, presence detection).

All height errors are **person-level MAE in cm** (average prediction per person vs. true height).
**Higher = more private.** Guessing the average height = 8.0 cm (seen people)."""),
    code(r'''from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RES = Path("./height_attacker_comparison")
D = RES / "static_blur"
methods = pd.concat([pd.read_csv(p) for p in sorted(D.glob("methods_*.csv"))], ignore_index=True)
attacks = pd.concat([pd.read_csv(p) for p in sorted(D.glob("attacks_*.csv"))], ignore_index=True)
persons = pd.concat([pd.read_csv(p) for p in sorted(D.glob("persons_*.csv"))], ignore_index=True)
for df in (attacks, persons):
    for c in ("mae", "ci_lo", "ci_hi", "true", "pred"):
        if c in df:
            df[c] = df[c] * 100
CONFIGS = list(dict.fromkeys(methods["config"]))
ORDER = [m for m in ["raw", "blur_4", "blur_8", "blur_16", "blur_30", "blur_60", "blur_120",
                     "blur_241", "remove_static", "static_only"] if m in set(methods["method"])]
HEIGHTS = {"a": 173, "b": 171, "c": 158, "d": 180, "e": 188}
h = np.array(list(HEIGHTS.values()), float)
MEAN_GUESS = float(np.mean(np.abs(h - h.mean())))
LOO_GUESS = float(np.mean([abs(h[i] - np.delete(h, i).mean()) for i in range(len(h))]))
LABEL = {"raw": "raw", "remove_static": "remove\nstatic", "static_only": "static\nonly (control)"}
LABEL.update({m: f"blur {m.split('_')[1]}" for m in ORDER if m.startswith("blur_")})
print("Configs:", CONFIGS, "| mean-guess", round(MEAN_GUESS, 1), "cm | LOO mean-guess", round(LOO_GUESS, 1), "cm")
'''),
    md(r"""## 1. Headline: strongest attacker per method

For each room setup and method, the **best** (lowest-error) attacker out of all of them. Privacy must
hold against the best attacker, so this is the conservative number. Brackets: 95 % block-bootstrap CI
of that attacker's error."""),
    code(r'''seen = attacks[attacks["protocol"] == "seen"]
best = seen.loc[seen.groupby(["config", "method"])["mae"].idxmin()]
tab = best.pivot(index="method", columns="config", values="mae").reindex(ORDER)
tab["mean"] = tab.mean(axis=1)
who = best.pivot(index="method", columns="config", values="attacker").reindex(ORDER)
mv = methods.groupby("method")[["dynamic_r2", "distortion"]].mean().reindex(ORDER)
head = pd.concat([tab.round(1), mv.round(3)], axis=1)
head.to_csv(D / "headline.csv")
display(head)
print("Which attacker was strongest:")
display(who)
'''),
    md(r"""## 2. Dose-response: does more blur give more privacy?

If height lives in the fine static profile, error should rise as the band gets wider (more blur), and
`remove_static` should be at least as private, while `static_only` (the control) should leak like raw."""),
    code(r'''fig, axes = plt.subplots(1, len(CONFIGS), figsize=(5.5 * len(CONFIGS), 4.3), squeeze=False)
att_groups = {"best of all attackers": None, "same attackers as A/B/C": ["ridge_meanstd", "cnn_seed43"]}
for ax, config in zip(axes[0], CONFIGS):
    s = seen[seen["config"] == config]
    xs = np.arange(len(ORDER))
    for label, subset in att_groups.items():
        ss = s if subset is None else s[s["attacker"].isin(subset)]
        b = ss.loc[ss.groupby("method")["mae"].idxmin()].set_index("method").reindex(ORDER)
        ax.plot(xs, b["mae"], "o-" if subset is None else "s--", label=label)
        if subset is None:
            ax.fill_between(xs, b["ci_lo"], b["ci_hi"], alpha=0.2)
    ax.axhline(MEAN_GUESS, color="black", ls="--", lw=1, label="guess the average (hidden)")
    ax.axhline(s[(s["method"] == "raw")]["mae"].min(), color="gray", lw=1, label="raw, best attacker")
    ax.set_xticks(xs, [LABEL[m] for m in ORDER], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Height error (cm)  ↑ more private")
    ax.set_title(config)
axes[0][0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(D / "dose_response.png", dpi=150, bbox_inches="tight")
plt.show()
'''),
    md(r"""## 3. Every attacker, not just the best

Rows = attackers, columns = methods, averaged over the room setups. An attacker that does well
against the blur (low number) is the one to worry about."""),
    code(r'''grid = seen.groupby(["attacker", "method"])["mae"].mean().unstack().reindex(columns=ORDER)
cnn_rows = [a for a in grid.index if a.startswith("cnn_seed")]
grid.loc["cnn (mean of seeds)"] = grid.loc[cnn_rows].mean()
grid.loc["cnn (seed spread, max−min)"] = grid.loc[cnn_rows].max() - grid.loc[cnn_rows].min()
grid.round(1).to_csv(D / "all_attackers.csv")
display(grid.round(1))

ida = seen[seen["attacker"].str.startswith("identity")].groupby(["attacker", "method"])["id_acc"].mean().unstack()
print("Identity accuracy (5 people, chance = 20 %):")
display((ida.reindex(columns=ORDER) * 100).round(0))
'''),
    md(r"""## 4. Per-person predictions

If the attacker still recognises people, its per-person predictions spread out to the true heights.
If height is hidden, they collapse to the middle."""),
    code(r'''show = [m for m in ["raw", "blur_30", "blur_241", "remove_static"] if m in ORDER]
fig, axes = plt.subplots(1, len(show), figsize=(4.2 * len(show), 4), squeeze=False, sharey=True)
for ax, m in zip(axes[0], show):
    s = seen[(seen["method"] == m)]
    for config in CONFIGS:
        bst = s[s["config"] == config].sort_values("mae").iloc[0]["attacker"]
        pp = persons[(persons["config"] == config) & (persons["method"] == m) &
                     (persons["protocol"] == "seen") & (persons["attacker"] == bst)]
        ax.scatter(pp["true"], pp["pred"], label=f"{config} ({bst})", s=40)
    ax.plot([155, 190], [155, 190], color="gray", lw=1)
    ax.axhline(np.mean(h), color="black", ls="--", lw=1)
    ax.set_title(LABEL[m].replace("\n", " "))
    ax.set_xlabel("True height (cm)")
axes[0][0].set_ylabel("Best attacker's prediction (cm)")
axes[0][0].legend(fontsize=7)
plt.tight_layout()
plt.savefig(D / "per_person.png", dpi=150, bbox_inches="tight")
plt.show()
'''),
    md(r"""## 5. Leave-one-person-out (attacker never saw the person)"""),
    code(r'''lopo = attacks[attacks["protocol"] == "lopo"]
lt = lopo.groupby(["method", "attacker"])["mae"].mean().unstack()
lt["best"] = lt.min(axis=1)
lt = lt.reindex([m for m in ORDER if m in lt.index])
display(lt.round(1))
print(f"Guess-the-average for an unseen person: {LOO_GUESS:.1f} cm")
'''),
    md(r"""## 5b. Cross-setup (train on two room setups, test on the third)

Removes the "recognise the recording" shortcut: same people, different recordings."""),
    code(r'''pc = D / "cross_setup.csv"
if pc.exists():
    cs = pd.read_csv(pc)
    cs["mae"] *= 100
    ct = cs.groupby(["method", "attacker"])["mae"].mean().unstack()
    ct["best"] = ct.min(axis=1)
    display(ct.reindex([m for m in ORDER if m in ct.index]).round(1))
    ci = cs[cs["attacker"].str.startswith("identity")].groupby(["method", "attacker"])["id_acc"].mean().unstack()
    print("Cross-setup identity accuracy (chance 20 %):")
    display((ci * 100).round(0))
    print(f"Guess the average: {MEAN_GUESS:.1f} cm")
else:
    print("cross_setup.csv not found yet")
'''),
    md(r"""## 6. Against Methods A, B, C (same two attackers they were scored with)"""),
    code(r'''old = []
for stem, label in [("results_latent_z", "A (old)"), ("results_output_csi", "B (old)"),
                    ("results_residual_edit", "C, weight 1"), ("results_residual_edit_rw0.1", "C, weight 0.1"),
                    ("results_residual_edit_rw0.01", "C, weight 0.01")]:
    d = pd.read_csv(RES / f"{stem}.csv")
    d = d[d["lambda"] > 0]
    g = d.groupby("config")[["best_csi_mae", "dynamic_r2"]].mean() * [100, 1]
    old.append({"model": label, "height_cm": g["best_csi_mae"].mean(),
                "best_lambda_height_cm": (d.groupby("lambda")["best_csi_mae"].mean().max() * 100),
                "movement_kept": max(g["dynamic_r2"].mean(), 0)})
same = seen[seen["attacker"].isin(["ridge_meanstd", "cnn_seed43"])]
same = same.loc[same.groupby(["config", "method"])["mae"].idxmin()].groupby("method")["mae"].mean()
for m in ["blur_30", "blur_60", "blur_241", "remove_static"]:
    if m in same:
        old.append({"model": f"D: {LABEL[m]} (no training)".replace("\n", " "), "height_cm": same[m],
                    "best_lambda_height_cm": same[m],
                    "movement_kept": methods[methods["method"] == m]["dynamic_r2"].mean()})
cmp = pd.DataFrame(old)
cmp.to_csv(D / "vs_ABC.csv", index=False)
display(cmp.round(2))

fig, ax = plt.subplots(figsize=(6.5, 4.5))
for _, r in cmp.iterrows():
    ax.scatter(r["movement_kept"] * 100, r["height_cm"], s=70)
    ax.annotate(r["model"], (r["movement_kept"] * 100, r["height_cm"]), fontsize=8,
                xytext=(5, 3), textcoords="offset points")
raw_same = same.get("raw", np.nan)
ax.axhline(raw_same, color="gray", lw=1, label="raw CSI")
ax.axhline(MEAN_GUESS, color="black", ls="--", lw=1, label="guess the average (hidden)")
ax.set_xlabel("Movement kept (%)  → better")
ax.set_ylabel("Height error, same attackers as A/B/C (cm)  ↑ more private")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(D / "vs_ABC.png", dpi=150, bbox_inches="tight")
plt.show()
'''),
    md(r"""## 7. Second dataset: presence detection still works? (MC1-05/06, 7 people, 2 s windows)

Run by `height_privacy.py --out results_height_blur`. Here `static_coarse:k` is the same operation
(blur the static profile over bands of k of the 60 subcarrier groups; 60 = flat)."""),
    code(r'''p2 = Path("results_height_blur/results.json")
if p2.exists():
    j = json.loads(p2.read_text())
    d2 = pd.DataFrame(j["results"])[["method", "presence_bal_acc", "empty_recall", "occupied_recall",
                                    "height_seen_best_cm", "height_unseen_best_cm", "distortion_mse"]]
    print(f"Guess-the-average: seen {j['baseline_seen_cm']:.1f} cm, unseen {j['baseline_unseen_cm']:.1f} cm; presence chance 0.50")
    display(d2.round(3))
    acts = pd.DataFrame({r["method"]: r["occupied_recall_by_activity"] for r in j["results"]}).T
    print("Person detected (recall), by activity:")
    display(acts.round(2))
else:
    print("results_height_blur/ not found yet")
'''),
]

for nb in (exp, ana):
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = [], None
nbformat.write(exp, exp_path)
nbformat.write(ana, ana_path)
print("wrote", exp_path, ana_path)
