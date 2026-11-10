"""Builds height_attacker_residual_edit.ipynb from height_attacker_on_output_CSI.ipynb.

Only the decoder/model cells, the intro, METHOD and the comparison cells change,
so the comparison with Methods A/B stays fair.
"""
import sys
import nbformat

src, dst = sys.argv[1], sys.argv[2]
nb = nbformat.read(src, as_version=4)
cells = nb.cells


def find(text):
    hits = [i for i, c in enumerate(cells) if text in c.source]
    assert len(hits) == 1, (text, hits)
    return hits[0]


# ---------------- intro ----------------
cells[0].source = r"""# Method C (new): decoder outputs an *edit*, released CSI = original + edit

```
CSI x ──► Encoder ──► Z ──► Decoder ──► edit Δ
  │                                       │
  └──────────────── + ◄───────────────────┘
                    │
                    ▼
            x̂ = x + Δ  (released CSI) ──► GRL(λ) ──► CNN height adversary
```

This notebook is identical to `height_attacker_on_output_CSI.ipynb` (Method B) except for **one thing**:
the decoder no longer rebuilds the whole CSI window from the 64-number Z. It outputs an **edit Δ**,
and the released CSI is **x̂ = x + Δ**. The original passes straight through, so movement (the
time-varying part of the CSI) is kept unless the edit removes it.

The reconstruction loss MSE(x̂, x) is now simply ‖Δ‖², i.e. it penalises how big the edit is.
The decoder's last layer starts at zero, so training starts from "release the raw CSI".

| | A (`height_attacker_on_Z`) | B (`height_attacker_on_output_CSI`) | **C (this notebook)** |
|---|---|---|---|
| Data, splits, windows, normalization | same | same | same |
| Encoder / λ values / epochs | same | same | same |
| Decoder outputs | full CSI | full CSI | **edit Δ (x̂ = x + Δ)** |
| Training adversary reads | latent Z | released CSI x̂ | released CSI x̂ |
| Evaluation attackers | same | same | same |

Evaluation is unchanged (see Method B). The key numbers to compare with the old model are
**dynamic R²** (movement kept; 1.0 = all of it) and **best_csi_mae** (height error of a fresh
attacker on the released CSI; higher = more private, mean-height guess = 8 cm).
"""

# ---------------- settings ----------------
i = find('METHOD = "output_csi"')
cells[i].source = cells[i].source.replace('METHOD = "output_csi"', 'METHOD = "residual_edit"')
cells[i].source = cells[i].source.replace(
    '''RECON_WEIGHT = 1.0
''',
    '''# Lower = the edit is allowed to be bigger. Override with the RECON_WEIGHT env var;
# runs with a non-default weight are saved as results_residual_edit_rw<weight>.csv.
RECON_WEIGHT = float(os.environ.get("RECON_WEIGHT", "1.0"))
if RECON_WEIGHT != 1.0:
    METHOD = f"residual_edit_rw{RECON_WEIGHT:g}"
''')
assert "RECON_WEIGHT\", \"1.0\"" in cells[i].source

# ---------------- edit decoder ----------------
i = find("def build_decoder():")
cells[i].source = cells[i].source.replace(
    '''    return Model(z, output, name="decoder")
''',
    '''    return Model(z, output, name="decoder")


def build_edit_decoder():
    # Same layers as build_decoder, but the output is an edit added to the input.
    # Zero-initialised last layer: training starts from "release the raw CSI".
    z = layers.Input(shape=(LATENT_DIM,))
    x = layers.Dense(256, activation="relu")(z)
    x = layers.Dense(WINDOW_SIZE * 241 * 2, kernel_initializer="zeros")(x)
    output = layers.Reshape((WINDOW_SIZE, 241, 2), name="edit")(x)
    return Model(z, output, name="edit_decoder")
''')

# ---------------- model ----------------
i = find("def build_privacy_model(lambda_privacy):")
cells[i - 1].source = "## Training setup: the one difference from Method B"
cells[i].source = r'''# ============================================================
# COMPLETE PRIVACY MODEL  —  METHOD C: RELEASED CSI = ORIGINAL + EDIT
# (this cell is the ONLY training difference from Method B)
# ============================================================

def build_privacy_model(lambda_privacy):
    encoder = build_encoder()
    decoder = build_edit_decoder()
    # Same architecture as the fresh evaluation attacker (defined above).
    height_head = build_cnn_height_attacker(name="height_adversary")

    inputs = layers.Input(shape=(WINDOW_SIZE, 241, 2), name="csi")
    z = encoder(inputs)
    edit = decoder(z)
    # Original passes straight through; the decoder only adds an edit.
    reconstruction = layers.Add(name="released_csi")([inputs, edit])

    # Adversary reads the released CSI x̂ = x + Δ.
    reversed_csi = GradientReversal(lambda_value=lambda_privacy, name="gradient_reversal")(reconstruction)
    height = height_head(reversed_csi)

    model = Model(inputs, {"reconstruction": reconstruction, "height": height})
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss={"reconstruction": "mse", "height": "mse"},
        loss_weights={"reconstruction": RECON_WEIGHT, "height": HEIGHT_WEIGHT},
    )
    return model, encoder


# Method B's model, rebuilt only for the side-by-side picture at the end of the notebook.
def build_privacy_model_B(lambda_privacy):
    encoder = build_encoder()
    decoder = build_decoder()
    height_head = build_cnn_height_attacker(name="height_adversary")

    inputs = layers.Input(shape=(WINDOW_SIZE, 241, 2), name="csi")
    reconstruction = decoder(encoder(inputs))
    reversed_csi = GradientReversal(lambda_value=lambda_privacy, name="gradient_reversal")(reconstruction)
    height = height_head(reversed_csi)

    model = Model(inputs, {"reconstruction": reconstruction, "height": height})
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LEARNING_RATE),
        loss={"reconstruction": "mse", "height": "mse"},
        loss_weights={"reconstruction": RECON_WEIGHT, "height": HEIGHT_WEIGHT},
    )
    return model, encoder
'''

# ---------------- comparison ----------------
i = find("## Compare both methods")
cells[i].source = r"""## Compare with the old models (A and B)

Needs `height_attacker_comparison/results_latent_z.csv` and `results_output_csi.csv` from the
two earlier notebooks (already saved).

How to read it:
- **Left:** movement kept (dynamic R²) vs λ. 1.0 = all motion survives, ≈ 0 = none.
- **Middle:** the realistic attacker's best height MAE on the released CSI. Higher is more private.
  The dashed line is a mean-height guess: reaching it means height is hidden.
- **Right:** privacy vs distortion. Up and to the left is better.
"""

i = find("# METHOD A vs METHOD B")
cells[i].source = r'''# ============================================================
# OLD (A, B) vs NEW (C)
# ============================================================

LABELS = {"latent_z": "A (old): adversary on Z",
          "output_csi": "B (old): adversary on output CSI",
          "residual_edit": "C (new): original + edit, recon weight 1"}
STYLES = {"latent_z": "o:", "output_csi": "s--", "residual_edit": "D-"}
# Any recon-weight sweeps of Method C.
for path in sorted(RESULTS_DIR.glob("results_residual_edit_rw*.csv")):
    m = path.stem[len("results_"):]
    LABELS[m] = f"C (new): recon weight {m.split('_rw')[1]}"
    STYLES[m] = "D-"

frames = [pd.read_csv(RESULTS_DIR / f"results_{m}.csv")
          for m in LABELS if (RESULTS_DIR / f"results_{m}.csv").exists()]
both = pd.concat(frames, ignore_index=True)
configs = list(dict.fromkeys(both["config"]))

fig, axes = plt.subplots(len(configs), 3, figsize=(17, 4.2 * len(configs)), squeeze=False)
for row, config in zip(axes, configs):
    for method, label in LABELS.items():
        sub = both[(both["config"] == config) & (both["method"] == method)].sort_values("lambda")
        if sub.empty:
            continue
        xs = np.arange(len(sub))
        row[0].plot(xs, sub["dynamic_r2"], STYLES[method], label=label)
        row[0].set_xticks(xs, [str(l) for l in sub["lambda"]])
        row[1].plot(xs, sub["best_csi_mae"] * 100, STYLES[method], label=label)
        row[1].set_xticks(xs, [str(l) for l in sub["lambda"]])
        row[2].plot(sub["recon_mse"], sub["best_csi_mae"] * 100, STYLES[method], label=label)
        for _, r in sub.iterrows():
            row[2].annotate(f"λ={r['lambda']}", (r["recon_mse"], r["best_csi_mae"] * 100),
                            fontsize=7, xytext=(3, 3), textcoords="offset points")
    ref = both[both["config"] == config].iloc[0]
    row[0].axhline(1.0, color="gray", lw=1, label="Raw CSI (all movement)")
    row[0].set_ylim(-0.1, 1.05)
    row[0].set_ylabel("Movement kept (dynamic R²)")
    row[0].set_xlabel("Privacy strength λ")
    row[0].set_title(f"{config}: movement kept")
    for ax in row[1:]:
        ax.axhline(ref["baseline_mae"] * 100, color="black", ls="--", lw=1, label="Mean-height guess")
        ax.axhline(ref["raw_best_mae"] * 100, color="gray", lw=1, label="Raw CSI (no obfuscation)")
        ax.set_ylabel("Realistic attacker MAE (cm)  ↑ more private")
    row[1].set_xlabel("Privacy strength λ")
    row[1].set_title(f"{config}: privacy vs λ")
    row[2].set_xlabel("Distortion  MSE(x̂, x)  ← closer to original")
    row[2].set_title(f"{config}: privacy vs distortion")
    row[0].legend(fontsize=8)
    row[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "comparison_old_vs_new.png", dpi=150)
plt.show()

summary = (both.groupby(["method", "lambda"])
           [["recon_mse", "dynamic_r2", "adversary_mae", "z_mlp_mae", "best_csi_mae", "raw_best_mae"]]
           .mean().reset_index())
for c in ["adversary_mae", "z_mlp_mae", "best_csi_mae", "raw_best_mae"]:
    summary[c] = (summary[c] * 100).round(1)
summary.to_csv(RESULTS_DIR / "summary_old_vs_new.csv", index=False)
print("Averaged over configs (MAE in cm):")
display(summary.round(3))
'''

# ---------------- picture: what the released CSI looks like ----------------
cells.append(nbformat.v4.new_markdown_cell(r"""## What the released CSI looks like: old (B) vs new (C)

One test window, one config, λ = `VIS_LAMBDA`. Both models are retrained here with the same seed.
Top row: amplitude over time × subcarrier with each subcarrier's time-average removed, i.e. only the
**movement**. Bottom: one subcarrier over the 25 packets."""))
cells.append(nbformat.v4.new_code_cell(r'''VIS_CONFIG = CONFIGS[-1]
VIS_LAMBDA = 0.5 if 0.5 in LAMBDAS else LAMBDAS[-1]

vis = build_config_data(VIS_CONFIG)
vis_stats = get_normalization(vis["train"]["X"])
for name in ("train", "val", "test"):
    vis[name]["X"] = normalize_X(vis[name]["X"], vis_stats)


def train_and_release(builder):
    tf.keras.backend.clear_session()
    set_seed(SEED)
    model, _ = builder(VIS_LAMBDA)
    model.fit(
        vis["train"]["X"],
        {"reconstruction": vis["train"]["X"], "height": (vis["train"]["y"] - HEIGHT_MEAN) / HEIGHT_STD},
        validation_data=(vis["val"]["X"], {"reconstruction": vis["val"]["X"],
                                            "height": (vis["val"]["y"] - HEIGHT_MEAN) / HEIGHT_STD}),
        epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6)],
    )
    return model.predict(vis["test"]["X"], batch_size=BATCH_SIZE, verbose=0)["reconstruction"]


X_raw = vis["test"]["X"]
X_B = train_and_release(build_privacy_model_B)
X_C = train_and_release(build_privacy_model)

# Pick the test window with the most movement.
motion = (X_raw[..., 0] - X_raw[..., 0].mean(axis=1, keepdims=True)).std(axis=(1, 2))
w = int(np.argmax(motion))
sc = int(np.argmax((X_raw[w, :, :, 0] - X_raw[w, :, :, 0].mean(axis=0)).std(axis=0)))

panels = [("Raw CSI", X_raw), ("B (old): rebuilt from Z", X_B), ("C (new): original + edit", X_C)]
dyn = [X[w, :, :, 0] - X[w, :, :, 0].mean(axis=0, keepdims=True) for _, X in panels]
vmax = np.abs(dyn[0]).max()

fig, axes = plt.subplots(2, 3, figsize=(16, 7))
for ax, (title, X), d in zip(axes[0], panels, dyn):
    im = ax.imshow(d, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    r2 = dynamic_r2(X_raw[:, :, :, :1], X[:, :, :, :1]) if X is not X_raw else 1.0
    ax.set_title(f"{title}\nmovement kept = {r2:.2f}", fontsize=10)
    ax.set_xlabel("Subcarrier")
    ax.set_ylabel("Packet (time)")
fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="amplitude − time-average (normalized)")

for ax, (title, X) in zip(axes[1], panels):
    ax.plot(X_raw[w, :, sc, 0], color="gray", lw=2, label="Raw")
    if X is not X_raw:
        ax.plot(X[w, :, sc, 0], lw=1.5, label=title.split(":")[0])
    ax.set_title(f"Subcarrier {sc}")
    ax.set_xlabel("Packet (time)")
    ax.set_ylabel("Amplitude (normalized)")
    ax.legend(fontsize=8)

fig.suptitle(f"{VIS_CONFIG}, λ = {VIS_LAMBDA}, recon weight {RECON_WEIGHT:g}, test window {w}")
fig.subplots_adjust(hspace=0.45)
plt.savefig(RESULTS_DIR / f"released_csi_old_vs_new_{METHOD}.png", dpi=150, bbox_inches="tight")
plt.show()
'''))

for c in cells:
    if c.cell_type == "code":
        c.outputs = []
        c.execution_count = None

nbformat.write(nb, dst)
print("wrote", dst)
