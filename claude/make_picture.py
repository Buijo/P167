"""Clean side-by-side picture for the deck: raw vs B (old) vs C at recon weights 1 and 0.1.
Reuses the notebook's own definitions (setup → evaluation cells) so nothing is re-implemented."""
import sys
import nbformat
import matplotlib
matplotlib.use("Agg")

nb = nbformat.read(sys.argv[1], as_version=4)
code = []
for c in nb.cells:
    if c.cell_type != "code":
        continue
    if "def run_experiment" in c.source:
        break
    code.append(c.source)
g = {"__name__": "__main__"}
exec("\n\n".join(code), g)
exec(r'''
import matplotlib.pyplot as plt
VIS_CONFIG, VIS_LAMBDA = "MC1_04", 0.5
vis = build_config_data(VIS_CONFIG)
st = get_normalization(vis["train"]["X"])
for n in ("train", "val", "test"):
    vis[n]["X"] = normalize_X(vis[n]["X"], st)

def train_and_release(builder, recon_weight):
    global RECON_WEIGHT
    RECON_WEIGHT = recon_weight
    tf.keras.backend.clear_session(); set_seed(SEED)
    model, _ = builder(VIS_LAMBDA)
    y = lambda s: (vis[s]["y"] - HEIGHT_MEAN) / HEIGHT_STD
    model.fit(vis["train"]["X"], {"reconstruction": vis["train"]["X"], "height": y("train")},
              validation_data=(vis["val"]["X"], {"reconstruction": vis["val"]["X"], "height": y("val")}),
              epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6)])
    return model.predict(vis["test"]["X"], batch_size=BATCH_SIZE, verbose=0)["reconstruction"]

X = vis["test"]["X"]
panels = [("Raw CSI", X),
          ("B (old): rebuilt from Z", train_and_release(build_privacy_model_B, 1.0)),
          ("C: original + edit (weight 1)", train_and_release(build_privacy_model, 1.0)),
          ("C: original + edit (weight 0.1)", train_and_release(build_privacy_model, 0.1))]
motion = (X[..., 0] - X[..., 0].mean(axis=1, keepdims=True)).std(axis=(1, 2))
w = int(np.argmax(motion))
sc = int(np.argmax((X[w, :, :, 0] - X[w, :, :, 0].mean(axis=0)).std(axis=0)))
dyn = [P[w, :, :, 0] - P[w, :, :, 0].mean(axis=0, keepdims=True) for _, P in panels]
vmax = np.abs(dyn[0]).max()

fig = plt.figure(figsize=(16, 7.2))
gs = fig.add_gridspec(2, 5, width_ratios=[1, 1, 1, 1, 0.05], hspace=0.5, wspace=0.3)
for k, ((t, P), d) in enumerate(zip(panels, dyn)):
    ax = fig.add_subplot(gs[0, k])
    im = ax.imshow(d, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    r2 = 1.0 if k == 0 else dynamic_r2(X[..., :1], P[..., :1])
    ax.set_title(f"{t}\nmovement kept = {max(r2, 0):.0%}", fontsize=11)
    ax.set_xlabel("Subcarrier"); ax.set_ylabel("Packet (time)")
    ax2 = fig.add_subplot(gs[1, k])
    ax2.plot(X[w, :, sc, 0], color="gray", lw=2.5, label="Raw")
    if k:
        ax2.plot(P[w, :, sc, 0], color="tab:blue", lw=1.5, label=t.split(":")[0] + ("" if k == 1 else t[t.find("(") - 1:]))
    ax2.set_title(f"Subcarrier {sc} over time", fontsize=11)
    ax2.set_xlabel("Packet (time)"); ax2.set_ylabel("Amplitude (normalized)")
    ax2.legend(fontsize=9, loc="lower right")
cax = fig.add_subplot(gs[0, 4])
fig.colorbar(im, cax=cax, label="movement (amplitude − time average)")
fig.suptitle(f"One test window, room setup {VIS_CONFIG}, λ = {VIS_LAMBDA}", fontsize=13)
fig.savefig(RESULTS_DIR / "released_csi_raw_B_C.png", dpi=150, bbox_inches="tight")
print("saved", RESULTS_DIR / "released_csi_raw_B_C.png")
''', g)
