"""
EHUNAM: activity recognition BEFORE vs AFTER obfuscation.

Goal: transform CSI so that
    utility  -> activity recognition (6 classes) stays high
    privacy  -> person identity (7 people) and height become hard to infer

Every obfuscation method is evaluated the same way:

    1. Obfuscate train / val / test windows.
    2. Train a FRESH activity classifier on obfuscated train   -> utility
    3. Train a FRESH identity attacker on obfuscated train     -> privacy (ID)
    4. Train a FRESH height attacker on obfuscated train       -> privacy (height)
    5. Also re-use the models trained on raw data ("none") on the obfuscated
       test set: does a deployed raw HAR model still work, and does a naive
       attacker (trained on raw data) still work?

An "informed" attacker who retrains on obfuscated data (step 3/4) is the one
that matters for privacy claims; the naive attacker always looks better.

Identity is measured two ways:
    id_acc        chronological split of every recording (same as activity).
                  Optimistic for the attacker: train/test windows come from
                  the same recordings, so a recording fingerprint is enough.
    id_acc_xact   cross-activity: attacker trains on some activities and is
                  tested on recordings of held-out activities. It must
                  recognise the *person*, not the recording.

Methods (pass with --methods, comma separated; chain with "+"):
    none                    raw CSI (the "before")
    noise:<sigma>           additive Gaussian noise, sigma in standardized units
    static_removal          remove each window's per-subcarrier temporal mean
                            (static multipath / body "fingerprint") and scale
    static_coarse:<k>       remove the fine static profile but keep its
                            k-subcarrier band average (posture) and the
                            motion energy; k=60 keeps one overall level
    freq_pool:<k>           average subcarrier groups into bands of k
    adversarial:<lambda>    learned sanitizer x' = x + G(x), trained so an
                            activity head succeeds while identity/height
                            adversaries are confused (alternating min-max)
    e.g. static_removal+noise:0.5

Run:
    python prepare_har_data.py           # once, builds cache/ehunam_har.npz
    python privacy_har.py                # full sweep
    python privacy_har.py --quick        # smoke test
"""

import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from prepare_har_data import ACTIVITIES, ACTIVITY_NAMES, PEOPLE, HEIGHTS

tf.get_logger().setLevel("ERROR")

SEED = 42
WIN = 200              # 2 s at 100 Hz
TRAIN_STRIDE = 100     # 50 % overlap inside the train segment
EVAL_STRIDE = 100
SPLIT = (0.6, 0.2, 0.2)
XACT_HOLDOUT = ["J", "T"]   # held-out activities for the cross-activity ID test

DEFAULT_METHODS = (
    "none,"
    "noise:0.5,noise:1.0,noise:2.0,"
    "freq_pool:15,"
    "static_removal,"
    "static_coarse:15,static_coarse:60,"
    "adversarial:0.3,adversarial:1.0,adversarial:3.0"
)


# ============================================================
# DATA
# ============================================================

def load_windows(cache_path, win=WIN):
    """Chronological 60/20/20 split inside every recording, then windows.

    Windows never cross split boundaries, so train/val/test do not overlap.
    """
    d = np.load(cache_path, allow_pickle=True)
    splits = {s: {"X": [], "act": [], "pid": [], "height": [], "rec": []}
              for s in ("train", "val", "test")}

    for r, x in enumerate(d["recordings"]):
        x = x.astype(np.float32)
        n = len(x)
        a = int(n * SPLIT[0])
        b = int(n * (SPLIT[0] + SPLIT[1]))
        segments = {"train": x[:a], "val": x[a:b], "test": x[b:]}

        act = ACTIVITIES.index(str(d["activity"][r]))
        person = str(d["person"][r])
        pid = PEOPLE.index(person)

        for s, seg in segments.items():
            stride = TRAIN_STRIDE if s == "train" else EVAL_STRIDE
            starts = range(0, len(seg) - win + 1, stride)
            if len(starts) == 0:
                continue
            w = np.stack([seg[i:i + win] for i in starts])
            out = splits[s]
            out["X"].append(w)
            out["act"].append(np.full(len(w), act))
            out["pid"].append(np.full(len(w), pid))
            out["height"].append(np.full(len(w), HEIGHTS[person], dtype=np.float32))
            out["rec"].append(np.full(len(w), r))

    for s in splits:
        for k in splits[s]:
            splits[s][k] = np.concatenate(splits[s][k])

    # Standardize per subcarrier group with train statistics.
    mu = splits["train"]["X"].mean(axis=(0, 1), keepdims=True)
    sd = splits["train"]["X"].std(axis=(0, 1), keepdims=True) + 1e-6
    for s in splits:
        splits[s]["X"] = ((splits[s]["X"] - mu) / sd).astype(np.float32)

    return splits


# ============================================================
# MODELS
# ============================================================

def build_cnn(input_shape, n_out, name):
    """1-D temporal CNN: subcarrier groups are input channels."""
    inp = layers.Input(input_shape)
    x = inp
    for filters, k in ((64, 7), (96, 5), (128, 5)):
        x = layers.Conv1D(filters, k, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_out)(x)
    return Model(inp, out, name=name)


def fit_model(task, X_tr, y_tr, X_va, y_va, epochs, batch_size, verbose=0):
    """task in {'activity', 'identity', 'height'}; returns (model, scaler)."""
    tf.keras.utils.set_random_seed(SEED)

    # Re-standardize on the (possibly obfuscated) training data.
    mu = X_tr.mean(axis=(0, 1), keepdims=True)
    sd = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    scale = (mu, sd)
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd

    if task == "height":
        model = build_cnn(X_tr.shape[1:], 1, task)
        loss = tf.keras.losses.Huber()
        y_tr = (y_tr - H_MEAN) / H_STD
        y_va = (y_va - H_MEAN) / H_STD
    else:
        n = len(ACTIVITIES) if task == "activity" else len(PEOPLE)
        model = build_cnn(X_tr.shape[1:], n, task)
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss)
    model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5,
                                             restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                                 patience=3, min_lr=1e-5),
        ],
        verbose=verbose,
    )
    return model, scale


def predict(model, scale, X, task):
    mu, sd = scale
    out = model.predict((X - mu) / sd, batch_size=256, verbose=0)
    if task == "height":
        return out[:, 0] * H_STD + H_MEAN
    return out.argmax(axis=1)


H_MEAN = float(np.mean(list(HEIGHTS.values())))
H_STD = float(np.std(list(HEIGHTS.values())))


# ============================================================
# OBFUSCATION METHODS
# ============================================================

def obf_noise(X, sigma, rng):
    return X + rng.normal(0.0, sigma, size=X.shape).astype(np.float32)


def obf_static_removal(X):
    X = X - X.mean(axis=1, keepdims=True)
    return X / (X.std(axis=(1, 2), keepdims=True) + 1e-6)


def obf_static_coarse(X, k):
    """Keep temporal dynamics (incl. their energy) and only a coarse,
    band-averaged version of the static profile.

    static_removal throws away posture (stand vs seated) and motion intensity
    (jump vs walk). Here the fine-grained static fingerprint across subcarriers
    is replaced by its k-subcarrier band average, and nothing is rescaled.
    """
    static = X.mean(axis=1, keepdims=True)
    return (X - static) + obf_freq_pool(static, k)


def obf_freq_pool(X, k):
    n, t, f = X.shape
    n_bands = int(np.ceil(f / k))
    pad = n_bands * k - f
    Xp = np.pad(X, ((0, 0), (0, 0), (0, pad)), mode="edge")
    bands = Xp.reshape(n, t, n_bands, k).mean(axis=3)
    return np.repeat(bands, k, axis=2)[:, :, :f]


class AdversarialSanitizer:
    """x' = x + G(x).  G and an activity head minimise activity loss while
    pushing identity/height adversaries towards chance; the adversaries are
    trained in alternation on stop-gradient(x').

    loss_G = CE_act + lam * (CE(uniform, p_id) - log K  +  mean(h_hat^2))
             + beta * mean((x' - x)^2)
    """

    def __init__(self, input_shape, lam, beta=0.1, lr=1e-3, adv_steps=2):
        self.lam = lam
        self.beta = beta
        self.adv_steps = adv_steps
        tf.keras.utils.set_random_seed(SEED)

        self.G = self._build_generator(input_shape)
        self.act_head = build_cnn(input_shape, len(ACTIVITIES), "san_act")
        self.id_adv = build_cnn(input_shape, len(PEOPLE), "san_id")
        self.h_adv = build_cnn(input_shape, 1, "san_h")

        self.opt_g = tf.keras.optimizers.Adam(lr)
        self.opt_adv = tf.keras.optimizers.Adam(lr)
        self.ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.log_k = float(np.log(len(PEOPLE)))

    @staticmethod
    def _build_generator(input_shape):
        t, f = input_shape
        inp = layers.Input(input_shape)
        h = inp
        for _ in range(3):
            h = layers.Conv1D(96, 5, padding="same", activation="relu")(h)
        # Global branch: lets G see (and cancel) window-level static profiles.
        g = layers.GlobalAveragePooling1D()(h)
        g = layers.Dense(96, activation="relu")(g)
        g = layers.RepeatVector(t)(g)
        h = layers.Concatenate()([h, g])
        delta = layers.Conv1D(f, 1, padding="same", kernel_initializer="zeros",
                              name="delta")(h)
        out = layers.Add()([inp, delta])
        return Model(inp, out, name="sanitizer")

    @tf.function
    def _adv_step(self, x, y_id, y_h):
        x_s = tf.stop_gradient(self.G(x, training=False))
        with tf.GradientTape() as tape:
            l_id = self.ce(y_id, self.id_adv(x_s, training=True))
            h = self.h_adv(x_s, training=True)[:, 0]
            l_h = tf.reduce_mean(tf.square(h - y_h))
            loss = l_id + l_h
        vars_ = self.id_adv.trainable_variables + self.h_adv.trainable_variables
        self.opt_adv.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
        return l_id, l_h

    @tf.function
    def _gen_step(self, x, y_act, lam):
        with tf.GradientTape() as tape:
            x_s = self.G(x, training=True)
            l_act = self.ce(y_act, self.act_head(x_s, training=True))
            log_p = tf.nn.log_softmax(self.id_adv(x_s, training=False))
            l_conf = -tf.reduce_mean(log_p) - self.log_k     # 0 when p_id uniform
            h = self.h_adv(x_s, training=False)[:, 0]
            l_hconf = tf.reduce_mean(tf.square(h))            # push to mean height
            l_dist = tf.reduce_mean(tf.square(x_s - x))
            loss = l_act + lam * (l_conf + l_hconf) + self.beta * l_dist
        vars_ = self.G.trainable_variables + self.act_head.trainable_variables
        self.opt_g.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
        return l_act, l_conf, l_hconf, l_dist

    def fit(self, X, y_act, y_id, height, epochs, batch_size):
        y_h = ((height - H_MEAN) / H_STD).astype(np.float32)
        ds = (tf.data.Dataset.from_tensor_slices(
                (X, y_act.astype(np.int32), y_id.astype(np.int32), y_h))
              .shuffle(len(X), seed=SEED).batch(batch_size, drop_remainder=True))
        warmup = max(1, epochs // 4)
        for epoch in range(epochs):
            lam = tf.constant(self.lam * min(1.0, (epoch + 1) / warmup), tf.float32)
            stats = []
            t0 = time.time()
            for x, ya, yi, yh in ds:
                for _ in range(self.adv_steps):
                    l_id, l_h = self._adv_step(x, yi, yh)
                l_act, l_conf, l_hconf, l_dist = self._gen_step(x, ya, lam)
                stats.append([l_act, l_conf, l_hconf, l_dist, l_id, l_h])
            s = np.mean(np.array(stats, dtype=np.float32), axis=0)
            print(f"    sanitizer epoch {epoch + 1:2d}/{epochs}  "
                  f"act={s[0]:.3f} id_conf={s[1]:.3f} h_conf={s[2]:.3f} "
                  f"dist={s[3]:.3f} | adv id_ce={s[4]:.3f} adv h_mse={s[5]:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        return self

    def transform(self, X):
        return self.G.predict(X, batch_size=256, verbose=0).astype(np.float32)


def make_obfuscator(spec, data, args):
    """Return a function X -> X' (fitted on the train split if needed)."""
    steps = []
    for part in spec.split("+"):
        name, _, arg = part.partition(":")
        if name == "none":
            steps.append(lambda X: X)
        elif name == "noise":
            rng = np.random.default_rng(SEED)
            sigma = float(arg or 1.0)
            steps.append(lambda X, s=sigma, r=rng: obf_noise(X, s, r))
        elif name == "static_removal":
            steps.append(obf_static_removal)
        elif name == "static_coarse":
            k = int(arg or 15)
            steps.append(lambda X, k=k: obf_static_coarse(X, k))
        elif name == "freq_pool":
            k = int(arg or 15)
            steps.append(lambda X, k=k: obf_freq_pool(X, k))
        elif name == "adversarial":
            lam = float(arg or 1.0)
            # Fit on the train split after any preceding steps in the chain.
            X_fit = data["train"]["X"]
            for prev in steps:
                X_fit = prev(X_fit)
            san = AdversarialSanitizer(X_fit.shape[1:], lam=lam, beta=args.beta)
            san.fit(X_fit, data["train"]["act"], data["train"]["pid"],
                    data["train"]["height"], args.san_epochs, args.batch_size)
            steps.append(san.transform)
        else:
            raise ValueError(f"unknown method '{name}'")

    def apply(X):
        for step in steps:
            X = step(X)
        return X
    return apply


# ============================================================
# EVALUATION
# ============================================================

def evaluate(spec, data, args, raw_models):
    print("\n" + "=" * 78 + f"\nMETHOD: {spec}\n" + "=" * 78, flush=True)
    t0 = time.time()
    obf = make_obfuscator(spec, data, args)
    O = {s: obf(data[s]["X"]) for s in ("train", "val", "test")}
    tr, va, te = data["train"], data["val"], data["test"]

    distortion = float(np.mean((O["test"] - te["X"]) ** 2))
    res = {"method": spec, "distortion_mse": distortion}

    # ---------- utility: activity ----------
    m, sc = fit_model("activity", O["train"], tr["act"], O["val"], va["act"],
                      args.epochs, args.batch_size)
    pred = predict(m, sc, O["test"], "activity")
    res["act_acc"] = accuracy_score(te["act"], pred)
    res["act_f1"] = f1_score(te["act"], pred, average="macro")
    res["act_cm"] = confusion_matrix(te["act"], pred,
                                     labels=range(len(ACTIVITIES))).tolist()
    print(f"  activity  acc={res['act_acc']:.3f}  macroF1={res['act_f1']:.3f}")

    # ---------- privacy: identity (chronological) ----------
    m_id, sc_id = fit_model("identity", O["train"], tr["pid"], O["val"], va["pid"],
                            args.epochs, args.batch_size)
    res["id_acc"] = accuracy_score(te["pid"], predict(m_id, sc_id, O["test"], "identity"))
    print(f"  identity  acc={res['id_acc']:.3f}  (chance {1 / len(PEOPLE):.3f})")

    # ---------- privacy: identity (cross-activity) ----------
    hold = np.isin(np.array(ACTIVITIES)[tr["act"]], XACT_HOLDOUT)
    hold_va = np.isin(np.array(ACTIVITIES)[va["act"]], XACT_HOLDOUT)
    hold_te = np.isin(np.array(ACTIVITIES)[te["act"]], XACT_HOLDOUT)
    m_x, sc_x = fit_model("identity", O["train"][~hold], tr["pid"][~hold],
                          O["val"][~hold_va], va["pid"][~hold_va],
                          args.epochs, args.batch_size)
    res["id_acc_xact"] = accuracy_score(
        te["pid"][hold_te], predict(m_x, sc_x, O["test"][hold_te], "identity"))
    print(f"  identity (cross-activity, held out {XACT_HOLDOUT}) "
          f"acc={res['id_acc_xact']:.3f}")

    # ---------- privacy: height ----------
    m_h, sc_h = fit_model("height", O["train"], tr["height"], O["val"], va["height"],
                          args.epochs, args.batch_size)
    h_pred = predict(m_h, sc_h, O["test"], "height")
    res["height_mae_cm"] = 100 * float(np.mean(np.abs(h_pred - te["height"])))
    res["height_baseline_mae_cm"] = 100 * float(
        np.mean(np.abs(tr["height"].mean() - te["height"])))
    print(f"  height    MAE={res['height_mae_cm']:.1f} cm  "
          f"(predict-the-mean baseline {res['height_baseline_mae_cm']:.1f} cm)")

    # ---------- transfer: raw-trained models on obfuscated test ----------
    if raw_models is None:
        raw_models = {"activity": (m, sc), "identity": (m_id, sc_id)}
    ma, sa = raw_models["activity"]
    mi, si = raw_models["identity"]
    res["act_acc_raw_model"] = accuracy_score(te["act"], predict(ma, sa, O["test"], "activity"))
    res["id_acc_naive_attacker"] = accuracy_score(te["pid"], predict(mi, si, O["test"], "identity"))
    print(f"  raw HAR model on obfuscated test: acc={res['act_acc_raw_model']:.3f}   "
          f"naive (raw-trained) ID attacker: acc={res['id_acc_naive_attacker']:.3f}")
    res["seconds"] = round(time.time() - t0, 1)
    return res, raw_models


# ============================================================
# REPORTING
# ============================================================

FAMILY_COLORS = {          # fixed categorical order (reference palette)
    "none": "#2a78d6",
    "noise": "#eb6834",
    "freq_pool": "#1baf7a",
    "static_removal": "#eda100",
    "adversarial": "#e87ba4",
}
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"


def family(spec):
    return spec.split("+")[-1].split(":")[0]


def plot_tradeoff(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE)
    panels = [("id_acc_xact", "Identity attacker accuracy (cross-activity)",
               1 / len(PEOPLE), "chance"),
              ("height_mae_cm", "Height attacker MAE (cm)  → more private",
               results[0]["height_baseline_mae_cm"], "predict-mean")]
    for ax, (key, xlabel, ref, ref_label) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
        ax.text(ref, 1.0, f" {ref_label}", color=MUTED, fontsize=8,
                va="top", transform=ax.get_xaxis_transform())
        seen = set()
        for r in results:
            fam = family(r["method"])
            c = FAMILY_COLORS.get(fam, MUTED)
            ax.scatter(r[key], r["act_acc"], s=70, color=c, edgecolor=SURFACE,
                       linewidth=2, zorder=3, label=fam if fam not in seen else None)
            seen.add(fam)
        ax.margins(x=0.12, y=0.08)
        fig.canvas.draw()
        # Greedy label placement: first candidate offset that keeps the label
        # box clear of labels already placed.
        placed = []
        candidates = [(6, 4), (6, -12), (-6, 4), (-6, -12), (6, 14), (-6, 14),
                      (6, -22), (-6, -22)]
        for r in sorted(results, key=lambda r: -r["act_acc"]):
            px, py = ax.transData.transform((r[key], r["act_acc"]))
            w = 4.6 * len(r["method"]) + 4
            for dx, dy in candidates:
                x0 = px + dx * 2.2 if dx > 0 else px + dx * 2.2 - w
                y0 = py + dy * 2.2
                box = (x0, y0, x0 + w, y0 + 22)
                if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]
                       for b in placed):
                    break
            placed.append(box)
            ax.annotate(r["method"], (r[key], r["act_acc"]), fontsize=7.5,
                        color=INK2, xytext=(dx, dy), textcoords="offset points",
                        ha="left" if dx > 0 else "right")
        ax.set_xlabel(xlabel, color=INK2)
        ax.set_ylabel("Activity accuracy (fresh classifier)", color=INK2)
        ax.grid(color="#e8e7e3", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    fig.suptitle("Privacy–utility trade-off: up is better utility; "
                 "left (ID) / right (height) is better privacy",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def write_summary(results, out_dir, n_windows):
    lines = [
        "# EHUNAM activity recognition before vs after obfuscation\n",
        f"Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. "
        f"Windows (2 s): train={n_windows['train']}, val={n_windows['val']}, "
        f"test={n_windows['test']}.\n",
        "Chance: activity 16.7 %, identity 14.3 %.\n",
        "| method | act acc | act F1 | raw HAR model acc | ID acc (chrono) | "
        "ID acc (cross-act) | naive ID acc | height MAE cm | distortion |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['method']} | {r['act_acc']:.3f} | {r['act_f1']:.3f} | "
            f"{r['act_acc_raw_model']:.3f} | {r['id_acc']:.3f} | "
            f"{r['id_acc_xact']:.3f} | {r['id_acc_naive_attacker']:.3f} | "
            f"{r['height_mae_cm']:.1f} | {r['distortion_mse']:.3f} |")
    lines.append(f"\nHeight predict-the-mean baseline MAE: "
                 f"{results[0]['height_baseline_mae_cm']:.1f} cm")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default=str(ROOT / "data" / "cache" / "ehunam_har.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "dataset2_har"))
    ap.add_argument("--methods", default=DEFAULT_METHODS)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--san-epochs", type=int, default=20)
    ap.add_argument("--beta", type=float, default=0.1,
                    help="distortion weight for the adversarial sanitizer")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--quick", action="store_true",
                    help="few epochs + 3 methods, to check the pipeline runs")
    args = ap.parse_args()

    if args.quick:
        args.epochs, args.san_epochs = 3, 2
        args.methods = "none,static_removal,adversarial:1.0"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_windows(args.cache)
    n_windows = {s: len(data[s]["X"]) for s in data}
    print("Windows:", n_windows, "shape:", data["train"]["X"].shape[1:])

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if methods[0] != "none":
        methods.insert(0, "none")   # raw models are needed for transfer metrics

    results, raw_models = [], None
    for spec in methods:
        res, raw_models = evaluate(spec, data, args, raw_models)
        results.append(res)

        fields = [k for k in res if k != "act_cm"]
        with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        (out_dir / "results.json").write_text(json.dumps(
            {"activities": [ACTIVITY_NAMES[a] for a in ACTIVITIES],
             "results": results}, indent=2), encoding="utf-8")

    write_summary(results, out_dir, n_windows)
    plot_tradeoff(results, out_dir / "tradeoff.png")
    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))
    print(f"\nSaved results to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
