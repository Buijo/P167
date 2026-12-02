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
    anon:<lambda>[/opts]    Method E bottleneck anonymizer (anon_sanitizer.py):
                            posture codebook (static) + VQ content bottleneck +
                            tempo jitter + adversary ensemble with resets.
                            opts: novq, coarsestatic, nostatic, noresets,
                            notempo, codes<N>, scodes<N>, k<N>, tempo<F>
                            e.g. anon:1.0/novq
    e.g. static_removal+noise:0.5

Extra privacy metrics (all attackers trained fresh on released data):
    id_acc_walk         identity from walking windows only (gait)
    gait_xsession_acc   walking identity, train session 05 -> test session 06
    id_acc_xsession     same across sessions, all activities
    feat_*              handcrafted-feature attackers (logreg / boosting / ridge)
    id_acc_best, height_mae_best_cm   worst case over all attackers (headline)

Run:
    python dataset_organizer/prepare_har_data.py   # once, builds data/cache/ehunam_har.npz
    python privacy_har.py                # full sweep
    python privacy_har.py --quick        # smoke test
"""

import argparse
import csv
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder

# anon_sanitizer imports helpers from this file; when run as a script, make
# `import privacy_har` return this module instead of executing it a second time.
if __name__ == "__main__":
    sys.modules.setdefault("privacy_har", sys.modules[__name__])

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from dataset_info import ACTIVITIES, ACTIVITY_NAMES, PEOPLE, HEIGHTS

tf.get_logger().setLevel("ERROR")

SEED = 42              # overridden by --seed (model init / training order only;
                       # the chronological data split does not depend on it)
WIN = 200              # 2 s at 100 Hz
TRAIN_STRIDE = 100     # 50 % overlap inside the train segment
EVAL_STRIDE = 100
SPLIT = (0.6, 0.2, 0.2)      # train, validation, test within each recording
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
    # The project cache uses an object array so receiver recordings can have
    # different lengths. Labels and receiver IDs share the same array index.
    d = np.load(cache_path, allow_pickle=True)
    splits = {s: {"X": [], "act": [], "pid": [], "height": [], "rec": [],
                  "cfg": [], "rx": []}
              for s in ("train", "val", "test")}

    for r, x in enumerate(d["recordings"]):
        x = x.astype(np.float32)
        n = len(x)
        # Samples are already on a 100 Hz grid, so sample indices are time cuts.
        # For 6,000 samples, the 60% and 80% cuts are at 3,600 and 4,800 samples.
        a = int(n * SPLIT[0])
        b = int(n * (SPLIT[0] + SPLIT[1]))
        segments = {"train": x[:a], "val": x[a:b], "test": x[b:]}

        act = ACTIVITIES.index(str(d["activity"][r]))
        person = str(d["person"][r])
        pid = PEOPLE.index(person)

        for s, seg in segments.items():
            stride = TRAIN_STRIDE if s == "train" else EVAL_STRIDE
            # Take only complete windows inside this segment. At the default
            # length and stride, neighboring windows share 100 samples (1 s).
            starts = range(0, len(seg) - win + 1, stride)
            if len(starts) == 0:
                continue
            w = np.stack([seg[i:i + win] for i in starts])
            out = splits[s]
            out["X"].append(w)
            # Every window inherits the labels and metadata of its source recording.
            out["act"].append(np.full(len(w), act))
            out["pid"].append(np.full(len(w), pid))
            out["height"].append(np.full(len(w), HEIGHTS[person], dtype=np.float32))
            out["rec"].append(np.full(len(w), r))
            out["cfg"].append(np.full(len(w), str(d["config"][r])))   # session: "05" / "06"
            out["rx"].append(np.full(len(w), int(d["rx"][r])))

    # Pool windows from all recordings along the example axis of each split.
    for s in splits:
        for k in splits[s]:
            splits[s][k] = np.concatenate(splits[s][k])

    # Pool training windows and time samples to get one mean and standard
    # deviation per subcarrier group. Reuse both statistics for every split.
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
    # Kernel widths are measured in time samples. Each filter spans all input
    # channels of its layer. Pooling halves the time axis after each block.
    for filters, k in ((64, 7), (96, 5), (128, 5)):
        x = layers.Conv1D(filters, k, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    # Average each feature map over time so the dense head gets one vector per window.
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(n_out)(x)
    return Model(inp, out, name=name)


def fit_model(task, X_tr, y_tr, X_va, y_va, epochs, batch_size, verbose=0):
    """task in {'activity', 'identity', 'height'}; returns (model, scaler)."""
    tf.keras.utils.set_random_seed(SEED)

    # Obfuscation can change the input scale. Fit a new scaler on the data
    # used to train this model and carry it with the model for prediction.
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

    # jit_compile=False: XLA autotuning allocates scratch memory outside TF's
    # reserved pool and intermittently fails with CUDA_ERROR_OUT_OF_MEMORY
    # (seen on WSL2 / 12 GB RTX 3080 Ti). Plain graph mode stays in the pool.
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss, jit_compile=False)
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
PERSON_HEIGHTS = np.array([HEIGHTS[p] for p in PEOPLE], dtype=np.float32)  # index = pid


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
        elif name == "anon":
            # Method E, e.g. anon:1.0 or anon:1.0/novq/codes32 (see anon_sanitizer.py)
            from anon_sanitizer import BottleneckAnonymizer, parse_options
            lam_str, *opts = (arg or "1.0").split("/")
            kw = dict(n_codes=args.anon_codes, static_k=args.anon_static_k,
                      n_static_codes=args.anon_static_codes,
                      tempo=args.anon_tempo, alpha=args.anon_alpha)
            # Options on this method override the CLI defaults for this run.
            kw.update(parse_options(opts))
            # If this method is chained, fit on the training windows after the
            # preceding transforms so the fitted model sees the same input at release.
            X_fit = data["train"]["X"]
            for prev in steps:
                X_fit = prev(X_fit)
            san = BottleneckAnonymizer(X_fit.shape[1:], lam=float(lam_str), seed=SEED, **kw)
            san.fit(X_fit, data["train"]["act"], data["train"]["pid"],
                    data["train"]["height"], args.anon_epochs, args.batch_size)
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
    reset_gpu_peak()
    obf = make_obfuscator(spec, data, args)
    # Apply the same transform to all three splits. The evaluation models below
    # train on the transformed windows with their own weights.
    O = {s: obf(data[s]["X"]) for s in ("train", "val", "test")}
    tr, va, te = data["train"], data["val"], data["test"]

    distortion = float(np.mean((O["test"] - te["X"]) ** 2))
    res = {"method": spec, "seed": SEED, "distortion_mse": distortion}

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
    id_pred = predict(m_id, sc_id, O["test"], "identity")
    res["id_acc"] = accuracy_score(te["pid"], id_pred)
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

    # ---------- privacy: height via identity (strongest attack in notebook D) ----------
    res["height_via_id_mae_cm"] = 100 * float(
        np.mean(np.abs(PERSON_HEIGHTS[id_pred] - te["height"])))
    print(f"  height via identity attacker MAE={res['height_via_id_mae_cm']:.1f} cm")

    # ---------- privacy: gait = identity from walking windows only ----------
    walk = ACTIVITIES.index("W")
    w_tr, w_va, w_te = tr["act"] == walk, va["act"] == walk, te["act"] == walk
    m_w, sc_w = fit_model("identity", O["train"][w_tr], tr["pid"][w_tr],
                          O["val"][w_va], va["pid"][w_va], args.epochs, args.batch_size)
    res["id_acc_walk"] = accuracy_score(
        te["pid"][w_te], predict(m_w, sc_w, O["test"][w_te], "identity"))
    print(f"  gait (walking windows only) identity acc={res['id_acc_walk']:.3f}")

    # ---------- privacy: cross-session identity (person, not recording) ----------
    res["gait_xsession_acc"], chance_xs = xsession_identity(O, data, args, activity="W")
    res["id_acc_xsession"], _ = xsession_identity(O, data, args, activity=None)
    res["xsession_chance"] = chance_xs
    print(f"  cross-session ({SESSIONS[0]} -> {SESSIONS[1]}) identity: "
          f"walking={res['gait_xsession_acc']:.3f}  all activities={res['id_acc_xsession']:.3f}  "
          f"(chance {chance_xs:.3f})")

    # ---------- privacy: handcrafted-feature attackers ----------
    res.update(feature_attacks(O, data))
    print(f"  feature attackers: ID logreg={res['feat_id_acc_logreg']:.3f} "
          f"hgb={res['feat_id_acc_hgb']:.3f} | height ridge={res['feat_height_mae_ridge_cm']:.1f} "
          f"hgb={res['feat_height_mae_hgb_cm']:.1f} cm")

    # Compare attacks evaluated on the same chronological test set. Walking-only,
    # cross-activity, and cross-session scores are reported separately.
    res["id_acc_best"] = max(res["id_acc"], res["feat_id_acc_logreg"], res["feat_id_acc_hgb"])
    res["height_mae_best_cm"] = min(res["height_mae_cm"], res["height_via_id_mae_cm"],
                                    res["feat_height_mae_ridge_cm"], res["feat_height_mae_hgb_cm"])
    print(f"  WORST CASE: identity acc={res['id_acc_best']:.3f}  "
          f"height MAE={res['height_mae_best_cm']:.1f} cm")

    # ---------- transfer: raw-trained models on obfuscated test ----------
    if raw_models is None:
        raw_models = {"activity": (m, sc), "identity": (m_id, sc_id)}
    ma, sa = raw_models["activity"]
    mi, si = raw_models["identity"]
    res["act_acc_raw_model"] = accuracy_score(te["act"], predict(ma, sa, O["test"], "activity"))
    res["id_acc_naive_attacker"] = accuracy_score(te["pid"], predict(mi, si, O["test"], "identity"))
    print(f"  raw HAR model on obfuscated test: acc={res['act_acc_raw_model']:.3f}   "
          f"naive (raw-trained) ID attacker: acc={res['id_acc_naive_attacker']:.3f}")
    res["gpu_peak_mb"] = gpu_peak_mb()
    res["seconds"] = round(time.time() - t0, 1)
    print(f"  GPU peak memory: {res['gpu_peak_mb']} MB   time: {res['seconds']:.0f} s")
    return res, raw_models


SESSIONS = ("05", "06")   # MC1-05 and MC1-06 (same classroom, different days)


def xsession_identity(O, data, args, activity=None):
    """Identity attacker trained on session 05 and tested on session 06, using
    only people present in both (a, b, c, e, f). Uses every split of the
    released data: 05 train+test windows for training, 05 val for early stopping.
    A recording fingerprint does not transfer across sessions, so this measures
    the person (for activity="W": the person's gait). Returns (acc, chance)."""
    splits = ("train", "val", "test")
    pid = np.concatenate([data[s]["pid"] for s in splits])
    cfg = np.concatenate([data[s]["cfg"] for s in splits])
    act = np.concatenate([data[s]["act"] for s in splits])
    part = np.concatenate([np.full(len(data[s]["pid"]), i) for i, s in enumerate(splits)])
    shared = sorted(set(pid[cfg == SESSIONS[0]]) & set(pid[cfg == SESSIONS[1]]))
    keep = np.isin(pid, shared)
    if activity is not None:
        keep &= act == ACTIVITIES.index(activity)
    i_tr = np.where(keep & (cfg == SESSIONS[0]) & (part != 1))[0]
    i_va = np.where(keep & (cfg == SESSIONS[0]) & (part == 1))[0]
    i_te = np.where(keep & (cfg == SESSIONS[1]))[0]

    X = np.concatenate([O[s] for s in splits])
    m, sc = fit_model("identity", X[i_tr], pid[i_tr], X[i_va], pid[i_va],
                      args.epochs, args.batch_size)
    acc = accuracy_score(pid[i_te], predict(m, sc, X[i_te], "identity"))
    return float(acc), 1.0 / len(shared)


def feature_attacks(O, data):
    """Attackers on handcrafted statistics (mean, std, diff-std and 0.5-3 Hz
    gait-band power per subcarrier group), like notebook D's rich_features."""
    from anon_sanitizer import stat_features_np
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression, RidgeCV
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    tr, te = data["train"], data["test"]
    F_tr = stat_features_np(O["train"])
    scaler = StandardScaler().fit(F_tr)
    F_tr = scaler.transform(F_tr)
    F_te = scaler.transform(stat_features_np(O["test"]))

    out = {}
    logreg = LogisticRegression(max_iter=2000).fit(F_tr, tr["pid"])
    out["feat_id_acc_logreg"] = accuracy_score(te["pid"], logreg.predict(F_te))
    hgb = HistGradientBoostingClassifier(max_iter=200, random_state=SEED).fit(F_tr, tr["pid"])
    out["feat_id_acc_hgb"] = accuracy_score(te["pid"], hgb.predict(F_te))
    ridge = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(F_tr, tr["height"])
    out["feat_height_mae_ridge_cm"] = 100 * float(np.mean(np.abs(ridge.predict(F_te) - te["height"])))
    hgbr = HistGradientBoostingRegressor(max_iter=200, random_state=SEED).fit(F_tr, tr["height"])
    out["feat_height_mae_hgb_cm"] = 100 * float(np.mean(np.abs(hgbr.predict(F_te) - te["height"])))
    return out


def configure_gpu(mem_gb):
    """Cap TensorFlow's GPU memory (default 10 GiB, i.e. fits a 12 GiB card).

    TF reserves its pool up front (nvidia-smi shows the reservation; the
    'Failed to allocate ... GiB' lines at start-up are TF backing off to what
    the driver can give, and are harmless). The per-method `gpu_peak_mb` is
    what the models actually used. Keras models are compiled with
    jit_compile=False (see fit_model): XLA autotuning allocates outside the
    pool and intermittently hits CUDA_ERROR_OUT_OF_MEMORY on WSL2.
    """
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        print("No GPU visible to TensorFlow: running on CPU.")
        return
    if mem_gb and mem_gb > 0:
        tf.config.set_logical_device_configuration(
            gpus[0], [tf.config.LogicalDeviceConfiguration(memory_limit=int(mem_gb * 1024))])
        print(f"GPU: {gpus[0].name}, TensorFlow memory capped at {mem_gb:g} GiB")


def reset_gpu_peak():
    try:
        tf.config.experimental.reset_memory_stats("GPU:0")
    except (ValueError, RuntimeError):
        pass


def gpu_peak_mb():
    try:
        return round(tf.config.experimental.get_memory_info("GPU:0")["peak"] / 2 ** 20, 1)
    except (ValueError, RuntimeError):
        return None


# ============================================================
# REPORTING
# ============================================================

FAMILY_COLORS = {          # fixed categorical order (reference palette)
    "none": "#2a78d6",
    "noise": "#eb6834",
    "freq_pool": "#1baf7a",
    "static_removal": "#eda100",
    "adversarial": "#e87ba4",
    "static_coarse": "#008300",   # slot 6
    "anon": "#6250d6",            # slot 7 (Method E)
}
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"


def family(spec):
    return spec.split("+")[-1].split(":")[0]


def plot_tradeoff(results, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE)
    panels = [("id_acc_best", "Identity accuracy, best of all attackers  ← more private",
               1 / len(PEOPLE), "chance"),
              ("height_mae_best_cm", "Height MAE (cm), best of all attackers  → more private",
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
    # Legend below the panels so it never covers a point or label.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK2,
               loc="lower center", ncol=len(labels))
    fig.suptitle("Privacy–utility trade-off: up is better utility; "
                 "left (ID) / right (height) is better privacy",
                 color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def write_summary(results, out_dir, n_windows):
    lines = [
        "# EHUNAM activity recognition before vs after obfuscation\n",
        f"Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. "
        f"Windows (2 s): train={n_windows['train']}, val={n_windows['val']}, "
        f"test={n_windows['test']}.\n",
        f"Chance: activity 16.7 %, identity 14.3 %, cross-session identity "
        f"{results[0]['xsession_chance'] * 100:.1f} %.\n",
        "All attackers are trained fresh on the released (obfuscated) data. "
        "**Worst case** = best attacker: identity over CNN / logistic / gradient boosting; "
        "height over CNN regressor / identity-to-height / ridge / gradient boosting.\n",
        "| method | act acc | act F1 | raw HAR model acc | **worst-case ID acc** | ID acc (chrono CNN) | "
        "ID acc (cross-act) | gait ID acc (walk only) | gait ID cross-session | "
        "ID cross-session | naive ID acc | **worst-case height MAE cm** | height MAE (CNN) cm | "
        "distortion | GPU peak MB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['method']} | {r['act_acc']:.3f} | {r['act_f1']:.3f} | "
            f"{r['act_acc_raw_model']:.3f} | **{r['id_acc_best']:.3f}** | {r['id_acc']:.3f} | "
            f"{r['id_acc_xact']:.3f} | {r['id_acc_walk']:.3f} | {r['gait_xsession_acc']:.3f} | "
            f"{r['id_acc_xsession']:.3f} | {r['id_acc_naive_attacker']:.3f} | "
            f"**{r['height_mae_best_cm']:.1f}** | {r['height_mae_cm']:.1f} | "
            f"{r['distortion_mse']:.3f} | {r['gpu_peak_mb']} |")
    lines.append(f"\nHeight predict-the-mean baseline MAE: "
                 f"{results[0]['height_baseline_mae_cm']:.1f} cm")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

def main():
    global SEED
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
    ap.add_argument("--anon-epochs", type=int, default=30,
                    help="training epochs for Method E (anon:<lambda>)")
    ap.add_argument("--anon-codes", type=int, default=64, help="Method E codebook size")
    ap.add_argument("--anon-static-k", type=int, default=15,
                    help="Method E static band width (subcarrier groups)")
    ap.add_argument("--anon-static-codes", type=int, default=16,
                    help="Method E posture codebook size (static profile)")
    ap.add_argument("--anon-tempo", type=float, default=0.1,
                    help="Method E tempo jitter amount (0.1 = +/-10 %%)")
    ap.add_argument("--anon-alpha", type=float, default=0.5,
                    help="Method E coarse fidelity weight")
    ap.add_argument("--seed", type=int, default=SEED,
                    help="random seed for every model (default 42)")
    ap.add_argument("--gpu-mem-gb", type=float, default=10.0,
                    help="cap TensorFlow GPU memory (GiB); 0 = no cap")
    ap.add_argument("--quick", action="store_true",
                    help="few epochs (+ 3 default methods unless --methods is given), "
                         "to check the pipeline runs")
    args = ap.parse_args()

    if args.quick:
        args.epochs, args.san_epochs, args.anon_epochs = 3, 2, 2
        if args.methods == DEFAULT_METHODS:
            args.methods = "none,static_removal,adversarial:1.0"

    SEED = args.seed
    configure_gpu(args.gpu_mem_gb)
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
        gc.collect()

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
