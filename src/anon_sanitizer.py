"""
Method E: bottleneck anonymizer for EHUNAM CSI (height + gait privacy).

Earlier learned sanitizers (notebooks A-C, `adversarial:` in privacy_har.py)
only fooled the one adversary they were trained against: a FRESH attacker
retrained on the released CSI still recovered identity and height. Method E
combines four pieces, each aimed at one observed leak:

    x (window, T x F)  ->  s = mean_t(x)          static multipath profile
                           d = x - s               dynamics (motion, gait)

    1. posture codebook   s  ->  Es -> VQ (16 codes) -> Ds -> s~     (v3)
                          one discrete code per window (<= 4 bits) for the
                          whole static profile, trained toward the coarse
                          band profile AND against the adversaries. (v2 used
                          a fixed freq_pool(s, k), which training cannot
                          change and which alone leaked ~0.58 identity acc.)
    2. content bottleneck d  ->  Ec -> InstanceNorm -> VQ codebook -> D -> d~
                          temporal stride x4, per-window statistics removed,
                          discrete low-capacity code: room for "which motion",
                          little room for "whose motion"
    3. tempo jitter       content code resampled in time by r ~ U(1-a, 1+a)
                          (training AND release): breaks stride cadence
    4. adversary ensemble 2 CNN + 1 handcrafted-feature identity adversaries
                          and a height CNN; one is re-initialised every
                          `reset_every` epochs and warmed up on the frozen
                          sanitizer, so the generator always faces fresh
                          attackers, like the evaluation does

    released x~ = (d~ - mean_t(d~)) + s~                   same shape as x

Generator loss:
    CE_act + lam * (mean_k[CE(uniform, p_k)] - log K + mean(h_hat^2))
           + alpha * (MSE(pool4(d~), pool4(d)) + MSE(s~, freq_pool(s, k)))
           + VQ losses                                      (alpha = 0.5)

d~ is rescaled to the window's overall RMS motion energy (one scalar).

Used from privacy_har.py as method spec  anon:<lam>[/option...]  with options
    novq          plain continuous dynamics bottleneck (no codebook)
    coarsestatic  v2: release the fixed freq_pool(s, k) instead of the posture codebook
    nostatic      release the full raw static profile
    scodes<N>     posture codebook size (default 16)
    noresets    single co-trained adversary set, never re-initialised
    notempo     no tempo jitter
    codes<N>    codebook size (default 64)
    k<N>        static band width (default 15)
    tempo<F>    tempo jitter amount (default 0.1)
"""

import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from dataset_info import ACTIVITIES, PEOPLE
from privacy_har import build_cnn, H_MEAN, H_STD, SEED as DEFAULT_SEED

FS_HZ = 100
GAIT_BAND_HZ = (0.5, 3.0)   # walking cadence / stride frequencies


# ============================================================
# TF HELPERS (also used by the evaluation's feature attacker)
# ============================================================

def tf_freq_pool(x, k, repeat=True):
    """Average groups of k adjacent subcarriers (last axis).

    repeat=True returns the same shape as x (like privacy_har.obf_freq_pool);
    repeat=False returns the band means only.
    """
    f = x.shape[-1]
    n_bands = -(-f // k)
    pad = n_bands * k - f
    if pad:
        x = tf.concat([x, tf.repeat(x[..., -1:], pad, axis=-1)], axis=-1)
    shape = tf.shape(x)
    bands = tf.reduce_mean(
        tf.reshape(x, tf.concat([shape[:-1], [n_bands, k]], axis=0)), axis=-1)
    if not repeat:
        return bands
    return tf.repeat(bands, k, axis=-1)[..., :f]


def stat_features(x):
    """Per-subcarrier summary statistics of a window batch (B, T, F) -> (B, 9F).

    mean, std, std of the first difference, and log power in each FFT bin of
    the 0.5-3 Hz gait band (6 bins for a 2 s window at 100 Hz). This mirrors the
    'rich_features' attackers of notebook D plus an explicit cadence feature.
    """
    x = tf.convert_to_tensor(x, tf.float32)
    t, f = x.shape[1], x.shape[2]
    mean = tf.reduce_mean(x, axis=1)
    std = tf.math.reduce_std(x, axis=1)
    dstd = tf.math.reduce_std(x[:, 1:] - x[:, :-1], axis=1)
    xc = tf.transpose(x - mean[:, None, :], [0, 2, 1])            # (B, F, T)
    power = tf.square(tf.abs(tf.signal.rfft(xc))) / t              # (B, F, T//2+1)
    freqs = np.fft.rfftfreq(t, 1.0 / FS_HZ)
    sel = np.where((freqs >= GAIT_BAND_HZ[0]) & (freqs <= GAIT_BAND_HZ[1]))[0]
    band = tf.math.log(tf.gather(power, sel, axis=2) + 1e-6)       # (B, F, n_sel)
    band = tf.reshape(band, [-1, f * len(sel)])
    return tf.concat([mean, std, dstd, band], axis=1)


def stat_features_np(X, batch_size=1024):
    return np.concatenate([stat_features(X[i:i + batch_size]).numpy()
                           for i in range(0, len(X), batch_size)])


class StatFeatures(layers.Layer):
    def call(self, x):
        return stat_features(x)

    def compute_output_shape(self, input_shape):
        t, f = input_shape[1], input_shape[2]
        freqs = np.fft.rfftfreq(t, 1.0 / FS_HZ)
        n_sel = int(np.sum((freqs >= GAIT_BAND_HZ[0]) & (freqs <= GAIT_BAND_HZ[1])))
        return (input_shape[0], f * (3 + n_sel))


class InstanceNormTime(layers.Layer):
    """Normalise every channel of every window over time (no affine)."""

    def call(self, h):
        mean, var = tf.nn.moments(h, axes=[1], keepdims=True)
        return (h - mean) * tf.math.rsqrt(var + 1e-5)


class VectorQuantizer(layers.Layer):
    """VQ-VAE codebook with straight-through gradients.

    Returns (quantised z with straight-through gradient, vq loss, code indices).
    """

    def __init__(self, n_codes, dim, beta=0.25, **kw):
        super().__init__(**kw)
        self.n_codes, self.dim, self.beta = n_codes, dim, beta
        self.codebook = self.add_weight(
            shape=(n_codes, dim), name="codebook", trainable=True,
            initializer=tf.keras.initializers.RandomNormal(stddev=1.0))

    def call(self, z):
        flat = tf.reshape(z, [-1, self.dim])
        # Select the nearest code using squared Euclidean distance without
        # allocating a separate difference vector for every input/code pair.
        dist = (tf.reduce_sum(flat ** 2, axis=1, keepdims=True)
                - 2.0 * tf.matmul(flat, self.codebook, transpose_b=True)
                + tf.reduce_sum(self.codebook ** 2, axis=1)[None, :])
        idx = tf.argmin(dist, axis=1)
        q = tf.reshape(tf.gather(self.codebook, idx), tf.shape(z))
        # The first loss moves codebook entries toward encoder outputs. The
        # second keeps encoder outputs near their assigned entries.
        loss = (tf.reduce_mean(tf.square(q - tf.stop_gradient(z)))
                + self.beta * tf.reduce_mean(tf.square(tf.stop_gradient(q) - z)))
        # The forward pass uses the selected code. Backpropagation treats it as z.
        q_st = z + tf.stop_gradient(q - z)
        return q_st, loss, tf.reshape(idx, tf.shape(z)[:-1])


def tempo_jitter(c, amount, rng):
    """Resample each sequence in a batch (B, L, D) in time by its own random
    factor r ~ U(1-amount, 1+amount) around the window centre (linear
    interpolation, edge-clamped). r > 1 = faster cadence."""
    length = c.shape[1]
    batch = tf.shape(c)[0]
    r = rng.uniform([batch, 1], 1.0 - amount, 1.0 + amount)
    centre = (length - 1) / 2.0
    pos = (tf.range(length, dtype=tf.float32)[None, :] - centre) * r + centre
    pos = tf.clip_by_value(pos, 0.0, length - 1.0)
    i0 = tf.floor(pos)
    w = (pos - i0)[..., None]
    i0 = tf.cast(i0, tf.int32)
    i1 = tf.minimum(i0 + 1, length - 1)
    return (tf.gather(c, i0, batch_dims=1) * (1.0 - w)
            + tf.gather(c, i1, batch_dims=1) * w)


# ============================================================
# NETWORKS
# ============================================================

def build_content_encoder(input_shape, code_dim, ch=128):
    """(T, F) dynamics -> (T/4, code_dim) content sequence."""
    inp = layers.Input(input_shape)
    h = layers.Conv1D(ch, 5, padding="same", activation="relu")(inp)
    h = layers.Conv1D(ch, 5, strides=2, padding="same", activation="relu")(h)
    h = layers.Conv1D(ch, 5, strides=2, padding="same", activation="relu")(h)
    h = InstanceNormTime()(h)
    z = layers.Conv1D(code_dim, 1)(h)
    return Model(inp, z, name="anon_encoder")


def build_decoder(code_shape, n_out, ch=128):
    """(T/4, code_dim) -> (T, F)."""
    inp = layers.Input(code_shape)
    h = layers.Conv1D(ch, 3, padding="same", activation="relu")(inp)
    h = layers.Conv1DTranspose(ch, 4, strides=2, padding="same", activation="relu")(h)
    h = layers.Conv1DTranspose(ch, 4, strides=2, padding="same", activation="relu")(h)
    h = layers.Conv1D(ch, 5, padding="same", activation="relu")(h)
    out = layers.Conv1D(n_out, 1)(h)
    return Model(inp, out, name="anon_decoder")


def build_static_encoder(n_in, dim, hidden=64):
    """(1, F) static profile -> (1, dim) posture embedding."""
    inp = layers.Input((1, n_in))
    h = layers.Dense(hidden, activation="relu")(inp)
    h = layers.Dense(hidden, activation="relu")(h)
    return Model(inp, layers.Dense(dim)(h), name="anon_static_encoder")


def build_static_decoder(dim, n_out, hidden=64):
    """(1, dim) posture code -> (1, F) released static profile."""
    inp = layers.Input((1, dim))
    h = layers.Dense(hidden, activation="relu")(inp)
    h = layers.Dense(hidden, activation="relu")(h)
    return Model(inp, layers.Dense(n_out)(h), name="anon_static_decoder")


def build_feat_mlp(input_shape, n_out, name):
    """Adversary on handcrafted statistics (incl. gait-band power)."""
    inp = layers.Input(input_shape)
    f = StatFeatures()(inp)
    f = layers.BatchNormalization()(f)
    f = layers.Dense(256, activation="relu")(f)
    f = layers.Dropout(0.2)(f)
    f = layers.Dense(128, activation="relu")(f)
    out = layers.Dense(n_out)(f)
    return Model(inp, out, name=name)


# ============================================================
# SANITIZER
# ============================================================

def parse_options(opts):
    """['novq', 'codes32', 'k30', 'tempo0.15', ...] -> kwargs."""
    kw = {}
    for o in opts:
        if o == "novq":
            kw["use_vq"] = False
        elif o == "nostatic":
            kw["static_mode"] = "raw"
        elif o == "coarsestatic":
            kw["static_mode"] = "coarse"
        elif o.startswith("scodes"):
            kw["n_static_codes"] = int(o[6:])
        elif o == "noresets":
            kw["use_resets"] = False
        elif o == "notempo":
            kw["tempo"] = 0.0
        elif o.startswith("codes"):
            kw["n_codes"] = int(o[5:])
        elif o.startswith("tempo"):
            kw["tempo"] = float(o[5:])
        elif o.startswith("k"):
            kw["static_k"] = int(o[1:])
        else:
            raise ValueError(f"unknown anon option '{o}'")
    return kw


class BottleneckAnonymizer:
    """Same interface as privacy_har.AdversarialSanitizer: fit(...), transform(X)."""

    N_ID_ADV = 3   # 2 CNN + 1 feature MLP

    def __init__(self, input_shape, lam, n_codes=64, code_dim=32, static_k=15,
                 tempo=0.1, alpha=0.5, static_mode="vq", n_static_codes=16,
                 static_dim=16, use_vq=True,
                 use_resets=True, reset_every=2, warm_steps=300, adv_steps=2,
                 lr=1e-3, seed=DEFAULT_SEED):
        self.seed = seed
        tf.keras.utils.set_random_seed(seed)
        self.input_shape = tuple(input_shape)
        t, f = self.input_shape
        assert t % 4 == 0, "window length must be divisible by 4"
        assert static_mode in ("vq", "coarse", "raw"), static_mode
        self.lam, self.alpha = lam, alpha
        self.n_codes, self.static_k, self.tempo = n_codes, static_k, tempo
        self.static_mode, self.n_static_codes = static_mode, n_static_codes
        self.use_vq, self.use_resets = use_vq, use_resets
        self.reset_every, self.warm_steps, self.adv_steps = reset_every, warm_steps, adv_steps
        self.lr = lr
        self.log_k = float(np.log(len(PEOPLE)))
        self.ce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
        self.rng = tf.random.Generator.from_seed(seed)
        self.np_rng = np.random.default_rng(seed)

        # Generator: encoder, codebook, decoder, and an activity head.
        self.enc = build_content_encoder(self.input_shape, code_dim)
        self.vq = VectorQuantizer(n_codes, code_dim) if use_vq else None
        self.dec = build_decoder((t // 4, code_dim), f)
        self.act_head = build_cnn(self.input_shape, len(ACTIVITIES), "anon_act")
        self.gen_vars = (self.enc.trainable_variables + self.dec.trainable_variables
                         + (self.vq.trainable_variables if use_vq else [])
                         + self.act_head.trainable_variables)
        # v3: the static profile goes through a small learned posture codebook,
        # so the adversarial loss can act on it (a fixed band average cannot be
        # changed by training and alone leaks ~0.58 identity accuracy).
        if static_mode == "vq":
            self.s_enc = build_static_encoder(f, static_dim)
            self.s_vq = VectorQuantizer(n_static_codes, static_dim, name="static_codebook")
            self.s_dec = build_static_decoder(static_dim, f)
            self.gen_vars += (self.s_enc.trainable_variables + self.s_vq.trainable_variables
                              + self.s_dec.trainable_variables)
        self.opt_g = tf.keras.optimizers.Adam(lr)
        self.opt_g.build(self.gen_vars)

        # Adversaries: indices 0..N_ID_ADV-1 identity, last one height.
        self.advs = [self._new_adversary(i) for i in range(self.N_ID_ADV + 1)]
        self.adv_opts = [self._new_opt(a) for a in self.advs]
        self._compile_steps()

    # ---------- adversaries ----------

    def _new_adversary(self, i):
        if i == self.N_ID_ADV:
            return build_cnn(self.input_shape, 1, "anon_adv_height")
        if i == self.N_ID_ADV - 1:
            return build_feat_mlp(self.input_shape, len(PEOPLE), "anon_adv_id_feat")
        return build_cnn(self.input_shape, len(PEOPLE), f"anon_adv_id_cnn{i}")

    def _new_opt(self, model):
        opt = tf.keras.optimizers.Adam(self.lr)
        opt.build(model.trainable_variables)
        return opt

    def _reset_adversary(self, i):
        """Fresh weights + optimizer for identity adversary i (and the height
        adversary together with CNN 0)."""
        targets = [i] + ([self.N_ID_ADV] if i == 0 else [])
        for j in targets:
            self.advs[j] = self._new_adversary(j)
            self.adv_opts[j] = self._new_opt(self.advs[j])
        # New tf.functions so the traces pick up the new variables.
        self._compile_steps()
        return targets

    # ---------- forward / steps ----------

    def _compile_steps(self):
        self._adv_step = tf.function(self._adv_step_impl)
        self._gen_step = tf.function(self._gen_step_impl)
        self._release = tf.function(lambda x: self._forward(x, training=False)["x"])

    def _static_path(self, s):
        """Static profile (B, 1, F) -> released static, VQ loss, fidelity loss, codes."""
        coarse = tf_freq_pool(s, self.static_k)
        zero = tf.constant(0.0)
        no_idx = tf.zeros([tf.shape(s)[0], 1], tf.int64)
        if self.static_mode == "raw":
            return s, zero, zero, no_idx
        if self.static_mode == "coarse":
            return coarse, zero, zero, no_idx
        q, vq_loss, idx = self.s_vq(self.s_enc(s))
        static = self.s_dec(q)
        # Pull toward the coarse band profile (posture level), not the fine one.
        fid = tf.reduce_mean(tf.square(static - coarse))
        return static, vq_loss, fid, idx

    def _forward(self, x, training):
        # Separate the mean of each subcarrier group from its changes over time.
        s = tf.reduce_mean(x, axis=1, keepdims=True)
        d = x - s
        z = self.enc(d, training=training)
        if self.use_vq:
            q, vq_loss, idx = self.vq(z)
        else:
            q, vq_loss, idx = z, tf.constant(0.0), tf.zeros(tf.shape(z)[:-1], tf.int64)
        # Apply tempo jitter during both training and release when enabled.
        if self.tempo > 0:
            q = tempo_jitter(q, self.tempo, self.rng)
        d_hat = self.dec(q, training=training)
        # The static path sets the released temporal mean, including in ablations.
        d_hat = d_hat - tf.reduce_mean(d_hat, axis=1, keepdims=True)
        # Match each window's overall motion energy (one scalar per window:
        # jump vs stand intensity) so the release stays on the CSI scale.
        rms_d = tf.sqrt(tf.reduce_mean(tf.square(d), axis=[1, 2], keepdims=True) + 1e-6)
        rms_h = tf.sqrt(tf.reduce_mean(tf.square(d_hat), axis=[1, 2], keepdims=True) + 1e-6)
        d_hat = d_hat * (rms_d / rms_h)
        static, s_vq_loss, s_fid, s_idx = self._static_path(s)
        return {"x": d_hat + static, "vq_loss": vq_loss + s_vq_loss, "d": d,
                "d_hat": d_hat, "idx": idx, "s_fid": s_fid, "s_idx": s_idx}

    def _adv_step_impl(self, x, y_id, y_h):
        # Stop gradients at the release so this step only trains the adversaries.
        x_s = tf.stop_gradient(self._forward(x, training=False)["x"])
        accs = []
        for i in range(self.N_ID_ADV):
            adv = self.advs[i]
            with tf.GradientTape() as tape:
                logits = adv(x_s, training=True)
                loss = self.ce(y_id, logits)
            grads = tape.gradient(loss, adv.trainable_variables)
            self.adv_opts[i].apply_gradients(zip(grads, adv.trainable_variables))
            accs.append(tf.reduce_mean(tf.cast(
                tf.equal(tf.argmax(logits, axis=1, output_type=tf.int32), y_id), tf.float32)))
        h_adv = self.advs[self.N_ID_ADV]
        with tf.GradientTape() as tape:
            l_h = tf.reduce_mean(tf.square(h_adv(x_s, training=True)[:, 0] - y_h))
        grads = tape.gradient(l_h, h_adv.trainable_variables)
        self.adv_opts[self.N_ID_ADV].apply_gradients(zip(grads, h_adv.trainable_variables))
        return tf.stack(accs), l_h

    def _gen_step_impl(self, x, y_act, lam):
        with tf.GradientTape() as tape:
            out = self._forward(x, training=True)
            x_s, vq_loss, d, d_hat = out["x"], out["vq_loss"], out["d"], out["d_hat"]
            l_act = self.ce(y_act, self.act_head(x_s, training=True))
            # Pass gradients through the adversaries while holding their weights
            # fixed. This term favors uniform identity predictions.
            l_conf = tf.add_n([
                -tf.reduce_mean(tf.nn.log_softmax(self.advs[i](x_s, training=False)))
                - self.log_k for i in range(self.N_ID_ADV)]) / self.N_ID_ADV
            h = self.advs[self.N_ID_ADV](x_s, training=False)[:, 0]
            l_hconf = tf.reduce_mean(tf.square(h))          # push to mean height
            # Compare band averages to preserve coarse motion patterns.
            l_fid = tf.reduce_mean(tf.square(
                tf_freq_pool(d_hat, 4, repeat=False) - tf_freq_pool(d, 4, repeat=False)))
            loss = (l_act + lam * (l_conf + l_hconf)
                    + self.alpha * (l_fid + out["s_fid"]) + vq_loss)
        grads = tape.gradient(loss, self.gen_vars)
        self.opt_g.apply_gradients(zip(grads, self.gen_vars))
        return (l_act, l_conf, l_hconf, l_fid + out["s_fid"], vq_loss,
                out["idx"], out["s_idx"])

    def _warm(self, ds, steps):
        """Adversary-only training on the frozen sanitizer."""
        n = 0
        while n < steps:
            for x, _, yi, yh in ds:
                self._adv_step(x, yi, yh)
                n += 1
                if n >= steps:
                    break

    def _restart_dead_codes(self, vq, counts, z):
        """Re-seed unused codes of `vq` with random encoder outputs z (N, dim)."""
        dead = np.where(counts == 0)[0]
        if len(dead) == 0:
            return 0
        pick = self.np_rng.choice(len(z), len(dead), replace=len(z) < len(dead))
        cb = vq.codebook.numpy()
        cb[dead] = z[pick] + 0.01 * self.np_rng.standard_normal((len(dead), vq.dim))
        vq.codebook.assign(cb.astype(np.float32))
        return len(dead)

    def _restart_all(self, counts, s_counts, x):
        notes = []
        s = tf.reduce_mean(x, axis=1, keepdims=True)
        if self.use_vq:
            z = self.enc(x - s, training=False).numpy().reshape(-1, self.vq.dim)
            r = self._restart_dead_codes(self.vq, counts, z)
            notes.append(f"codes {int(np.sum(counts > 0))}/{self.n_codes} (restart {r})")
        if self.static_mode == "vq":
            z = self.s_enc(s, training=False).numpy().reshape(-1, self.s_vq.dim)
            r = self._restart_dead_codes(self.s_vq, s_counts, z)
            notes.append(f"posture codes {int(np.sum(s_counts > 0))}/{self.n_static_codes} "
                         f"(restart {r})")
        return " " + " ".join(notes) if notes else ""

    # ---------- public API ----------

    def fit(self, X, y_act, y_id, height, epochs, batch_size):
        # A zero prediction in standardized units corresponds to mean height.
        y_h = ((height - H_MEAN) / H_STD).astype(np.float32)
        ds = (tf.data.Dataset.from_tensor_slices(
                (X.astype(np.float32), y_act.astype(np.int32),
                 y_id.astype(np.int32), y_h))
              .shuffle(len(X), seed=self.seed).batch(batch_size, drop_remainder=True)
              .prefetch(2))
        # Give adversaries a head start before the alternating updates.
        self._warm(ds, self.warm_steps)
        warmup = max(1, epochs // 4)
        for epoch in range(epochs):
            t0 = time.time()
            note = ""
            if self.use_resets and epoch > 0 and epoch % self.reset_every == 0:
                k = (epoch // self.reset_every - 1) % self.N_ID_ADV
                reset = self._reset_adversary(k)
                self._warm(ds, self.warm_steps)
                note = f" reset adv {reset}"
            # Ramp up the privacy penalty during the first quarter of training.
            lam = tf.constant(self.lam * min(1.0, (epoch + 1) / warmup), tf.float32)
            stats, accs = [], []
            counts = np.zeros(self.n_codes, dtype=np.int64)
            s_counts = np.zeros(self.n_static_codes, dtype=np.int64)
            for x, ya, yi, yh in ds:
                for _ in range(self.adv_steps):
                    acc, l_h = self._adv_step(x, yi, yh)
                l_act, l_conf, l_hconf, l_fid, l_vq, idx, s_idx = self._gen_step(x, ya, lam)
                stats.append([l_act, l_conf, l_hconf, l_fid, l_vq, l_h])
                accs.append(acc.numpy())
                if self.use_vq:
                    counts += np.bincount(idx.numpy().ravel(), minlength=self.n_codes)
                if self.static_mode == "vq":
                    s_counts += np.bincount(s_idx.numpy().ravel(), minlength=self.n_static_codes)
            code_note = self._restart_all(counts, s_counts, x)
            s = np.mean(np.array(stats, dtype=np.float32), axis=0)
            a = np.mean(np.array(accs), axis=0)
            print(f"    anon epoch {epoch + 1:2d}/{epochs} act={s[0]:.3f} "
                  f"id_conf={s[1]:.3f} h_conf={s[2]:.3f} fid={s[3]:.3f} vq={s[4]:.3f} "
                  f"| adv id acc [{', '.join(f'{v:.2f}' for v in a)}] adv h_mse={s[5]:.3f}"
                  f"{code_note}{note} ({time.time() - t0:.0f}s)", flush=True)
        return self

    def transform(self, X, batch_size=256):
        out = [self._release(tf.convert_to_tensor(X[i:i + batch_size], tf.float32)).numpy()
               for i in range(0, len(X), batch_size)]
        return np.concatenate(out).astype(np.float32)
