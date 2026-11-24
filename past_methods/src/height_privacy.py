"""
EHUNAM: keep "a person is there" detectable while hiding the person's height.

Data: MC1-05 + MC1-06 (Classroom, 80 MHz, 4 Rx)
    occupied  = single-person HAR recordings, people a-g (cache/ehunam_har.npz)
    empty     = empty-room recordings of the same room/receivers (cache/ehunam_empty.npz)
Heights: Table 7 of the EHUNAM paper (Scientific Data, 2025), self-reported.

For every obfuscation method:
    utility   presence detection (empty vs occupied), fresh CNN on obfuscated data
    privacy   height attackers trained on obfuscated data, two protocols:
      seen    attacker trains on the first 60 % of every person's recordings and
              predicts the last 20 %. Optimistic for the attacker: recognising the
              person is enough, because each person has one height.
      unseen  leave-one-person-out: attacker trains on 6 people, predicts the 7th.
              This is the honest test of "height can be predicted from CSI".
      Two attackers per protocol (CNN, Ridge on per-subcarrier mean/std); the
      better one is reported, because privacy must hold against the best attacker.

Methods (--methods, comma separated, "+" chains):
    none, noise:<sigma>, freq_pool:<k>, static_removal, static_coarse:<k>,
    adversarial:<lambda>   learned sanitizer x' = x + G(x): a presence head must
                           succeed while height + identity adversaries are pushed
                           to chance (identity too, since each person has one height)

Run:
    python prepare_har_data.py            # once
    python prepare_har_data.py --empty    # once
    python height_privacy.py --quick      # pipeline check
    python height_privacy.py              # full sweep (~1.5 h on CPU)
"""

import argparse
import csv
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder

import numpy as np
import tensorflow as tf
from sklearn.linear_model import RidgeCV
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prepare_har_data import ACTIVITIES, HEIGHTS, PEOPLE
from privacy_har import (EVAL_STRIDE, SEED, SPLIT, TRAIN_STRIDE, WIN,
                         AdversarialSanitizer, build_cnn, obf_freq_pool,
                         obf_noise, obf_static_coarse, obf_static_removal)

tf.get_logger().setLevel("ERROR")

DEFAULT_METHODS = (
    "none,noise:1.0,freq_pool:15,static_removal,static_coarse:60,"
    "adversarial:1.0,adversarial:3.0"
)
ACT_NAMES = {"W": "walk", "J": "jump", "S": "stand", "F": "lie down",
             "G": "sit/stand up", "T": "seated", "E": "empty"}


# ============================================================
# DATA
# ============================================================

def load_windows(har_cache, empty_cache, win=WIN):
    """Chronological 60/20/20 split inside every recording, then 2 s windows.

    Per window: X, present (0 empty / 1 occupied), pid (-1 for empty),
    height (nan for empty), activity code, recording id.
    """
    splits = {s: {k: [] for k in ("X", "present", "pid", "height", "act", "rec")}
              for s in ("train", "val", "test")}
    rec_id = 0
    for path in (har_cache, empty_cache):
        d = np.load(path, allow_pickle=True)
        for r, x in enumerate(d["recordings"]):
            x = x.astype(np.float32)
            person, act = str(d["person"][r]), str(d["activity"][r])
            present = person != "-"
            n = len(x)
            a, b = int(n * SPLIT[0]), int(n * (SPLIT[0] + SPLIT[1]))
            for s, seg in {"train": x[:a], "val": x[a:b], "test": x[b:]}.items():
                stride = TRAIN_STRIDE if s == "train" else EVAL_STRIDE
                starts = range(0, len(seg) - win + 1, stride)
                if len(starts) == 0:
                    continue
                w = np.stack([seg[i:i + win] for i in starts])
                o = splits[s]
                o["X"].append(w)
                o["present"].append(np.full(len(w), int(present)))
                o["pid"].append(np.full(len(w), PEOPLE.index(person) if present else -1))
                o["height"].append(np.full(len(w), HEIGHTS[person] if present else np.nan,
                                           dtype=np.float32))
                o["act"].append(np.full(len(w), act))
                o["rec"].append(np.full(len(w), rec_id))
            rec_id += 1

    for s in splits:
        for k in splits[s]:
            splits[s][k] = np.concatenate(splits[s][k])

    mu = splits["train"]["X"].mean(axis=(0, 1), keepdims=True)
    sd = splits["train"]["X"].std(axis=(0, 1), keepdims=True) + 1e-6
    for s in splits:
        splits[s]["X"] = ((splits[s]["X"] - mu) / sd).astype(np.float32)
    return splits


# ============================================================
# MODELS
# ============================================================

def standardize(X_fit, *others):
    mu = X_fit.mean(axis=(0, 1), keepdims=True)
    sd = X_fit.std(axis=(0, 1), keepdims=True) + 1e-6
    return [(X - mu) / sd for X in (X_fit, *others)]


def train_cnn(kind, X_tr, y_tr, X_va, y_va, args, class_weight=None):
    """kind 'presence' (2 classes) or 'height' (regression, metres)."""
    tf.keras.utils.set_random_seed(SEED)
    X_tr, X_va = standardize(X_tr, X_va)
    if kind == "height":
        h_mu, h_sd = float(np.mean(y_tr)), float(np.std(y_tr)) + 1e-6
        y_tr, y_va = (y_tr - h_mu) / h_sd, (y_va - h_mu) / h_sd
        model = build_cnn(X_tr.shape[1:], 1, "height")
        loss = tf.keras.losses.Huber()
    else:
        model = build_cnn(X_tr.shape[1:], 2, "presence")
        loss = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=loss)
    model.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=args.epochs,
              batch_size=args.batch_size, class_weight=class_weight, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                             monitor="val_loss", patience=args.patience,
                             restore_best_weights=True),
                         tf.keras.callbacks.ReduceLROnPlateau(
                             monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5)])
    return model, (X_tr, X_va), (h_mu, h_sd) if kind == "height" else None


def summary_features(X):
    """Per-subcarrier mean and std over time: the static profile + motion energy."""
    return np.concatenate([X.mean(axis=1), X.std(axis=1)], axis=1)


def height_attack(O_tr, h_tr, O_va, h_va, O_te, args):
    """Train CNN + Ridge height attackers; return their window predictions on O_te."""
    model, _, (h_mu, h_sd) = train_cnn("height", O_tr, h_tr, O_va, h_va, args)
    _, _, X_te = standardize(O_tr, O_va, O_te)
    cnn = model.predict(X_te, batch_size=256, verbose=0)[:, 0] * h_sd + h_mu

    ridge = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    ridge.fit(summary_features(np.concatenate([O_tr, O_va])), np.concatenate([h_tr, h_va]))
    rdg = ridge.predict(summary_features(O_te))
    return {"cnn": cnn, "ridge": rdg}


def person_mae_cm(pred, pid):
    """Mean prediction per person, then mean absolute error over people."""
    errs = [abs(pred[pid == p].mean() - HEIGHTS[PEOPLE[p]]) for p in np.unique(pid)]
    return 100 * float(np.mean(errs))


# ============================================================
# OBFUSCATION
# ============================================================

class PresenceSanitizer(AdversarialSanitizer):
    """x' = x + G(x). Utility head = presence; adversaries = height and identity,
    applied only to occupied windows (empty windows have no person)."""

    def __init__(self, input_shape, lam, beta=0.1, lr=1e-3, adv_steps=2):
        super().__init__(input_shape, lam, beta, lr, adv_steps)
        self.act_head = build_cnn(input_shape, 2, "san_presence")

    @tf.function
    def _adv_step(self, x, y_id, y_h, m):
        x_s = tf.stop_gradient(self.G(x, training=False))
        with tf.GradientTape() as tape:
            l_id = self.ce(y_id, self.id_adv(x_s, training=True), sample_weight=m)
            h = self.h_adv(x_s, training=True)[:, 0]
            l_h = tf.reduce_sum(m * tf.square(h - y_h)) / (tf.reduce_sum(m) + 1e-6)
            loss = l_id + l_h
        vars_ = self.id_adv.trainable_variables + self.h_adv.trainable_variables
        self.opt_adv.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
        return l_id, l_h

    @tf.function
    def _gen_step(self, x, y_pres, m, lam):
        with tf.GradientTape() as tape:
            x_s = self.G(x, training=True)
            l_util = self.ce(y_pres, self.act_head(x_s, training=True))
            msum = tf.reduce_sum(m) + 1e-6
            log_p = tf.nn.log_softmax(self.id_adv(x_s, training=False))
            l_conf = tf.reduce_sum(m * -tf.reduce_mean(log_p, axis=1)) / msum - self.log_k
            h = self.h_adv(x_s, training=False)[:, 0]
            l_hconf = tf.reduce_sum(m * tf.square(h)) / msum
            l_dist = tf.reduce_mean(tf.square(x_s - x))
            loss = l_util + lam * (l_conf + l_hconf) + self.beta * l_dist
        vars_ = self.G.trainable_variables + self.act_head.trainable_variables
        self.opt_g.apply_gradients(zip(tape.gradient(loss, vars_), vars_))
        return l_util, l_conf, l_hconf, l_dist

    def fit(self, X, present, pid, height, epochs, batch_size):
        h_mu, h_sd = np.nanmean(height), np.nanstd(height)
        y_h = np.nan_to_num((height - h_mu) / h_sd).astype(np.float32)
        m = present.astype(np.float32)
        ds = (tf.data.Dataset.from_tensor_slices(
                (X, present.astype(np.int32), np.maximum(pid, 0).astype(np.int32), y_h, m))
              .shuffle(len(X), seed=SEED).batch(batch_size, drop_remainder=True))
        warmup = max(1, epochs // 4)
        for epoch in range(epochs):
            lam = tf.constant(self.lam * min(1.0, (epoch + 1) / warmup), tf.float32)
            stats, t0 = [], time.time()
            for x, yp, yi, yh, mm in ds:
                for _ in range(self.adv_steps):
                    l_id, l_h = self._adv_step(x, yi, yh, mm)
                l_util, l_conf, l_hconf, l_dist = self._gen_step(x, yp, mm, lam)
                stats.append([l_util, l_conf, l_hconf, l_dist, l_id, l_h])
            s = np.mean(np.array(stats, dtype=np.float32), axis=0)
            print(f"    sanitizer epoch {epoch + 1:2d}/{epochs}  presence={s[0]:.3f} "
                  f"id_conf={s[1]:.3f} h_conf={s[2]:.3f} dist={s[3]:.3f} | "
                  f"adv id_ce={s[4]:.3f} adv h_mse={s[5]:.3f} ({time.time() - t0:.0f}s)",
                  flush=True)
        return self


def make_obfuscator(spec, data, args):
    steps = []
    for part in spec.split("+"):
        name, _, arg = part.partition(":")
        if name == "none":
            steps.append(lambda X: X)
        elif name == "noise":
            rng = np.random.default_rng(SEED)
            steps.append(lambda X, s=float(arg or 1.0), r=rng: obf_noise(X, s, r))
        elif name == "static_removal":
            steps.append(obf_static_removal)
        elif name == "static_coarse":
            steps.append(lambda X, k=int(arg or 60): obf_static_coarse(X, k))
        elif name == "freq_pool":
            steps.append(lambda X, k=int(arg or 15): obf_freq_pool(X, k))
        elif name == "adversarial":
            X_fit = data["train"]["X"]
            for prev in steps:
                X_fit = prev(X_fit)
            tr = data["train"]
            san = PresenceSanitizer(X_fit.shape[1:], lam=float(arg or 1.0), beta=args.beta)
            san.fit(X_fit, tr["present"], tr["pid"], tr["height"],
                    args.san_epochs, args.batch_size)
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

def evaluate(spec, data, args):
    print("\n" + "=" * 78 + f"\nMETHOD: {spec}\n" + "=" * 78, flush=True)
    t0 = time.time()
    obf = make_obfuscator(spec, data, args)
    O = {s: obf(data[s]["X"]) for s in ("train", "val", "test")}
    tr, va, te = data["train"], data["val"], data["test"]
    res = {"method": spec,
           "distortion_mse": float(np.mean((O["test"] - te["X"]) ** 2))}

    # ---------- utility: presence ----------
    n_occ, n_emp = int(tr["present"].sum()), int((1 - tr["present"]).sum())
    cw = {0: (n_occ + n_emp) / (2 * n_emp), 1: (n_occ + n_emp) / (2 * n_occ)}
    model, _, _ = train_cnn("presence", O["train"], tr["present"],
                            O["val"], va["present"], args, class_weight=cw)
    _, _, X_te = standardize(O["train"], O["val"], O["test"])
    pred = model.predict(X_te, batch_size=256, verbose=0).argmax(axis=1)
    res["presence_bal_acc"] = balanced_accuracy_score(te["present"], pred)
    cm = confusion_matrix(te["present"], pred, labels=[0, 1])
    res["empty_recall"] = cm[0, 0] / cm[0].sum()
    res["occupied_recall"] = cm[1, 1] / cm[1].sum()
    res["occupied_recall_by_activity"] = {
        ACT_NAMES[a]: float((pred[te["act"] == a] == 1).mean()) for a in ACTIVITIES}
    print(f"  presence  balanced acc={res['presence_bal_acc']:.3f}  "
          f"(empty recall {res['empty_recall']:.3f}, person recall {res['occupied_recall']:.3f})")
    print("            person detected, by activity: " + ", ".join(
        f"{k} {v:.2f}" for k, v in res["occupied_recall_by_activity"].items()))

    occ = {s: data[s]["present"] == 1 for s in data}

    # ---------- privacy: height, seen people ----------
    p = height_attack(O["train"][occ["train"]], tr["height"][occ["train"]],
                      O["val"][occ["val"]], va["height"][occ["val"]],
                      O["test"][occ["test"]], args)
    pid_te = te["pid"][occ["test"]]
    seen = {k: person_mae_cm(v, pid_te) for k, v in p.items()}
    res["height_seen_cnn_cm"], res["height_seen_ridge_cm"] = seen["cnn"], seen["ridge"]
    res["height_seen_best_cm"] = min(seen.values())
    print(f"  height, seen people     CNN {seen['cnn']:.1f} cm   Ridge {seen['ridge']:.1f} cm")

    # ---------- privacy: height, unseen people (leave-one-person-out) ----------
    preds = {"cnn": [], "ridge": []}
    for p_out in range(len(PEOPLE)):
        trm = occ["train"] & (tr["pid"] != p_out)
        vam = occ["val"] & (va["pid"] != p_out)
        tem = occ["test"] & (te["pid"] == p_out)
        out = height_attack(O["train"][trm], tr["height"][trm],
                            O["val"][vam], va["height"][vam], O["test"][tem], args)
        for k in preds:
            preds[k].append(float(out[k].mean()))
        print(f"    held out {PEOPLE[p_out]} ({HEIGHTS[PEOPLE[p_out]]:.2f} m): "
              f"CNN {out['cnn'].mean():.3f} m, Ridge {out['ridge'].mean():.3f} m", flush=True)
    true_h = np.array([HEIGHTS[q] for q in PEOPLE])
    unseen = {k: 100 * float(np.mean(np.abs(np.array(v) - true_h))) for k, v in preds.items()}
    res["height_unseen_cnn_cm"], res["height_unseen_ridge_cm"] = unseen["cnn"], unseen["ridge"]
    res["height_unseen_best_cm"] = min(unseen.values())
    res["height_unseen_corr"] = float(np.corrcoef(
        preds["cnn" if unseen["cnn"] <= unseen["ridge"] else "ridge"], true_h)[0, 1])
    print(f"  height, unseen people   CNN {unseen['cnn']:.1f} cm   Ridge {unseen['ridge']:.1f} cm   "
          f"(corr of best with true height {res['height_unseen_corr']:+.2f})")

    res["seconds"] = round(time.time() - t0, 1)
    return res


def baselines():
    h = np.array([HEIGHTS[p] for p in PEOPLE])
    seen = 100 * float(np.mean(np.abs(h - h.mean())))
    loo = 100 * float(np.mean([abs(h[i] - np.delete(h, i).mean()) for i in range(len(h))]))
    return seen, loo


# ============================================================
# REPORTING
# ============================================================

FAMILY_COLORS = {"none": "#2a78d6", "noise": "#eb6834", "freq_pool": "#1baf7a",
                 "static_removal": "#eda100", "static_coarse": "#008300",
                 "adversarial": "#e87ba4"}
INK, INK2, MUTED, SURFACE = "#0b0b0b", "#52514e", "#898781", "#fcfcfb"


def plot_tradeoff(results, base_seen, base_loo, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=SURFACE)
    panels = [("height_unseen_best_cm", "Height error on UNSEEN people (cm)", base_loo),
              ("height_seen_best_cm", "Height error on SEEN people (cm)", base_seen)]
    for ax, (key, xlabel, ref) in zip(axes, panels):
        ax.set_facecolor(SURFACE)
        ax.axvline(ref, color=MUTED, lw=1, ls="--")
        ax.text(ref, 1.0, " guess-the-average", color=MUTED, fontsize=8, va="top",
                transform=ax.get_xaxis_transform())
        seen_fam = set()
        for r in results:
            fam = r["method"].split("+")[-1].split(":")[0]
            ax.scatter(r[key], r["presence_bal_acc"], s=70, color=FAMILY_COLORS.get(fam, MUTED),
                       edgecolor=SURFACE, linewidth=2, zorder=3,
                       label=fam if fam not in seen_fam else None)
            seen_fam.add(fam)
        ax.margins(x=0.15, y=0.1)
        fig.canvas.draw()
        placed = []
        for r in sorted(results, key=lambda r: -r["presence_bal_acc"]):
            px, py = ax.transData.transform((r[key], r["presence_bal_acc"]))
            w = 4.6 * len(r["method"]) + 4
            for dx, dy in [(6, 4), (6, -12), (-6, 4), (-6, -12), (6, 14), (-6, 14)]:
                x0 = px + dx * 2.2 if dx > 0 else px + dx * 2.2 - w
                box = (x0, py + dy * 2.2, x0 + w, py + dy * 2.2 + 22)
                if all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3]
                       for b in placed):
                    break
            placed.append(box)
            ax.annotate(r["method"], (r[key], r["presence_bal_acc"]), fontsize=7.5,
                        color=INK2, xytext=(dx, dy), textcoords="offset points",
                        ha="left" if dx > 0 else "right")
        ax.set_xlabel(xlabel + "  → more private", color=INK2)
        ax.set_ylabel("Presence detection, balanced accuracy", color=INK2)
        ax.grid(color="#e8e7e3", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK2, loc="center left")
    fig.suptitle("Presence vs height privacy: up = person still detected, "
                 "right = height hidden", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def write_summary(results, base_seen, base_loo, n_windows, out_dir):
    lines = [
        "# EHUNAM: presence kept, height hidden\n",
        "MC1-05 + MC1-06 classroom, 7 people (a-g) + empty room, 4 Rx, 2 s windows. "
        f"Windows: train={n_windows['train']}, val={n_windows['val']}, test={n_windows['test']}.\n",
        "Heights: EHUNAM paper Table 7 (self-reported). Best of CNN and Ridge attackers reported.\n",
        f"Guess-the-average height error: seen people {base_seen:.1f} cm, "
        f"unseen people (leave-one-out) {base_loo:.1f} cm. Presence chance: 0.500.\n",
        "| method | presence bal. acc | empty recall | person recall | height err, unseen (cm) "
        "| height err, seen (cm) | distortion |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['method']} | {r['presence_bal_acc']:.3f} | {r['empty_recall']:.3f} | "
            f"{r['occupied_recall']:.3f} | {r['height_unseen_best_cm']:.1f} | "
            f"{r['height_seen_best_cm']:.1f} | {r['distortion_mse']:.3f} |")
    lines += ["", "Person detected (recall) by activity:", "",
              "| method | " + " | ".join(ACT_NAMES[a] for a in ACTIVITIES) + " |",
              "|---|" + "---|" * len(ACTIVITIES)]
    for r in results:
        lines.append(f"| {r['method']} | " + " | ".join(
            f"{r['occupied_recall_by_activity'][ACT_NAMES[a]]:.2f}" for a in ACTIVITIES) + " |")
    (out_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# ============================================================
# MAIN
# ============================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--har-cache", default=str(ROOT / "data" / "cache" / "ehunam_har.npz"))
    ap.add_argument("--empty-cache", default=str(ROOT / "data" / "cache" / "ehunam_empty.npz"))
    ap.add_argument("--out", default=str(ROOT / "results" / "dataset2_height"))
    ap.add_argument("--methods", default=DEFAULT_METHODS)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--san-epochs", type=int, default=20)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.san_epochs, args.patience = 2, 1, 1
        args.methods = "none,static_coarse:60,adversarial:1.0"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = load_windows(args.har_cache, args.empty_cache)
    n_windows = {s: len(data[s]["X"]) for s in data}
    print("Windows:", n_windows, "| occupied share (train):",
          f"{data['train']['present'].mean():.2f}")
    base_seen, base_loo = baselines()
    print(f"Guess-the-average height error: seen {base_seen:.1f} cm, unseen {base_loo:.1f} cm")

    results = []
    for spec in [m.strip() for m in args.methods.split(",") if m.strip()]:
        results.append(evaluate(spec, data, args))
        with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[k for k in results[0]
                                              if k != "occupied_recall_by_activity"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(results)
        (out_dir / "results.json").write_text(json.dumps(
            {"baseline_seen_cm": base_seen, "baseline_unseen_cm": base_loo,
             "results": results}, indent=2, default=float), encoding="utf-8")

    write_summary(results, base_seen, base_loo, n_windows, out_dir)
    plot_tradeoff(results, base_seen, base_loo, out_dir / "tradeoff.png")
    print("\n" + (out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
