"""
Build a compact HAR cache from the EHUNAM zip (no full extraction needed).

Subset: MC1-05 and MC1-06 (Classroom, 802.11ac 80 MHz, 4 Raspberry Pi Rx),
single-person HAR recordings, 6 activities, 7 participants (a-g):

    W = walk (Andar)            J = jump (Saltar)
    S = standing (De pie)       F = lie down x6 (Tumbarse)
    G = sit down / stand up     T = seated (Sentado)

    MC1-05: persons a-f      MC1-06: persons a,b,c,e,f,g      -> 287 recordings

Per recording:
    CSI [packets, 256] complex  ->  drop 15 unused subcarriers (241 left)
    -> amplitude in dB
    -> resample the irregular ~1 kHz packet stream onto a uniform FS_HZ grid
       (mean of packets per bin, linear interpolation over empty bins)
    -> average adjacent subcarriers in groups of SC_GROUP (241 -> 60)
    -> float16 [time, 60]

Output: cache/ehunam_har.npz  (object array of recordings + metadata arrays)

Run:
    python prepare_har_data.py --zip "C:\\Users\\jbui1\\Downloads\\28541225.zip"
    python prepare_har_data.py --empty     # empty-room recordings -> cache/ehunam_empty.npz
"""

import argparse
import io
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder

import numpy as np
from scipy.io import loadmat

from ehunam_zip import EhunamZip
from ehunam_data import find_zip

CONFIGS = ["05", "06"]
ACTIVITIES = ["W", "J", "S", "F", "G", "T"]
ACTIVITY_NAMES = {
    "W": "walk", "J": "jump", "S": "stand",
    "F": "lie down", "G": "sit/stand up", "T": "seated",
}
PEOPLE = ["a", "b", "c", "d", "e", "f", "g"]
HEIGHTS = {"a": 1.73, "b": 1.71, "c": 1.58, "d": 1.80, "e": 1.88, "f": 1.68, "g": 1.66}

FS_HZ = 100          # uniform resampling rate
SC_GROUP = 4         # 241 subcarriers -> 60 groups
MIN_COVERAGE = 0.5   # skip recordings where < 50% of time bins contain packets


def select_files(names, empty=False):
    selected = []
    for n in names:
        p = n[:-4].split("_")
        if len(p) < 9 or p[0] != "MC1" or p[1] not in CONFIGS:
            continue
        if empty:
            # MC1_05_1_E_#_#_#_#_01  (empty room)
            if p[3] == "E":
                selected.append(n)
        # MC1_05_1_HAR_a_W_#_#_01
        elif p[3] == "HAR" and len(p[4]) == 1 and p[5] in ACTIVITIES:
            selected.append(n)
    return sorted(selected)


def remove_unused_subcarriers(csi):
    keep = np.ones(256, dtype=bool)
    keep[np.r_[0:6, 127:131, 251:256]] = False
    return csi[:, keep]


def resample_uniform(amp_db, ts, fs):
    """Average packets into 1/fs bins, interpolate empty bins."""
    bins = np.floor(ts * fs).astype(np.int64)
    n_bins = int(bins[-1]) + 1
    sums = np.zeros((n_bins, amp_db.shape[1]), dtype=np.float64)
    np.add.at(sums, bins, amp_db)
    counts = np.bincount(bins, minlength=n_bins)
    filled = counts > 0
    out = np.empty_like(sums)
    out[filled] = sums[filled] / counts[filled, None]
    if not filled.all():
        t = np.arange(n_bins)
        for k in range(out.shape[1]):
            out[~filled, k] = np.interp(t[~filled], t[filled], out[filled, k])
    return out.astype(np.float32), filled.mean()


def process(mat_bytes):
    m = loadmat(io.BytesIO(mat_bytes), variable_names=["CSI", "TimeStamp"])
    csi = np.asarray(m["CSI"])
    if csi.shape[1] != 256 and csi.shape[0] == 256:
        csi = csi.T
    ts = np.ravel(m["TimeStamp"]).astype(np.float64)

    # TimeStamp is seconds from recording start (T_Meas = 60 s); a few packets
    # carry corrupt values (e.g. -1.6e9), so drop anything outside [0, 65] s.
    valid = (ts >= 0) & (ts <= 65)
    csi, ts = csi[valid], ts[valid]
    order = np.argsort(ts, kind="stable")
    csi, ts = csi[order], ts[order]

    csi = remove_unused_subcarriers(csi)
    amp_db = 20.0 * np.log10(np.maximum(np.abs(csi), 1e-3)).astype(np.float32)

    x, coverage = resample_uniform(amp_db, ts, FS_HZ)

    n_groups = x.shape[1] // SC_GROUP
    x = x[:, :n_groups * SC_GROUP].reshape(len(x), n_groups, SC_GROUP).mean(axis=2)
    return x.astype(np.float16), coverage, len(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=str(find_zip() or r"C:\Users\jbui1\Downloads\28541225.zip"),
                    help="EHUNAM Figshare zip (default: $EHUNAM_ZIP or data/28541225.zip)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--empty", action="store_true",
                    help="cache the empty-room (E) recordings of the same configs "
                         "instead of the HAR recordings")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(ROOT / "data" / "cache" / ("ehunam_empty.npz" if args.empty else "ehunam_har.npz"))

    z = EhunamZip(args.zip)
    files = select_files(z.names(), empty=args.empty)
    print(f"Selected {len(files)} recordings")

    X, meta = [], []
    t0 = time.time()
    for i, name in enumerate(files, 1):
        p = name[:-4].split("_")
        config, rx = p[1], int(p[2])
        # Empty-room files have no person or activity; mark them "-" / "E".
        person, activity = ("-", "E") if args.empty else (p[4], p[5])
        x, coverage, n_packets = process(z.read(name))
        status = "ok"
        if coverage < MIN_COVERAGE:
            status = "SKIPPED (low coverage)"
        print(f"[{i:3d}/{len(files)}] {name}  packets={n_packets:6d}  "
              f"len={len(x) / FS_HZ:5.1f}s  coverage={coverage:.2f}  {status}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if status != "ok":
            continue
        X.append(x)
        meta.append((name, config, rx, person, activity, coverage))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    recordings = np.empty(len(X), dtype=object)
    recordings[:] = X
    np.savez(
        out,
        recordings=recordings,
        name=np.array([m[0] for m in meta]),
        config=np.array([m[1] for m in meta]),
        rx=np.array([m[2] for m in meta]),
        person=np.array([m[3] for m in meta]),
        activity=np.array([m[4] for m in meta]),
        coverage=np.array([m[5] for m in meta]),
        fs=FS_HZ,
    )
    print(f"\nSaved {len(X)} recordings to {out.resolve()}")


if __name__ == "__main__":
    main()
