"""
Build the Method E input cache (data/cache/ehunam_har.npz) from EHUNAM .mat recordings.

Same code as script_explanations/prepare_data_explained.ipynb, which walks through every
step on a real recording and explains why each one is done.

Subset: MC1-05 and MC1-06 (Classroom, 802.11ac 80 MHz, 4 Raspberry Pi Rx), single-person
activity (HAR) recordings, 6 activities, 7 people (a-g) -> 287 recordings.

Steps per recording:
    1  select by file name (labels come from the name)
    2  load CSI [packets, 256] complex + TimeStamp
    3  remove impossible timestamps (outside 0-65 s), sort by time
    4  drop the 15 unused subcarriers (guard bands + DC)          256 -> 241
    5  amplitude in dB (phase is not used)
    6  resample onto an even 100 Hz grid (average per 10 ms slot, straight-line fill of empty slots)
    7  skip the recording if < 50 % of slots received a real packet (coverage)
    8  average neighbouring subcarriers in groups of 4              241 -> 60
    9  float16
    10 save all recordings + labels in one .npz

Input (either):
    data/mat_files/        extracted MC1_05 / MC1_06 .mat files (default; other files are ignored)
    --zip <28541225.zip>   read straight out of the EHUNAM download (needs ehunam_zip.py + inflate64)

Run (from the project folder):
    python dataset_organizer/prepare_har_data.py                 # -> data/cache/ehunam_har.npz
    python dataset_organizer/prepare_har_data.py --empty         # -> data/cache/ehunam_empty.npz
    python dataset_organizer/prepare_har_data.py --zip "<path to 28541225.zip>"
"""

import argparse
import io
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.io import loadmat

from dataset_info import ACTIVITIES  # labels shared with the model (src/dataset_info.py)

# ---- settings (why each value: see script_explanations/prepare_data_explained.ipynb, section 0) ----
CONFIGS = ["05", "06"]                     # MC1-05 and MC1-06
FS_HZ = 100                                # even sampling rate: one value every 10 ms
SC_GROUP = 4                               # average this many neighbouring subcarriers: 241 -> 60
MIN_COVERAGE = 0.5                         # skip recordings where < 50 % of 10 ms slots had a real packet
UNUSED_SC = np.r_[0:6, 127:131, 251:256]   # 0-based columns with no signal (MATLAB: 1:6, 128:131, 252:256)
TS_MIN, TS_MAX = 0.0, 65.0                 # valid TimeStamp range in seconds (recordings are 60 s)


# ---- 1. which files are used ----
def parse_name(name):
    """'MC1_05_1_HAR_a_F_#_#_01.mat' -> ['MC1', '05', '1', 'HAR', 'a', 'F', '#', '#', '01']."""
    return Path(name).stem.split("_")


def select_files(names, empty=False):
    """Sorted names of the single-person HAR files (or empty-room files with empty=True) of MC1_05/06."""
    selected = []
    for n in names:
        p = parse_name(n)
        if len(p) < 9 or p[0] != "MC1" or p[1] not in CONFIGS:
            continue                                   # wrong set, or not an EHUNAM name at all
        if empty:
            if p[3] == "E":                            # MC1_05_1_E_#_#_#_#_01
                selected.append(n)
        elif p[3] == "HAR" and len(p[4]) == 1 and p[5] in ACTIVITIES:
            selected.append(n)                         # MC1_05_1_HAR_a_W_#_#_01: one person, one activity
    return sorted(selected)


# ---- 2. load only what is needed ----
def load_recording(source):
    """CSI (packets x 256, complex) and TimeStamp (s). `source` is a file path or the raw bytes of a .mat."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    m = loadmat(source, variable_names=["CSI", "TimeStamp"])
    csi = np.asarray(m["CSI"])
    if csi.shape[1] != 256 and csi.shape[0] == 256:
        csi = csi.T                                    # make it packets x subcarriers
    ts = np.ravel(m["TimeStamp"]).astype(np.float64)
    return csi, ts


# ---- 3. remove impossible timestamps and sort ----
def clean_timestamps(csi, ts):
    valid = (ts >= TS_MIN) & (ts <= TS_MAX)
    csi, ts = csi[valid], ts[valid]
    order = np.argsort(ts, kind="stable")
    return csi[order], ts[order]


# ---- 4. drop the 15 unused subcarriers ----
def remove_unused_subcarriers(csi):
    keep = np.ones(256, dtype=bool)
    keep[UNUSED_SC] = False
    return csi[:, keep]


# ---- 5. amplitude in dB ----
def to_db(csi):
    return 20.0 * np.log10(np.maximum(np.abs(csi), 1e-3)).astype(np.float32)


# ---- 6. resample to an even 100 Hz (also returns the coverage used in step 7) ----
def resample_uniform(amp_db, ts, fs=FS_HZ):
    bins = np.floor(ts * fs).astype(np.int64)                  # which 10 ms slot each packet falls into
    n_bins = int(bins[-1]) + 1
    sums = np.zeros((n_bins, amp_db.shape[1]), dtype=np.float64)
    np.add.at(sums, bins, amp_db)                              # add up the packets in each slot
    counts = np.bincount(bins, minlength=n_bins)               # how many packets per slot
    filled = counts > 0
    out = np.empty_like(sums)
    out[filled] = sums[filled] / counts[filled, None]          # average per slot
    if not filled.all():                                       # fill empty slots by linear interpolation
        t = np.arange(n_bins)
        for k in range(out.shape[1]):
            out[~filled, k] = np.interp(t[~filled], t[filled], out[filled, k])
    return out.astype(np.float32), filled.mean()


# ---- 8. average groups of 4 subcarriers ----
def group_subcarriers(x, group=SC_GROUP):
    n_groups = x.shape[1] // group                             # 241 // 4 = 60
    return x[:, :n_groups * group].reshape(len(x), n_groups, group).mean(axis=2)


# ---- steps 2-9 for one recording ----
def process_recording(source):
    csi, ts = load_recording(source)                    # 2
    csi, ts = clean_timestamps(csi, ts)                 # 3
    csi = remove_unused_subcarriers(csi)                # 4
    x, coverage = resample_uniform(to_db(csi), ts)      # 5, 6
    x = group_subcarriers(x)                            # 8
    return x.astype(np.float16), coverage, len(ts)      # 9 (+ coverage for step 7, packet count for the log)


# ---- 10. build and save the cache ----
def build_cache(files, read, out_path, empty=False):
    """`read(name)` returns a path or the bytes of the .mat file called `name`."""
    X, meta, t0 = [], [], time.time()
    for i, name in enumerate(files, 1):
        p = parse_name(name)
        person, activity = ("-", "E") if empty else (p[4], p[5])
        x, coverage, n_packets = process_recording(read(name))
        skipped = coverage < MIN_COVERAGE                         # 7
        print(f"[{i:3d}/{len(files)}] {name}  packets={n_packets:6d}  len={len(x) / FS_HZ:5.1f}s  "
              f"coverage={coverage:.2f}  {'SKIPPED (low coverage)' if skipped else 'ok'}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if skipped:
            continue
        X.append(x)
        meta.append((name, p[1], int(p[2]), person, activity, coverage))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    recordings = np.empty(len(X), dtype=object)                   # recordings differ in length
    recordings[:] = X
    np.savez(out_path, recordings=recordings,
             name=np.array([m[0] for m in meta]), config=np.array([m[1] for m in meta]),
             rx=np.array([m[2] for m in meta]), person=np.array([m[3] for m in meta]),
             activity=np.array([m[4] for m in meta]), coverage=np.array([m[5] for m in meta]), fs=FS_HZ)
    print(f"\nSaved {len(X)} of {len(files)} recordings to {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat-dir", default=str(ROOT / "data" / "mat_files"),
                    help="folder with the extracted MC1_05 / MC1_06 .mat files (default: data/mat_files)")
    ap.add_argument("--zip", default=None,
                    help="read from the EHUNAM download (28541225.zip) instead of --mat-dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--empty", action="store_true",
                    help="build the empty-room cache (ehunam_empty.npz) instead of the HAR cache")
    args = ap.parse_args()
    out = args.out or ROOT / "data" / "cache" / ("ehunam_empty.npz" if args.empty else "ehunam_har.npz")

    if args.zip:
        from ehunam_zip import EhunamZip       # only needed for --zip (needs `pip install inflate64`)
        z = EhunamZip(args.zip)
        names, read = z.names(), z.read
        source = args.zip
    else:
        mat_dir = Path(args.mat_dir)
        names, read = [f.name for f in mat_dir.glob("*.mat")], (lambda n: mat_dir / n)
        source = mat_dir

    files = select_files(names, empty=args.empty)
    if not files:
        raise SystemExit(f"No {'empty-room' if args.empty else 'single-person HAR'} MC1_05/06 .mat files in {source}")
    print(f"Selected {len(files)} recordings from {source}")
    build_cache(files, read, out, empty=args.empty)


if __name__ == "__main__":
    main()
