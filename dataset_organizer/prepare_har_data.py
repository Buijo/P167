"""
Build the Method E input cache (data/cache/ehunam_har.npz) from the EHUNAM .mat recordings in data/mat_files/.

The functions below are copied unchanged from script_explanations/prepare_data_explained.ipynb, which walks
through every step on a real recording and explains why each one is done. Only main() is added, so the
script can be run from the command line.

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

Run (from the project folder):
    python dataset_organizer/prepare_har_data.py                 # -> data/cache/ehunam_har.npz
    python dataset_organizer/prepare_har_data.py --empty         # -> data/cache/ehunam_empty.npz
    python dataset_organizer/prepare_har_data.py --mat-dir <folder with the .mat files>
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # project folder
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.io import loadmat

from dataset_info import ACTIVITIES  # same list as the notebook; the model reads it from src/dataset_info.py

MAT_DIR = ROOT / "data" / "mat_files"      # the extracted .mat files (change with --mat-dir)

# ---- settings (why each value: see script_explanations/prepare_data_explained.ipynb, section 0) ----
CONFIGS = ["05", "06"]
FS_HZ = 100           # uniform resampling rate (samples per second)
SC_GROUP = 4          # average this many neighbouring subcarriers: 241 -> 60
MIN_COVERAGE = 0.5    # skip recordings where < 50% of the 10 ms slots contain a packet
UNUSED_SC = np.r_[0:6, 127:131, 251:256]   # 0-based columns to drop (MATLAB: 1:6, 128:131, 252:256)
TS_MIN, TS_MAX = 0.0, 65.0                 # valid timestamp range in seconds


# ---- 1. which files are used ----
def parse_name(name):
    # Split 'MC1_05_1_HAR_a_F_#_#_01.mat' into its parts (without '.mat').
    return Path(name).stem.split("_")


def select_files(names, empty=False):
    # Return the sorted file names that go into the HAR cache (empty=False) or the empty-room cache (empty=True).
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
def load_recording(path):
    m = loadmat(path, variable_names=["CSI", "TimeStamp"])
    csi = np.asarray(m["CSI"])
    if csi.shape[1] != 256 and csi.shape[0] == 256:
        csi = csi.T                                    # make it packets x subcarriers
    ts = np.ravel(m["TimeStamp"]).astype(np.float64)   # (packets,) seconds
    return csi, ts


# ---- 3. remove impossible timestamps and sort ----
def clean_timestamps(csi, ts):
    # The 65 s cutoff allows margin around a nominal 60 s recording.
    # Apply the same mask and sort order to the timestamps and CSI rows.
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
    # Floor the magnitude before taking the log so zeros produce finite values.
    return 20.0 * np.log10(np.maximum(np.abs(csi), 1e-3)).astype(np.float32)


# ---- 6. resample to an even 100 Hz (also returns the coverage used in step 7) ----
def resample_uniform(amp_db, ts, fs=FS_HZ):
    bins = np.floor(ts * fs).astype(np.int64)                  # which 10 ms slot each packet falls into
    # The grid ends at the last observed bin, so output lengths can vary.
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
    # Coverage counts measured bins before interpolation.
    return out.astype(np.float32), filled.mean()


# ---- 8. average groups of 4 subcarriers ----
def group_subcarriers(x, group=SC_GROUP):
    n_groups = x.shape[1] // group                             # 241 // 4 = 60
    # Keep complete groups so every output channel averages the same number of subcarriers.
    return x[:, :n_groups * group].reshape(len(x), n_groups, group).mean(axis=2)


# ---- steps 2-9 for one recording ----
def process_recording(path):
    csi, ts = load_recording(path)                      # 2
    csi, ts = clean_timestamps(csi, ts)                 # 3
    csi = remove_unused_subcarriers(csi)                # 4
    x, coverage = resample_uniform(to_db(csi), ts)      # 5, 6
    x = group_subcarriers(x)                            # 8
    return x.astype(np.float16), coverage, len(ts)      # 9 (+ coverage for step 7, packet count for the log)


# ---- 10. build and save the cache ----
def build_cache(files, out_path, empty=False):
    X, meta, t0 = [], [], time.time()
    for i, name in enumerate(files, 1):
        p = parse_name(name)
        config, rx = p[1], int(p[2])
        person, activity = ("-", "E") if empty else (p[4], p[5])
        x, coverage, n_packets = process_recording(MAT_DIR / name)
        skipped = coverage < MIN_COVERAGE
        if skipped or i % 50 == 0:
            print(f"[{i:3d}/{len(files)}] {name} coverage={coverage:.2f} {'SKIPPED (low coverage)' if skipped else ''}"
                  f" ({time.time() - t0:.0f}s)")
        if skipped:
            continue
        X.append(x)
        meta.append((name, config, rx, person, activity, coverage))
    # Store each receiver's CSI matrix separately. Entry i shares its index
    # with entry i in each metadata array saved alongside the recordings.
    recordings = np.empty(len(X), dtype=object)
    recordings[:] = X
    np.savez(out_path, recordings=recordings,
             name=np.array([m[0] for m in meta]), config=np.array([m[1] for m in meta]),
             rx=np.array([m[2] for m in meta]), person=np.array([m[3] for m in meta]),
             activity=np.array([m[4] for m in meta]), coverage=np.array([m[5] for m in meta]), fs=FS_HZ)
    print(f"saved {len(X)} of {len(files)} recordings to {out_path.as_posix()} ({out_path.stat().st_size / 1e6:.0f} MB, "
          f"{time.time() - t0:.0f}s)")


# ---- command line (not in the notebook) ----
def main():
    global MAT_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mat-dir", default=str(MAT_DIR),
                    help="folder with the extracted MC1_05 / MC1_06 .mat files (default: data/mat_files)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--empty", action="store_true",
                    help="build the empty-room cache (ehunam_empty.npz) instead of the HAR cache")
    args = ap.parse_args()
    MAT_DIR = Path(args.mat_dir)
    out = Path(args.out) if args.out else ROOT / "data" / "cache" / ("ehunam_empty.npz" if args.empty else "ehunam_har.npz")
    out.parent.mkdir(parents=True, exist_ok=True)

    all_names = sorted(f.name for f in MAT_DIR.glob("*.mat"))
    files = select_files(all_names, empty=args.empty)
    if not files:
        raise SystemExit(f"No {'empty-room' if args.empty else 'single-person HAR'} MC1_05/06 .mat files in {MAT_DIR}")
    print(f"{len(all_names)} files in folder -> {len(files)} {'empty-room' if args.empty else 'single-person HAR'}")
    build_cache(files, out, empty=args.empty)


if __name__ == "__main__":
    main()
