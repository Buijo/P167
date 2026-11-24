# data/ (not in the GitHub repo)

The data files are too large for GitHub, so they are not committed. Get them from the team and put them here:

```
data/
  cache/       ehunam_har.npz (188 MB): all that Method E needs
               ehunam_empty.npz (58 MB): empty-room recordings, used only by past_methods/
  mat_files/   extracted EHUNAM .mat recordings, only needed to rebuild cache/:
               - MC1_05 / MC1_06: 287 single-person activity (HAR) files + 88 empty-room (E) files
               - MC1_01B / MC1_03 / MC1_04: 15 people-counting files, used only by past_methods/
```

`cache/` is built by `dataset_organizer/prepare_har_data.py` from `mat_files/` (or straight from the EHUNAM
download `28541225.zip → EHUNAM.zip` with `--zip`). To fill `mat_files/`, extract the single-person `HAR`
files (person = one letter, e.g. `MC1_05_1_HAR_a_W_#_#_01.mat`) and the empty-room `E` files of MC1_05 and
MC1_06 with 7-Zip; the inner zip uses Deflate64, which Python's `zipfile` and MATLAB's `unzip` cannot read.
Other files in `mat_files/` are ignored. See the main `README.md` and `RUN_ME.md`.
