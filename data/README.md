# data/ (not in the GitHub repo)

The data files are too large for GitHub, so they are not committed. Get them from the team and put them here:

```
data/
  mat_files/   MC1_01B_1_PC_a_#_#_#_01.mat ... MC1_04_1_PC_e_#_#_#_01.mat  (15 files, ~600 MB)
  cache/       ehunam_har.npz, ehunam_empty.npz  (built by src/prepare_har_data.py, or copied)
```

The `.mat` files come from the EHUNAM dataset (`28541225.zip → EHUNAM.zip`); `src/ehunam_zip.py` can read
single files straight out of that zip. See the main `README.md` and `RUN_ME.md`.
