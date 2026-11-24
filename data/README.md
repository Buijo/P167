# data/ (not in the GitHub repo)

The data files are too large for GitHub, so they are not committed. Get them from the team and put them here:

```
data/
  cache/       ehunam_har.npz (188 MB): all that Method E needs
               ehunam_empty.npz (58 MB): empty-room recordings, used only by past_methods/
  mat_files/   MC1_01B_1_PC_a_#_#_#_01.mat ... MC1_04_1_PC_e_#_#_#_01.mat  (15 files, ~600 MB),
               used only by past_methods/
```

`cache/` is built by `dataset_organizer/prepare_har_data.py` from the EHUNAM download
(`28541225.zip → EHUNAM.zip`), or copied from the team. See the main `README.md` and `RUN_ME.md`.
