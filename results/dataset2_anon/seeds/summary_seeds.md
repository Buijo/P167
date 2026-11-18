# Method E: repeat-seed results

Seeds: 42, 43, 44 (seed only changes model init / training order; the chronological data split is fixed). Mean ± sample std.

Chance: identity 0.143, cross-session identity 0.200; height predict-the-mean baseline 7.0 cm.

| method | activity acc | worst-case ID acc | ID acc (cross-act) | gait ID (walk only) | gait ID (cross-session) | ID (cross-session) | worst-case height MAE cm |
|---|---|---|---|---|---|---|---|
| none | 0.883 ± 0.022 | 0.838 ± 0.000 | 0.670 ± 0.004 | 0.905 ± 0.013 | 0.145 ± 0.006 | 0.207 ± 0.022 | 2.0 ± 0.3 |
| static_removal | 0.731 ± 0.036 | 0.496 ± 0.000 | 0.313 ± 0.025 | 0.313 ± 0.021 | 0.221 ± 0.011 | 0.209 ± 0.009 | 5.9 ± 0.0 |
| static_coarse:15 | 0.796 ± 0.007 | 0.652 ± 0.000 | 0.469 ± 0.025 | 0.315 ± 0.264 | 0.175 ± 0.001 | 0.213 ± 0.017 | 4.2 ± 0.3 |
| anon:1.0 | 0.817 ± 0.017 | 0.293 ± 0.012 | 0.201 ± 0.015 | 0.314 ± 0.021 | 0.286 ± 0.018 | 0.230 ± 0.010 | 6.7 ± 0.1 |

Per-seed values:

| method | seed | activity acc | worst-case ID acc | ID acc (cross-act) | gait ID (walk only) | gait ID (cross-session) | ID (cross-session) | worst-case height MAE cm |
|---|---|---|---|---|---|---|---|---|
| none | 42 | 0.884 | 0.838 | 0.669 | 0.915 | 0.138 | 0.183 | 2.293 |
| none | 43 | 0.859 | 0.838 | 0.675 | 0.890 | 0.147 | 0.209 | 1.624 |
| none | 44 | 0.904 | 0.838 | 0.666 | 0.910 | 0.149 | 0.228 | 1.990 |
| static_removal | 42 | 0.754 | 0.496 | 0.290 | 0.290 | 0.214 | 0.209 | 5.912 |
| static_removal | 43 | 0.749 | 0.496 | 0.340 | 0.321 | 0.234 | 0.218 | 5.912 |
| static_removal | 44 | 0.689 | 0.496 | 0.309 | 0.329 | 0.215 | 0.200 | 5.912 |
| static_coarse:15 | 42 | 0.802 | 0.652 | 0.488 | 0.181 | 0.174 | 0.231 | 4.539 |
| static_coarse:15 | 43 | 0.789 | 0.652 | 0.478 | 0.144 | 0.175 | 0.211 | 3.982 |
| static_coarse:15 | 44 | 0.799 | 0.652 | 0.440 | 0.619 | 0.174 | 0.197 | 4.154 |
| anon:1.0 | 42 | 0.815 | 0.286 | 0.198 | 0.294 | 0.305 | 0.228 | 6.694 |
| anon:1.0 | 43 | 0.801 | 0.307 | 0.188 | 0.335 | 0.268 | 0.220 | 6.805 |
| anon:1.0 | 44 | 0.835 | 0.287 | 0.218 | 0.312 | 0.286 | 0.241 | 6.744 |
