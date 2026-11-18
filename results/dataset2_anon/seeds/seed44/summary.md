# EHUNAM activity recognition before vs after obfuscation

Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. Windows (2 s): train=9430, val=2874, test=2889.

Chance: activity 16.7 %, identity 14.3 %, cross-session identity 20.0 %.

All attackers are trained fresh on the released (obfuscated) data. **Worst case** = best attacker: identity over CNN / logistic / gradient boosting; height over CNN regressor / identity-to-height / ridge / gradient boosting.

| method | act acc | act F1 | raw HAR model acc | **worst-case ID acc** | ID acc (chrono CNN) | ID acc (cross-act) | gait ID acc (walk only) | gait ID cross-session | ID cross-session | naive ID acc | **worst-case height MAE cm** | height MAE (CNN) cm | distortion | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.904 | 0.902 | 0.904 | **0.838** | 0.783 | 0.666 | 0.910 | 0.149 | 0.228 | 0.783 | **2.0** | 3.1 | 0.000 | 3988.1 |
| static_removal | 0.689 | 0.685 | 0.239 | **0.496** | 0.311 | 0.309 | 0.329 | 0.215 | 0.200 | 0.156 | **5.9** | 6.7 | 1.644 | 623.8 |
| static_coarse:15 | 0.799 | 0.799 | 0.276 | **0.652** | 0.620 | 0.440 | 0.619 | 0.174 | 0.197 | 0.179 | **4.2** | 4.9 | 0.396 | 625.2 |
| anon:1.0 | 0.835 | 0.831 | 0.178 | **0.287** | 0.287 | 0.218 | 0.312 | 0.286 | 0.241 | 0.157 | **6.7** | 6.9 | 1.124 | 849.8 |

Height predict-the-mean baseline MAE: 7.0 cm