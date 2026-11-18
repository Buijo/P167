# EHUNAM activity recognition before vs after obfuscation

Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. Windows (2 s): train=9430, val=2874, test=2889.

Chance: activity 16.7 %, identity 14.3 %, cross-session identity 20.0 %.

All attackers are trained fresh on the released (obfuscated) data. **Worst case** = best attacker: identity over CNN / logistic / gradient boosting; height over CNN regressor / identity-to-height / ridge / gradient boosting.

| method | act acc | act F1 | raw HAR model acc | **worst-case ID acc** | ID acc (chrono CNN) | ID acc (cross-act) | gait ID acc (walk only) | gait ID cross-session | ID cross-session | naive ID acc | **worst-case height MAE cm** | height MAE (CNN) cm | distortion | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.859 | 0.857 | 0.859 | **0.838** | 0.820 | 0.675 | 0.890 | 0.147 | 0.209 | 0.820 | **1.6** | 2.9 | 0.000 | 3998.7 |
| static_removal | 0.749 | 0.753 | 0.207 | **0.496** | 0.348 | 0.340 | 0.321 | 0.234 | 0.218 | 0.151 | **5.9** | 6.6 | 1.644 | 626.9 |
| static_coarse:15 | 0.789 | 0.789 | 0.277 | **0.652** | 0.635 | 0.478 | 0.144 | 0.175 | 0.211 | 0.150 | **4.0** | 5.0 | 0.396 | 626.9 |
| anon:1.0 | 0.801 | 0.796 | 0.167 | **0.307** | 0.307 | 0.188 | 0.335 | 0.268 | 0.220 | 0.158 | **6.8** | 7.0 | 1.215 | 852.3 |

Height predict-the-mean baseline MAE: 7.0 cm