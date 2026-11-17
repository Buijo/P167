# EHUNAM activity recognition before vs after obfuscation

Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. Windows (2 s): train=9430, val=2874, test=2889.

Chance: activity 16.7 %, identity 14.3 %, cross-session identity 20.0 %.

All attackers are trained fresh on the released (obfuscated) data. **Worst case** = best attacker: identity over CNN / logistic / gradient boosting; height over CNN regressor / identity-to-height / ridge / gradient boosting.

| method | act acc | act F1 | raw HAR model acc | **worst-case ID acc** | ID acc (chrono CNN) | ID acc (cross-act) | gait ID acc (walk only) | gait ID cross-session | ID cross-session | naive ID acc | **worst-case height MAE cm** | height MAE (CNN) cm | distortion | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.894 | 0.892 | 0.894 | **0.838** | 0.789 | 0.674 | 0.917 | 0.105 | 0.200 | 0.789 | **2.0** | 2.8 | 0.000 | 3999.1 |
| static_removal | 0.739 | 0.743 | 0.183 | **0.496** | 0.323 | 0.276 | 0.302 | 0.209 | 0.214 | 0.165 | **5.9** | 6.7 | 1.644 | 621.5 |
| static_coarse:15 | 0.803 | 0.803 | 0.258 | **0.652** | 0.622 | 0.454 | 0.192 | 0.174 | 0.211 | 0.166 | **4.1** | 4.7 | 0.396 | 627.7 |
| anon:1.0 | 0.804 | 0.800 | 0.245 | **0.299** | 0.299 | 0.188 | 0.312 | 0.251 | 0.228 | 0.158 | **6.7** | 6.8 | 1.229 | 852.3 |
| anon:3.0 | 0.769 | 0.766 | 0.168 | **0.272** | 0.272 | 0.212 | 0.269 | 0.286 | 0.231 | 0.173 | **6.8** | 6.9 | 1.199 | 669.5 |

Height predict-the-mean baseline MAE: 7.0 cm