# EHUNAM activity recognition before vs after obfuscation

Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. Windows (2 s): train=9430, val=2874, test=2889.

Chance: activity 16.7 %, identity 14.3 %, cross-session identity 20.0 %.

All attackers are trained fresh on the released (obfuscated) data. **Worst case** = best attacker: identity over CNN / logistic / gradient boosting; height over CNN regressor / identity-to-height / ridge / gradient boosting.

| method | act acc | act F1 | raw HAR model acc | **worst-case ID acc** | ID acc (chrono CNN) | ID acc (cross-act) | gait ID acc (walk only) | gait ID cross-session | ID cross-session | naive ID acc | **worst-case height MAE cm** | height MAE (CNN) cm | distortion | GPU peak MB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0.884 | 0.882 | 0.884 | **0.838** | 0.768 | 0.669 | 0.915 | 0.138 | 0.183 | 0.768 | **2.3** | 3.1 | 0.000 | 3988.0 |
| static_removal | 0.754 | 0.752 | 0.202 | **0.496** | 0.376 | 0.290 | 0.290 | 0.214 | 0.209 | 0.163 | **5.9** | 6.9 | 1.644 | 630.8 |
| static_coarse:15 | 0.802 | 0.802 | 0.272 | **0.652** | 0.594 | 0.488 | 0.181 | 0.174 | 0.231 | 0.181 | **4.5** | 5.5 | 0.396 | 621.2 |
| adversarial:1.0 | 0.913 | 0.912 | 0.202 | **0.854** | 0.854 | 0.693 | 0.910 | 0.206 | 0.221 | 0.117 | **1.2** | 3.9 | 3.481 | 1316.8 |
| anon:0.3 | 0.807 | 0.805 | 0.129 | **0.307** | 0.307 | 0.213 | 0.294 | 0.235 | 0.218 | 0.158 | **6.9** | 6.9 | 1.109 | 848.7 |
| anon:1.0 | 0.815 | 0.813 | 0.166 | **0.286** | 0.286 | 0.198 | 0.294 | 0.305 | 0.228 | 0.158 | **6.7** | 6.8 | 1.192 | 666.5 |
| anon:3.0 | 0.768 | 0.763 | 0.191 | **0.301** | 0.301 | 0.237 | 0.281 | 0.207 | 0.226 | 0.173 | **6.7** | 6.8 | 1.264 | 669.4 |
| anon:1.0/coarsestatic | 0.695 | 0.690 | 0.163 | **0.623** | 0.623 | 0.493 | 0.192 | 0.215 | 0.223 | 0.175 | **4.0** | 4.9 | 0.485 | 667.2 |
| anon:1.0/nostatic | 0.880 | 0.878 | 0.566 | **0.856** | 0.762 | 0.606 | 0.817 | 0.138 | 0.189 | 0.682 | **2.2** | 3.8 | 0.108 | 664.1 |
| anon:1.0/novq | 0.811 | 0.808 | 0.190 | **0.318** | 0.318 | 0.228 | 0.271 | 0.234 | 0.247 | 0.088 | **6.7** | 6.7 | 1.096 | 666.9 |
| anon:1.0/noresets | 0.799 | 0.797 | 0.167 | **0.304** | 0.303 | 0.180 | 0.315 | 0.231 | 0.235 | 0.087 | **6.8** | 6.9 | 1.198 | 666.2 |
| anon:1.0/notempo | 0.788 | 0.786 | 0.176 | **0.291** | 0.276 | 0.195 | 0.331 | 0.238 | 0.239 | 0.087 | **6.8** | 6.8 | 1.098 | 663.4 |

Height predict-the-mean baseline MAE: 7.0 cm