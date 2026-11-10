# EHUNAM activity recognition before vs after obfuscation

Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. Windows (2 s): train=9430, val=2874, test=2889.

Chance: activity 16.7 %, identity 14.3 %.

| method | act acc | act F1 | raw HAR model acc | ID acc (chrono) | ID acc (cross-act) | naive ID acc | height MAE cm | distortion |
|---|---|---|---|---|---|---|---|---|
| none | 0.902 | 0.901 | 0.902 | 0.831 | 0.679 | 0.831 | 3.3 | 0.000 |
| noise:0.5 | 0.725 | 0.723 | 0.374 | 0.798 | 0.624 | 0.699 | 3.4 | 0.250 |
| noise:1.0 | 0.643 | 0.638 | 0.236 | 0.688 | 0.555 | 0.462 | 4.1 | 1.000 |
| noise:2.0 | 0.421 | 0.399 | 0.178 | 0.574 | 0.472 | 0.273 | 6.1 | 3.999 |
| freq_pool:15 | 0.710 | 0.708 | 0.203 | 0.603 | 0.490 | 0.165 | 5.7 | 0.415 |
| static_removal | 0.641 | 0.638 | 0.232 | 0.314 | 0.258 | 0.160 | 6.7 | 1.644 |
| static_coarse:15 | 0.809 | 0.809 | 0.259 | 0.617 | 0.434 | 0.161 | 5.3 | 0.396 |
| static_coarse:60 | 0.805 | 0.808 | 0.272 | 0.424 | 0.348 | 0.146 | 6.7 | 0.853 |
| adversarial:0.3 | 0.885 | 0.883 | 0.260 | 0.846 | 0.645 | 0.163 | 3.8 | 1.936 |
| adversarial:1.0 | 0.905 | 0.903 | 0.170 | 0.808 | 0.650 | 0.160 | 2.8 | 5.600 |
| adversarial:3.0 | 0.896 | 0.894 | 0.198 | 0.866 | 0.663 | 0.143 | 4.1 | 3.357 |

Height predict-the-mean baseline MAE: 7.0 cm