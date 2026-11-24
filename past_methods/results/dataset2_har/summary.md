# EHUNAM activity recognition before vs after obfuscation

Data: MC1-05 + MC1-06 HAR, 6 activities, 7 people, 4 Rx. Windows (2 s): train=9430, val=2874, test=2889.

Chance: activity 16.7 %, identity 14.3 %.

| method | act acc | act F1 | raw HAR model acc | ID acc (chrono) | ID acc (cross-act) | naive ID acc | height MAE cm | distortion |
|---|---|---|---|---|---|---|---|---|
| none | 0.885 | 0.883 | 0.885 | 0.852 | 0.694 | 0.852 | 2.9 | 0.000 |
| noise:0.5 | 0.745 | 0.742 | 0.355 | 0.749 | 0.693 | 0.690 | 3.4 | 0.250 |
| noise:1.0 | 0.679 | 0.678 | 0.215 | 0.686 | 0.618 | 0.433 | 4.4 | 1.000 |
| noise:2.0 | 0.456 | 0.454 | 0.174 | 0.567 | 0.408 | 0.270 | 6.1 | 3.999 |
| freq_pool:15 | 0.720 | 0.718 | 0.183 | 0.616 | 0.478 | 0.173 | 5.1 | 0.415 |
| static_removal | 0.763 | 0.766 | 0.181 | 0.363 | 0.323 | 0.150 | 6.7 | 1.644 |
| static_coarse:15 | 0.789 | 0.790 | 0.257 | 0.617 | 0.437 | 0.172 | 4.7 | 0.396 |
| static_coarse:60 | 0.733 | 0.736 | 0.246 | 0.487 | 0.345 | 0.133 | 6.0 | 0.853 |
| adversarial:0.3 | 0.868 | 0.865 | 0.221 | 0.826 | 0.620 | 0.175 | 2.6 | 1.698 |
| adversarial:1.0 | 0.901 | 0.899 | 0.174 | 0.839 | 0.661 | 0.170 | 4.3 | 3.566 |
| adversarial:3.0 | 0.877 | 0.876 | 0.192 | 0.800 | 0.677 | 0.151 | 3.1 | 4.482 |

Height predict-the-mean baseline MAE: 7.0 cm