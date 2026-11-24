# EHUNAM: presence kept, height hidden

MC1-05 + MC1-06 classroom, 7 people (a-g) + empty room, 4 Rx, 2 s windows. Windows: train=12354, val=3759, test=3780.

Heights: EHUNAM paper Table 7 (self-reported). Best of CNN and Ridge attackers reported.

Guess-the-average height error: seen people 7.1 cm, unseen people (leave-one-out) 8.3 cm. Presence chance: 0.500.

| method | presence bal. acc | empty recall | person recall | height err, unseen (cm) | height err, seen (cm) | distortion |
|---|---|---|---|---|---|---|
| none | 0.853 | 0.755 | 0.951 | 7.6 | 2.4 | 0.000 |
| noise:1.0 | 0.865 | 0.871 | 0.859 | 7.6 | 2.5 | 1.000 |
| freq_pool:15 | 0.868 | 0.854 | 0.881 | 8.3 | 4.5 | 0.443 |
| static_removal | 0.933 | 0.926 | 0.939 | 7.9 | 5.5 | 1.914 |
| static_coarse:60 | 0.931 | 0.938 | 0.925 | 8.0 | 5.6 | 0.915 |
| adversarial:1.0 | 0.960 | 0.961 | 0.960 | 7.5 | 2.4 | 2.953 |
| adversarial:3.0 | 0.968 | 0.965 | 0.970 | 7.5 | 1.7 | 4.449 |

Person detected (recall) by activity:

| method | walk | jump | stand | lie down | sit/stand up | seated |
|---|---|---|---|---|---|---|
| none | 0.96 | 0.99 | 0.94 | 0.87 | 1.00 | 0.95 |
| noise:1.0 | 0.93 | 0.89 | 0.88 | 0.73 | 0.91 | 0.82 |
| freq_pool:15 | 1.00 | 1.00 | 0.78 | 0.88 | 1.00 | 0.65 |
| static_removal | 0.99 | 0.99 | 0.95 | 0.97 | 1.00 | 0.74 |
| static_coarse:60 | 1.00 | 1.00 | 0.92 | 0.97 | 1.00 | 0.68 |
| adversarial:1.0 | 1.00 | 1.00 | 0.93 | 0.92 | 1.00 | 0.91 |
| adversarial:3.0 | 1.00 | 1.00 | 0.94 | 0.93 | 1.00 | 0.95 |