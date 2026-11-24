# EHUNAM: presence kept, height hidden

MC1-05 + MC1-06 classroom, 7 people (a-g) + empty room, 4 Rx, 2 s windows. Windows: train=12354, val=3759, test=3780.

Heights: EHUNAM paper Table 7 (self-reported). Best of CNN and Ridge attackers reported.

Guess-the-average height error: seen people 7.1 cm, unseen people (leave-one-out) 8.3 cm. Presence chance: 0.500.

| method | presence bal. acc | empty recall | person recall | height err, unseen (cm) | height err, seen (cm) | distortion |
|---|---|---|---|---|---|---|
| none | 0.853 | 0.755 | 0.951 | 7.6 | 2.4 | 0.000 |
| static_coarse:2 | 0.945 | 0.970 | 0.920 | 7.4 | 2.4 | 0.024 |
| static_coarse:4 | 0.966 | 0.972 | 0.960 | 7.4 | 2.2 | 0.102 |
| static_coarse:15 | 0.868 | 0.844 | 0.892 | 7.8 | 4.0 | 0.421 |
| static_coarse:30 | 0.868 | 0.848 | 0.887 | 7.8 | 5.1 | 0.702 |
| static_coarse:60 | 0.931 | 0.938 | 0.925 | 8.0 | 5.6 | 0.915 |
| static_removal | 0.933 | 0.926 | 0.939 | 7.9 | 5.5 | 1.914 |

Person detected (recall) by activity:

| method | walk | jump | stand | lie down | sit/stand up | seated |
|---|---|---|---|---|---|---|
| none | 0.96 | 0.99 | 0.94 | 0.87 | 1.00 | 0.95 |
| static_coarse:2 | 1.00 | 1.00 | 0.87 | 0.90 | 1.00 | 0.77 |
| static_coarse:4 | 1.00 | 1.00 | 0.93 | 0.92 | 1.00 | 0.91 |
| static_coarse:15 | 1.00 | 1.00 | 0.89 | 0.94 | 1.00 | 0.55 |
| static_coarse:30 | 1.00 | 1.00 | 0.84 | 0.89 | 1.00 | 0.61 |
| static_coarse:60 | 1.00 | 1.00 | 0.92 | 0.97 | 1.00 | 0.68 |
| static_removal | 0.99 | 0.99 | 0.95 | 0.97 | 1.00 | 0.74 |