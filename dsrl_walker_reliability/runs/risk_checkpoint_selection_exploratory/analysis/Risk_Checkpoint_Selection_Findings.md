# Risk-aware checkpoint selection findings

This is an exploratory held-out evaluation on existing training seeds, not independent new-training-seed confirmation.

| Training seed | Selected model | Source return | Selected return | Return change | Early-rate change | Worst-20% change | Useful rule |
|---|---|---:|---:|---:|---:|---:|---|
| 2 | online_80k | 3649.98 | 3841.76 | +191.77 | -15.0 pp | +829.21 | True |
| 3 | source_0 | 3490.44 | 3490.44 | +0.00 | +0.0 pp | +0.00 | False |
| 4 | online_80k | 3663.67 | 3698.19 | +34.52 | -0.5 pp | +151.99 | True |

All three useful-effect rules passed: **False**.

Three-seed mean return change: **+75.43**; positive seeds: **2 / 3**.

No test-based checkpoint, threshold, seed, or endpoint replacement is permitted. A passing exploratory result still requires confirmation on newly trained independent seeds.
