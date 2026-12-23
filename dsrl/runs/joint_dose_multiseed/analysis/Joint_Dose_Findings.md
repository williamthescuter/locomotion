# Official joint-dose control findings

This experiment used the unmodified official DSRL training path on the same fixed 8,004-transition replay files as the actor-only experiment. No new environment interactions or checkpoint replacement occurred.

## K=1 mean return by model

| Model | Seed 2 | Seed 3 | Seed 4 | Mean across seeds |
|---|---:|---:|---:|---:|
| source_0 | 3721.84 | 3494.87 | 3663.66 | 3626.79 |
| actor_50k | 3559.66 | 3565.69 | 3558.41 | 3561.25 |
| actor_200k | 3574.50 | 3416.91 | 3537.31 | 3509.57 |
| joint_50k | 2357.95 | 2036.45 | 2248.27 | 2214.22 |
| joint_200k | 2008.65 | 1697.24 | 1758.13 | 1821.34 |

## Prespecified contrasts

| Contrast | Per-seed return changes | Mean | Descriptive 95% interval | Positive seeds |
|---|---|---:|---:|---:|
| primary_joint200k_k1_minus_actor200k_k1 | -1565.86, -1719.67, -1779.18 | -1688.23 | [-1961.69, -1414.78] | 0 / 3 |
| joint200k_k1_minus_source_k1 | -1713.19, -1797.63, -1905.53 | -1805.45 | [-2044.94, -1565.96] | 0 / 3 |
| joint50k_k1_minus_actor50k_k1 | -1201.70, -1529.24, -1310.15 | -1347.03 | [-1761.51, -932.54] | 0 / 3 |
| joint50k_k1_minus_source_k1 | -1363.88, -1458.42, -1415.39 | -1412.56 | [-1530.14, -1294.99] | 0 / 3 |
| actor200k_k1_minus_source_k1 | -147.33, -77.96, -126.35 | -117.21 | [-205.59, -28.83] | 0 / 3 |
| joint200k_k4_minus_actor200k_k4 | -1740.15, -2066.08, -1696.36 | -1834.20 | [-2336.01, -1332.38] | 0 / 3 |
| joint200k_k4_minus_source_k4 | -1694.19, -1880.33, -1879.36 | -1817.96 | [-2084.23, -1551.69] | 0 / 3 |

## Interpretation limits

These are descriptive three-seed results on shortened-training MuJoCo Walker2D checkpoints. The joint arm uses official co-updates but still has no fresh environment data. Results do not establish a unique causal mechanism, full online DSRL behavior, real-robot performance, or strong population-level statistical guarantees.
