# Online continuation pilot findings

This is a single-development-seed diagnostic, not independent confirmation. Online training added 80,000 fresh transitions while preserving official DSRL losses and update ratios.

| Model | K=1 mean return | Early termination |
|---|---:|---:|
| source_0 | 3603.50 | 17.0% |
| actor_200k_fixed | 3590.15 | 18.0% |
| joint_200k_fixed | 2005.40 | 98.0% |
| online_40k | 3175.71 | 29.0% |
| online_80k | 3788.64 | 5.0% |

| Contrast | Return change | Evaluation bootstrap 95% interval | Early-rate change |
|---|---:|---:|---:|
| primary_online80k_minus_source | +185.14 | [+35.88, +337.53] | -0.12 |
| online80k_minus_joint200k_fixed | +1783.25 | [+1607.34, +1951.39] | -0.93 |
| online80k_minus_actor200k_fixed | +198.49 | [+61.77, +339.22] | -0.13 |
| online40k_minus_source | -427.79 | [-729.18, -137.66] | +0.12 |
| online80k_minus_online40k | +612.93 | [+357.81, +877.25] | -0.24 |

Prespecified confirmation gate passed: **True**.

The gate only controls whether seeds 3 and 4 will be trained. A positive development result is not evidence of generalization until the separate confirmation evaluation is complete.
