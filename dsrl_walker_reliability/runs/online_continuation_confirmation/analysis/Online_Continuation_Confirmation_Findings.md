# Online continuation confirmation findings

The confirmation uses new evaluation seed pairs and all three independent training seeds. Development-seed pilot outcomes are not pooled into this analysis.

| Training seed | Source return | Online-80K return | Online−source | Source early rate | Online early rate |
|---|---:|---:|---:|---:|---:|
| 2 | 3676.61 | 3765.88 | +89.26 | 16.0% | 7.0% |
| 3 | 3537.23 | 3338.58 | -198.65 | 24.0% | 27.0% |
| 4 | 3761.61 | 3739.78 | -21.83 | 12.0% | 14.0% |

Three-seed mean online−source return change: **-43.74**, descriptive 95% interval [-404.43, +316.96].

Positive per-seed return changes: **1 / 3**. Mean early-termination-rate change: **-0.01**.

These results remain limited to shortened Walker2D online continuation. Three training seeds and MuJoCo early termination do not establish real-robot generalization or a unique causal mechanism.
