# Independent evaluation-seed holdout findings

The holdout uses 100 new environment/policy seed pairs for each model and training seed (900 new K=1 episodes). Checkpoints and the primary endpoint are unchanged.

| Training seed | Original joint−actor | Holdout joint−actor | Same direction | Holdout−original effect |
|---|---:|---:|:---:|---:|
| 2 | -1565.86 | -1297.87 | True | +267.99 |
| 3 | -1719.67 | -1770.18 | True | -50.51 |
| 4 | -1779.18 | -1783.12 | True | -3.94 |

Original three-seed mean: **-1688.23**, descriptive 95% interval [-1961.69, -1414.78].

Holdout three-seed mean: **-1617.06**, descriptive 95% interval [-2303.92, -930.19].

Same-direction per-seed contrasts: **3 / 3**. Original and holdout means have the same direction: **True**.

Holdout evaluation seeds add robustness to evaluation sampling, but they do not add independent training runs. Three-seed intervals remain descriptive, and no unique causal mechanism or real-robot generalization is established.
