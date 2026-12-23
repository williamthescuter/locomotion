# Actor-dose diagnostic results

No new training was performed. Each model used 32 fresh states, four candidates, and four follow-ups (512 candidate rollouts per model; 4,608 overall).

| Model | Q score | Realized return | Mean absolute Q error | Pearson | Spearman | Pairwise | Top-1 | Mean regret |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| source_0 | 1258.6047 | 1223.8633 | 53.4835 | -0.0130 | -0.0354 | 0.4878 | 0.2292 | -44.3856 |
| actor_50k | 1256.2531 | 1214.1546 | 53.5026 | 0.0717 | 0.0646 | 0.5330 | 0.2708 | -45.8054 |
| actor_200k | 1256.3022 | 1211.1879 | 54.3356 | 0.1997 | 0.1667 | 0.5712 | 0.2396 | -35.4601 |

## Paired action drift from source

- actor_50k_minus_source_0: mean RMS drift = 0.188689; per-seed means = 0.249720, 0.181955, 0.134392
- actor_200k_minus_source_0: mean RMS drift = 0.188925; per-seed means = 0.251471, 0.182014, 0.133291

These are descriptive diagnostics on shortened-training Walker2D checkpoints. They do not establish exact full-trajectory Q calibration or prove a unique causal mechanism.
