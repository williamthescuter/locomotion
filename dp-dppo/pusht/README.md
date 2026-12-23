# PushT Diffusion Policy

This Boston Dynamics PBL Locomotion subproject uses tabletop PushT simulation to study how training budget and checkpoint selection affect a visuomotor imitation policy. It provided experience with training, closed-loop evaluation and behavior analysis for the broader locomotion project. PushT weights were not transferred to Walker2d.

[Back to the two diffusion policy studies](../)

## Research questions and method

Can lower offline validation loss predict better closed-loop success? How do batch size and checkpoint choice affect performance under a shared evaluation protocol? LeRobot supplies the Diffusion Policy, trainer, preprocessing and evaluator. Gym-PushT supplies the simulator and geometric success signal. This project contributes the run design, shell launchers, checkpoint checks, paired comparisons and simulation-state replay instrumentation.

The policy conditions denoising on recent RGB observations and pusher state, predicts a sequence of 2D target positions and replans after executing a chunk. The recorded [LeRobot PushT dataset](https://huggingface.co/datasets/lerobot/pusht) snapshot had 206 episodes and 25,650 frames at 10 Hz.

## Training and checkpoints

The project first ran the official pretrained policy, then trained a BS8 model from random initialization. The 20K checkpoint achieved 0/50 on the early protocol. An inference-only experiment held that checkpoint fixed and varied action steps (2, 4, 8). A separate continuation restored training state and reached 175K. Weight reload and resumed updates were exercised, with scheduler state and learning rate inspected. Adam and RNG state equivalence was not tested value by value.

The main scratch runs compared BS64, BS128 and BS256 at 200K updates. The extended BS128 run saved checkpoints at 200K and 250K. Equal optimizer updates imply different nominal sample exposure. Use the original per-run configuration snapshot when available. The early policy fields and historical launchers here are inspection aids. A complete training configuration and resume state are not included.

## Formal evaluation

Each of eight policies/checkpoints was evaluated on the same 100 initial conditions using seed 3000, one synchronous environment and a 300-step episode cap. Success used the simulator flag. The archived geometric replay check used coverage greater than 0.95. Historical 50-episode and action-step experiments are stored separately.

| Policy | Batch | Checkpoint | Success |
| --- | ---: | ---: | ---: |
| Official | — | Pretrained | 59/100 |
| E12 | 64 | 200K | 61/100 |
| E15 | 128 | 175K | 74/100 |
| E15 | 128 | 200K | 66/100 |
| E19 | 256 | 175K | 61/100 |
| E19 | 256 | 200K | 67/100 |
| E20 | 128 | 200K | 69/100 |
| E20 | 128 | 250K | 78/100 |

E20-250K exceeded Official by 19 percentage points on this panel. The paired bootstrap interval was [7, 32] pp and the Holm-adjusted exact McNemar p-value was 0.046262 in the seven-comparison family. Within the same E20 training run, observed success rose from 69% to 78% while validation loss rose from 0.1634 to 0.2199. The paired interval was [−1, 19] pp and the Holm-adjusted p-value was 0.366234 in the separate three-comparison family.

![Formal100 success rates and marginal intervals](figures/formal100_success_ci.png)

![E20 validation loss by optimizer update](figures/e20_validation_loss.png)

## E20 checkpoint and access

The [E20 checkpoint](https://huggingface.co/WilliamFeng/pusht-dp-e20-bs128-250k) (batch size 128, 250,000 updates) had the highest success count on the shared panel, 78/100. The official policy had higher mean cumulative reward, 107.96 versus 87.56 for E20. See the [results table](results/formal100.csv). Access to the model weights may require permission.

## Check the recorded comparisons

Run this command from `dp-dppo/pusht/` with Python 3.10 or later. It only needs the standard library and [archived discordant counts](results/paired_counts.csv). No GPU, weights or simulator are required.

```bash
python analysis/paired_tests.py
```

The Holm-adjusted p-values are 0.046262 for Official versus E20-250K and 0.366234 for E20-200K versus E20-250K. The comparisons belong to different test families.

## Run a policy in simulation

Run from this directory on a compatible Linux environment. The historical notes report Python 3.12, LeRobot 0.7.0 and an NVIDIA CUDA environment. The dependency list records direct versions and does not lock the complete system.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
EPISODES=1 bash evaluation/evaluate.sh /path/to/exported-policy outputs/evaluation/smoke
bash evaluation/evaluate.sh /path/to/exported-policy outputs/evaluation/extended-formal100
```

Install a compatible CUDA-enabled PyTorch build using the official instructions for your platform. The smoke command is a loading and rollout check. Use a new output directory each time. The evaluation wrapper adapts the archived CLI flags and was statically checked for this release. Historical model inference used the local checkpoint path. For training, the archived shell launcher takes the original training config as its first argument and expects tmux. For continuation, preserve the corresponding optimizer, scheduler, RNG and step files alongside the weights and use the original resume configuration.

## Failure analysis and demonstrations

Pixel-derived OpenCV overlap misclassified three inspected successful episodes. The archived wrapper records object pose, pusher pose and geometric Coverage from simulator state. Two **E15** replays at environment seed 3000 illustrate a behavioral contrast. The 175K replay succeeded in 178 steps at 0.950917 Coverage. The 200K replay stalled near 0.620394 and failed at 300 steps. These single episodes are separate from the **E20** result.

![E15 ground-truth replays](figures/e15_coverage.png)

The [success video](demo/bs8_175k_success.mp4) and [failure video](demo/bs8_175k_failure.mp4) are from the earlier BS8 continuation evaluation. They are separate from both the E15 ground-truth replays and the formal E20 evaluation.

## Reproducibility and limitations

The supplied comparison script reproduces exact p-values and Holm adjustment from archived paired counts without installing ML dependencies. Bootstrap intervals are transcribed from the recorded analysis. The full per-episode formal evaluation matrix, final replay runner and raw two-episode replay CSVs are not included. The E20 result comes from one independent training run and the seed panel was reused during checkpoint selection. Generalization across training seeds, independent panels, tasks and hardware remains untested. The demo and data provenance are described in [release checks](RELEASE_CHECKS.md).

See the [file manifest](FILE_MANIFEST.md) for package contents.

## Acknowledgements and references

- [LeRobot](https://github.com/huggingface/lerobot) and the [official PushT checkpoint](https://huggingface.co/lerobot/diffusion_pusht)
- [Gym-PushT](https://github.com/huggingface/gym-pusht)
- Chi et al., [Diffusion Policy: Visuomotor Policy Learning via Action Diffusion](https://roboticsproceedings.org/rss19/p026.html), RSS 2023
