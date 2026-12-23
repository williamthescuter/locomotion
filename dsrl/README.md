# DSRL and checkpoint selection on Walker2d

**He Yangzhang** · [Team poster and study guide](../presentation/) · [Back to the project](../)

We kept the pretrained diffusion network frozen and learned to choose its input noise. We evaluated DSRL on its own policies, independently of the [DPPO fine-tuning study](../dp-dppo/walker2d/).

## Results on the team poster

| Study | Evaluation | Mean return change across training seeds |
| --- | --- | ---: |
| [80,000 more training steps](runs/online_continuation_confirmation/analysis/Online_Continuation_Confirmation_Findings.md) | 100 new matched pairs per seed. Mean return improved on one of three seeds. | −43.74 |
| [Exploratory checkpoint selection](runs/risk_checkpoint_selection_exploratory/analysis/Risk_Checkpoint_Selection_Findings.md) | 1,800 validation and 1,200 test episodes. The rule selected the 80k checkpoint on seeds 2 and 4 and kept the original on seed 3. | +75.43 |

Return is the sum of rewards in an episode. The selection rule considers early stops and returns in the worst 20% of episodes. The two studies used different evaluation panels. Their changes each compare against the source policy within that study. Confirmation on new training seeds 5–7 remains open.

From the team repository root, `python scripts/check_results.py` reads the saved episode results for both studies. A working simulator and trained weights are unnecessary for this check.

## Research archive

- [Runs and analyses](runs/) include the training protocols, episode records and figures.
- [DSRL report and slides](deliverables/dsrl_reliability_audit/) cover the separate actor and critic experiments below.
- [Earlier team drafts](deliverables/team3_integrated/) predate the four-contributor poster.
- [Research notes](research/) give background on the project.

Large model checkpoints and replay buffers are omitted. The training commands below document the original environment and require a separate workspace.

---

## More Updates, Less Reliability?

**A controlled multi-seed audit of actor and critic training in DSRL**

This project studies whether additional optimization of a single DSRL-NA module improves deployed walking reliability. Using three independent training seeds in MuJoCo Walker2D, we isolate action-critic continuation and noise-actor optimization, evaluate original K=1 deployment and an added K=4 candidate-selection intervention, and release protocols, code, raw per-episode results, validation files, figures, and a rendered comparison video.

## Abstract

**Problem.** Final return alone cannot identify whether a diffusion-policy RL system is limited by its actor, its critic, or the interaction between them. A positive result from one training run can also be mistaken for a reliable algorithmic improvement.

**Prior approach.** DSRL-NA keeps a diffusion generator fixed and learns a noise actor, an action critic, and a noise critic. We use the official action critic for an additional Best-of-4 deployment intervention, while treating K=1 as the original deployment condition.

**Insight.** Actor optimization, critic value learning, and deployed behavior should be evaluated separately and replicated across independent training runs.

**Method.** For critic-only continuation, we add 20k transitions and 50k action-critic updates while freezing the actor and other modules. For actor-only optimization, we apply 0, 50k, or 200k noise-actor updates with both critics and replay fixed and no new environment interactions. All comparisons use prespecified final checkpoints, common evaluation seeds, and training seeds 2, 3, and 4.

**Results.** Critic-only K4 minus source K4 changes by +78.08, −19.46, and +34.81 across the three seeds: mean +31.15, descriptive 95% cross-seed interval [−90.26, +152.55]. Actor 200k K1 minus source K1 changes by −147.33, −77.96, and −126.35: mean −117.21, interval [−205.59, −28.83]. The first experiment does not confirm stable improvement; the second shows a consistent negative effect under its controlled protocol.

## Key findings

| Intervention | Primary endpoint | Seed 2 | Seed 3 | Seed 4 | Cross-seed summary |
|---|---|---:|---:|---:|---|
| Critic-only | K4 return change | +78.08 | −19.46 | +34.81 | Mean +31.15; interval crosses zero |
| Actor-only | 200k K1 return change | −147.33 | −77.96 | −126.35 | Mean −117.21; interval below zero |
| Actor-only | 200k K1 early-termination change | +10 pp | +7 pp | +16 pp | Mean +11 pp; interval crosses zero |

Additional findings:

- Critic-only continuation increased mean Spearman correlation by **0.0375**, but average pairwise ordering after continuation was only **51.6%**, close to the 50% random reference. Top-1 accuracy did not consistently improve.
- None of the three training seeds had monotonically nondecreasing K1 return across actor doses 0, 50k, and 200k.
- Actor 200k K4 effects were mixed: **+45.96, +185.75, and −183.00**. K4 did not consistently compensate for the K1 degradation.
- A prior seed-1 joint-training improvement did not replicate across seeds 2–4. We therefore do not present that single-run result as a general improvement.

## Quantitative results

### Critic-only continuation

![Critic-only primary result](runs/critic_continuation_multiseed/analysis/multiseed_primary_replication.png)

![Critic ranking audit](runs/critic_continuation_multiseed/analysis/multiseed_critic_ranking.png)

### Actor-only optimization

![Actor primary result](runs/actor_dose_multiseed/analysis/actor_dose_primary_contrasts.png)

![Actor dose response](runs/actor_dose_multiseed/analysis/actor_dose_response.png)

## Qualitative result

The rendered example uses training seed 2, environment seed `53040`, and policy seed `64040`. The source K1 policy completes 1000 raw steps with return 3845.32; the actor-200k K1 policy terminates after 396 raw steps with return 1356.54.

![Walker comparison poster](runs/qualitative/source_vs_actor200k_seed2_poster.png)

[Play the rendered MP4 comparison](runs/qualitative/source_vs_actor200k_seed2.mp4)

This case was selected after the confirmatory metrics were fixed. It is an illustrative visualization only and is never used to estimate quantitative effects.

## Experimental design

| Component | Critic-only protocol | Actor-only protocol |
|---|---|---|
| Source | Each seed's own 400k checkpoint | Same source checkpoints |
| Independent training seeds | 2, 3, 4 | 2, 3, 4 |
| Optimization | 50k additional action-critic updates | 0, 50k, 200k noise-actor updates |
| New data | 20k transitions per continuation arm | None |
| Frozen | Actor, noise critic, entropy, corresponding optimizers | Action/noise critics, targets, entropy, related optimizers, replay |
| Primary comparison | Critic-only K4 − source K4 | Actor 200k K1 − source K1 |
| Evaluation | 100 paired episodes per model/method | Same 100 pairs for every model/method |
| Full episodes | 1,800 | 1,800 |
| Candidate audit | 4,608 candidate rollouts | Not applicable |

K=4 samples four action chunks and selects `argmax_i min(Q1(s, ai), Q2(s, ai))`. It is an added inference-time intervention, **not** original DSRL deployment. Early termination is a MuJoCo environment proxy, not human-annotated falls.

## Repository layout

```text
.
├── multiseed_confirmation_protocol.json
├── actor_dose_protocol.json
├── run_critic_multiseed_confirmation.sh
├── run_actor_dose_multiseed.sh
├── upstream/
│   ├── train_dsrl_critic_continuation.py
│   ├── train_dsrl_actor_dose.py
│   ├── evaluate_dsrl_candidates.py
│   └── render_walker_comparison.py
├── runs/
│   ├── analyze_critic_multiseed_confirmation.py
│   ├── analyze_actor_dose_multiseed.py
│   ├── critic_continuation_multiseed/analysis/
│   ├── actor_dose_multiseed/analysis/
│   └── qualitative/
├── Critic_Multiseed_Confirmation_Findings.md
└── Actor_Dose_Multiseed_Findings.md
```

## Original training environment

The following commands assume a separate Linux workspace. In that workspace `cloud_setup.sh` expects an independent DSRL Git clone at `./dsrl/.git` beside the script, plus the local `uv` executable. The team checkout contains an `upstream/` export. Running setup directly in this directory will fail the clone check.

Keep the published results intact. Both training launchers stop if their destination already exists. Prepare a fresh workspace with the scripts and dependencies before attempting a rerun. The archive already contains `runs/critic_continuation_multiseed/` and `runs/actor_dose_multiseed/`.

The tested environment is Linux with CUDA, MuJoCo 2.1, D4RL, Python 3.10, and an RTX 5090. The upstream DSRL/DPPO code and the required pretrained DPPO checkpoint and normalization files must be available. The base-policy configuration uses:

```text
./dppo/log/gym/walker2d-medium-v2/
```

Review `cloud_setup.sh` before running it. In particular, adapt the `UV` path to the local installation. The script creates an isolated project environment and does not start training.

```bash
bash cloud_setup.sh
```

The RTX 5090 setup uses a Blackwell-compatible PyTorch build rather than the upstream pinned version. This is a runtime compatibility change, not an algorithmic change.

## Original actor and critic training commands

Run the critic protocol first because the actor protocol uses its source checkpoints and saved replay files. Training scripts intentionally refuse to reuse an existing output directory.

```bash
bash run_critic_multiseed_confirmation.sh
.venv/bin/python runs/analyze_critic_multiseed_confirmation.py

bash run_actor_dose_multiseed.sh
.venv/bin/python runs/analyze_actor_dose_multiseed.py
```

The scripts verify checkpoint integrity, frozen modules, replay hashes, evaluation seed sequences, and expected episode counts. Do not replace training seeds, final checkpoints, or endpoints based on observed numerical results.

## Render a qualitative comparison

After training, copy the rendering script beside the DSRL modules so its imports resolve, then provide two checkpoints and a fixed seed pair:

```bash
cp upstream/render_walker_comparison.py dsrl/
cd dsrl
../.venv/bin/python render_walker_comparison.py \
  --config ../runs/critic_continuation_multiseed/seed2/config.yaml \
  --source-checkpoint /path/to/source/final.zip \
  --actor-checkpoint ../runs/actor_dose_multiseed/seed2/training/actor_200000.zip \
  --output ../runs/qualitative/source_vs_actor200k_seed2.mp4 \
  --env-seed 53040 \
  --policy-seed 64040
```

The script writes an MP4, a poster PNG, and metadata containing checkpoint hashes and realized episode outcomes. It does not modify either checkpoint.

## Limitations

1. Three training seeds remain a small replication sample. Cross-seed Student-t intervals are descriptive with df=2.
2. Episode and state bootstrap intervals describe evaluation variability, not independent training-run variability.
3. The actor-only protocol deliberately freezes critics and replay. Its negative result does not show that full joint DSRL training must fail.
4. Actor optimization uses a fixed replay of 8,004 transitions, not the source run's complete historical replay.
5. Each candidate's realized return is estimated with four paired follow-up rollouts, not an exact expected Q label.
6. All experiments use shortened MuJoCo Walker2D training. They do not establish real-robot performance or generalization to other tasks.
7. K=4 is an added test-time intervention, and early termination is not human-annotated fall rate.

## References

- Wagenmaker et al. [Steering Your Diffusion Policy with Latent Space Reinforcement Learning](https://arxiv.org/abs/2506.15799). CoRL 2025.
- Todorov, Erez, and Tassa. *MuJoCo: A physics engine for model-based control.* IROS 2012.
- Fu et al. [D4RL: Datasets for Deep Data-Driven Reinforcement Learning](https://arxiv.org/abs/2004.07219). 2020.
- BlendED Boston Dynamics PBL. *Session 7: Final project outcome and scientific reporting.* December 11, 2026.
