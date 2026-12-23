# Team 3 Integrated Presentation Outline

## Central Question

**How should we evaluate whether learned bipedal locomotion is genuinely stable and whether additional training is genuinely reliable?**

## Slide 1 — Research Motivation

**Suggested presenter: Yuxiang**

- Locomotion systems are often summarized by return or travel distance.
- A falling robot can still accumulate reward or displacement.
- Repeated stepping does not necessarily imply a stable gait.
- Additional training does not necessarily improve deployment reliability.

## Slide 2 — A Shared Three-Level Evaluation Framework

**Suggested presenter: Yuxiang**

- **Task performance:** return, displacement, duration, failures, and computational cost.
- **Gait stability:** valid foot transfers, gait recurrence, perturbation recovery, and limit-cycle evidence.
- **Optimization reliability:** actor–critic behavior, multi-seed repeatability, and agreement between predicted value and realized outcomes.
- Clarify that the three studies are complementary and are not a direct algorithm ranking.

## Slide 3 — DPPO: From Offline Pretraining to Online Fine-Tuning

**Suggested presenter: Yuxiang**

- Official offline demonstrations and pretrained diffusion weights.
- Diffusion-based action-chunk generation.
- Reward-based online fine-tuning with value estimation and PPO-style updates.
- Verified simulation, rendering, and closed-loop execution pipeline.

## Slide 4 — DPPO: Current Evidence and Paired Evaluation

**Suggested presenter: Yuxiang**

- Present the closed-loop walking demonstration and initial training records.
- Explain why averages from different sampling rounds cannot establish a fine-tuning effect.
- Introduce matched pretrained-versus-finetuned comparisons.
- Report displacement, return, healthy duration, variability, failures, and computational cost.

## Slide 5 — DDPG: Measuring Valid Foot Transfers

**Suggested presenter: Kaidi**

- Humanoid-v5 observation and action space.
- Actor–critic learning with exploration during training and deterministic evaluation.
- Strict valid-foot-transfer definition: clearance, forward placement, load bearing, and non-fall conditions.
- Explain why distance alone is insufficient.

## Slide 6 — DDPG: From Initial Steps to Repeated Alternating Support

**Suggested presenter: Kaidi**

- Mean valid foot transfers increased from 0.20 to 4.90 across the early six-stage experiments.
- Present the checkpoint-selection evidence and training modifications.
- Show the best staged-replay episode with 12 valid transfers and 4.257 m displacement.
- Include failure cases rather than showing only the best rollout.

## Slide 7 — DDPG: Why Repeated Stepping Is Not Yet a Stable Limit Cycle

**Suggested presenter: Kaidi**

- All evaluation episodes ended before 15 seconds.
- The 12-transfer episode ended at 5.67 seconds.
- Introduce same-foot loading events and the Poincaré-map formulation.
- Explain the planned perturbation and cycle-to-cycle recovery tests.

## Slide 8 — DSRL-NA: Separating Actor and Critic Interventions

**Suggested presenter: Yangzhang**

- Fixed diffusion generator with a learned noise actor, action critic, and noise critic.
- Explain K=1 deployment and Best-of-4 action selection using the twin action critics.
- Introduce independent training seeds 2, 3, and 4.
- Distinguish critic-only continuation from actor-only optimization.

## Slide 9 — DSRL-NA: Multi-Seed Results

**Suggested presenter: Yangzhang**

- Critic-only K4 changes: +78.08, −19.46, and +34.81; no stable cross-seed improvement is confirmed.
- Actor-only 200k K1 changes: −147.33, −77.96, and −126.35; all three seeds degraded under the controlled protocol.
- Emphasize that actor-only training used fixed critics, fixed replay, and no new environment interactions.
- State the descriptive intervals and avoid claiming population-level significance from three seeds.

## Slide 10 — DSRL-NA: Failure Analysis and Follow-Up Diagnostic

**Suggested presenter: Yangzhang**

- Show the qualitative source-versus-actor200k walking comparison.
- Introduce two candidate mechanisms: critic-error overoptimization and fixed-data overfitting.
- Present the no-training diagnostic over nine existing models and 4,608 candidate rollouts.
- Measure Q-versus-return alignment, ranking quality, and paired action drift; do not present pending results as completed findings.

## Slide 11 — Shared Conclusions Across the Three Studies

**Suggested presenter: all three, one point each**

- **Yuxiang:** fine-tuning effects require matched pretrained-versus-finetuned evaluation.
- **Kaidi:** repeated stepping requires recurrence and recovery evidence before it can be called stable locomotion.
- **Yangzhang:** additional optimization requires multi-seed deployment evaluation and critic-alignment checks.
- Shared conclusion: no single score or successful rollout is sufficient evidence of reliable locomotion.

## Slide 12 — Remaining Work and Integration

**Suggested presenter: all three**

- Complete DPPO paired evaluation.
- Complete Humanoid perturbation and gait-recurrence analysis.
- Complete DSRL actor-dose critic-alignment and action-drift analysis.
- Preserve explicit limitations and negative results in the final report.
- Use the shared framework without directly ranking incompatible robots, tasks, or training budgets.
