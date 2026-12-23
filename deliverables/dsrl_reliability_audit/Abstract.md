# Abstract

**Problem.** Final return alone cannot identify whether a diffusion-policy reinforcement-learning system is limited by its actor, its critic, or their interaction. A positive result from one training run may also be mistaken for a reliable algorithmic improvement.

**Prior approach.** DSRL-NA keeps a diffusion generator fixed and learns a noise actor, an action critic, and a noise critic. We evaluate the original K=1 deployment and an added Best-of-4 intervention based on the official twin action critics.

**Insight.** Actor optimization, critic value learning, and deployed behavior should be measured separately and replicated across independent training runs.

**Method.** We conduct two prespecified controlled experiments using independent training seeds 2, 3, and 4 in MuJoCo Walker2D. Critic-only continuation adds 20k transitions and 50k action-critic updates while freezing the actor and other modules. Actor-only optimization applies 0, 50k, or 200k noise-actor updates with both critics and replay fixed and no new environment interactions. All comparisons use final checkpoints and common evaluation seeds.

**Results.** Critic-only K4 minus source K4 changes by +78.08, −19.46, and +34.81 across seeds: mean +31.15, descriptive 95% cross-seed interval [−90.26, +152.55]. Actor 200k K1 minus source K1 changes by −147.33, −77.96, and −126.35: mean −117.21, interval [−205.59, −28.83]. Critic-only continuation therefore does not confirm stable deployment improvement, whereas actor-only 200k optimization has a consistent negative effect under the fixed-critic, fixed-replay protocol. These results support deployment-level, multi-seed evaluation instead of inferring reliability from additional optimization alone. They do not establish that full joint DSRL training fails or that the findings transfer to real robots.
