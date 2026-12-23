# DSRL-NA Individual Presentation
## English Speaker Script — Approximately 5–6 Minutes

### Slide 1 — Title | 0:00–0:30

Good evening. Today I will present my individual work on DSRL-NA. My question is simple: if we keep training one part of the system, will the complete policy become more reliable? I studied this question in MuJoCo Walker2D with three independent training seeds. The main result is that critic-only updates gave inconsistent changes, while two hundred thousand actor-only updates reduced return in all three seeds.

### Slide 2 — System and Question | 0:30–1:15

First, here is the system. DSRL-NA keeps the diffusion generator fixed. It trains a noise actor to steer the generator, an action critic to score real actions, and a noise critic to guide actor learning. At deployment, K equals one means that we sample and execute one action chunk. I also added K equals four as a test-time intervention. It selects the best of four chunks using twin action critics. This selection step is my addition, not a standard step from the original paper. My question is whether optimizing one module reliably improves the deployed policy.

### Slide 3 — Controlled Interventions | 1:15–1:55

I used two controlled interventions, starting from the same source checkpoints. For the critic-only arm, I collected twenty thousand new transitions and applied fifty thousand action-critic updates. The actor and the other modules were frozen. For the actor-only arm, I applied zero, fifty thousand, or two hundred thousand noise-actor updates. Both critics and the replay data were fixed, with no new environment interaction. I used seeds two, three, and four, one hundred paired evaluation episodes per method, and final checkpoints only. This design separates the effect of each intervention.

### Slide 4 — Critic-Only Result | 1:55–2:40

Here is the critic-only result. The comparison is the return change from source K four to critic-only K four within each seed. Seed two improved by seventy-eight point zero eight. Seed three decreased by nineteen point four six. Seed four improved by thirty-four point eight one. The mean change was positive thirty-one point one five, but the descriptive ninety-five percent interval ranged from negative ninety point two six to positive one hundred fifty-two point five five. So the average was positive, but the direction was not consistent across seeds. This experiment does not confirm a stable improvement from additional critic training.

### Slide 5 — Actor-Only Result | 2:40–3:30

The actor-only result was more consistent. After two hundred thousand updates, K one return decreased in every seed. The changes were negative one hundred forty-seven point three three, negative seventy-seven point nine six, and negative one hundred twenty-six point three five. The mean decrease was one hundred seventeen point two one, and the descriptive interval stayed below zero. Early termination also increased by ten, seven, and sixteen percentage points, although its cross-seed interval still crossed zero. Therefore, the main supported result is the return decrease, not a guaranteed increase in falls. More actor optimization did not improve deployment under these fixed-critic and fixed-replay conditions.

### Slide 6 — Qualitative Failure Case | 3:30–4:05

This paired example shows what the numerical change can look like. It uses training seed two and the same environment and policy seeds for both models. The source policy completed one thousand raw steps and achieved a return of three thousand eight hundred forty-five. After two hundred thousand actor-only updates, the policy terminated after three hundred ninety-six steps with a return of one thousand three hundred fifty-seven. This is only one illustrative case. It was selected after the main metrics were fixed, and it was not used to calculate the quantitative results.

### Slide 7 — Follow-Up Diagnostic | 4:05–4:50

I completed the follow-up diagnostic without further training. It covered nine existing models and four thousand six hundred eight candidate rollouts. The mean Spearman correlation was negative zero point zero three five for the source, positive zero point zero six five at fifty thousand updates, and positive zero point one six seven at two hundred thousand updates. Therefore, critic ranking did not show a simple decline with actor dose. The paired action RMS drift was zero point one eight eight seven at fifty thousand and zero point one eight eight nine at two hundred thousand. Drift appeared by fifty thousand updates and barely changed at two hundred thousand. These results do not support a simple explanation that progressively worse critic ranking caused the return loss. But they do not identify the actual mechanism. This is an initial-state audit, not exact full-trajectory calibration.

### Slide 8 — Conclusions and Limits | 4:50–5:35

To conclude, additional critic-only training did not confirm a stable K four gain under my protocol. Actor-only training with two hundred thousand updates reduced K one return in all three seeds. My contribution is a reproducible audit that connects module optimization with value ranking and deployed behavior. The scope is limited to shortened Walker2D training and these specific interventions. The results do not show that full joint DSRL training fails, and they do not directly describe real robots or other tasks. The next steps are to add more seeds, matched joint-dose controls, trajectory-level value audits, and more tasks. Thank you. I welcome your questions.
