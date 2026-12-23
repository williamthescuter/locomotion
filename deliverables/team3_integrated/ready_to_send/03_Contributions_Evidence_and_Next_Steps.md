# Team 3: Contributions, Evidence, and Next Steps

## Shared Research Question

**How should we evaluate whether learned bipedal locomotion is genuinely stable and whether additional training is genuinely reliable?**

Our three studies address different levels of this question. They are complementary research components, not entries in a direct algorithm leaderboard.

## 1. Yuxiang — DPPO on Walker2D

### Research role

Evaluate whether offline pretraining and reward-based online fine-tuning can produce continuous Walker2D locomotion and improve deployment performance under matched evaluation conditions.

### Method and current evidence

- Reproduced the official DPPO pipeline using the archived offline dataset, normalization statistics, and pretrained EMA weights.
- Verified MuJoCo rendering, GPU compatibility, closed-loop action generation, and initial online updates without changing the official DPPO training algorithm.
- The offline archive contains 1,187 trajectories and 999,762 transitions, from which 996,201 consecutive four-step samples were constructed.
- A demonstrated rollout remained within the environment’s healthy range for eight seconds and reached 22.536 m of horizontal displacement. This is an individual feasibility demonstration, not an estimate of mean performance.
- Initial training records show successful sampling and updates. The internal-validation and training-sampling averages were collected from different rounds and sampling conditions, so their difference does not establish improvement or degradation.

### Next step

Run paired, independent comparisons of the pretrained and fine-tuned checkpoints using matched initial states and evaluation rules. Report displacement, return, healthy-episode duration, valid sample counts, variability, failure cases, and computational cost.

### Claim boundary

Current evidence establishes a working DPPO pipeline and successful initial fine-tuning updates. It does not yet establish that fine-tuning improves walking performance.

## 2. Kaidi — DDPG on Humanoid-v5

### Research role

Determine whether repeated stepping represents a persistent and locally stable gait, rather than relying only on travel distance or return.

### Method and current evidence

- Trained DDPG policies for Humanoid-v5 and defined valid foot transfers using foot clearance, forward placement, load bearing, and non-fall conditions.
- Increased mean valid foot transfers from 0.20 to 4.90 across the early six-stage experiments.
- A later staged-replay policy completed 12 valid foot transfers and traveled 4.257 m in its best reported episode, but that episode ended at 5.67 s.
- All evaluation episodes ended before the 15-second target. Short-term alternating support has therefore been demonstrated, but persistent locomotion has not.
- The report identifies late-gait data scarcity, possible critic misranking, possible activation saturation, and a mismatch between immediate rewards and cycle-to-cycle recovery as important limitations.

### Next step

For policies that sustain multiple gait cycles, apply small perturbations and compare state measurements at successive same-foot loading events. Use a Poincaré-map formulation to test whether deviations decay across cycles and whether the evidence supports local orbital stability.

### Claim boundary

Twelve valid foot transfers in one episode is meaningful progress, but it is not proof of a stable limit cycle or reliable long-horizon walking.

## 3. Yangzhang — DSRL-NA on Walker2D

### Research role

Test whether additional actor or critic optimization reliably improves deployed behavior across independent training runs.

### Method and current evidence

- Used independent training seeds 2, 3, and 4 and matched evaluation seeds.
- For critic-only continuation, added 20k transitions and 50k action-critic updates while freezing the actor and other modules.
- Critic-only Best-of-4 return changes relative to the source checkpoints were **+78.08, −19.46, and +34.81**. The mean change was **+31.15**, with a descriptive 95% cross-seed interval of **[−90.26, +152.55]**. A stable improvement is not confirmed.
- For actor-only optimization, applied additional noise-actor updates with both critics and the 8,004-transition replay fixed and with no new environment interactions.
- After 200k actor-only updates, K=1 return changes were **−147.33, −77.96, and −126.35**. The mean change was **−117.21**, with a descriptive 95% cross-seed interval of **[−205.59, −28.83]**. All three seeds degraded under this protocol.
- A no-training follow-up diagnostic has been launched on the existing checkpoints. It evaluates 32 fresh states, four candidates, and four follow-ups per candidate for each of nine models, totaling 4,608 candidate rollouts. It measures critic-score alignment, realized returns, ranking quality, and paired action drift across actor doses.

### Next step

Complete the actor-dose diagnostic and determine whether stronger actor optimization is accompanied by greater action drift and weaker agreement between critic scores and realized returns. Report negative and inconclusive findings alongside any positive result.

### Claim boundary

The findings apply to shortened-training Walker2D checkpoints and the specified fixed-module interventions. They do not establish that full joint DSRL training fails, and they do not establish real-robot performance.

## Shared Interpretation

The three studies support a common evaluation discipline:

1. **Task performance:** measure return, displacement, duration, and failure under matched conditions.
2. **Gait stability:** distinguish repeated foot transfers from cycle-to-cycle recovery and local orbital stability.
3. **Optimization reliability:** replicate training interventions across independent seeds and compare model judgments with realized behavior.

Higher reward, greater distance, repeated stepping, or additional optimization should not individually be interpreted as reliable locomotion.

## Proposed Division of Remaining Work

- **Yuxiang:** complete DPPO paired evaluation and report pretrained-to-finetuned differences with variability and failure analysis.
- **Kaidi:** complete perturbation and gait-recurrence analysis for policies with multiple valid cycles.
- **Yangzhang:** complete the actor-dose critic-alignment and action-drift diagnostic and integrate the results into the reliability audit.
- **All three:** use the same high-level evaluation framework while preserving task-specific metrics and avoiding direct numerical comparisons across incompatible experimental conditions.
