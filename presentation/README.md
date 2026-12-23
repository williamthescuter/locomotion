# Teaching Robots to Walk: Evaluating Reliability and Predicting Falls

**Team 3** · Yuxiang Feng, Kaidi Kang, Koh Wei Long Dylan and He Yangzhang

[Download the A0 poster (PDF)](Team3_Locomotion_A0.pdf) · [Open the 4K image (PNG)](Team3_Locomotion_4K.png) · [Project overview](../)

[![Team poster with four studies of simulated robot walking](Team3_Locomotion_4K.png)](Team3_Locomotion_A0.pdf)

## A guide to the four studies

1. **Walking involves a change of support.** In the [Humanoid video](../ddpg/bipedal-locomotion/assets/humanoid/twelve-transfers.mp4), the robot keeps moving forward after its last successful weight transfer. The [DDPG study](../ddpg/) tracks how often the opposite foot actually takes the load.
2. **A longer trial can change the outcome.** In [Walker2d pair P001](../dp-dppo/walker2d/demo/P001.mp4), the pretrained walker stops at 3.280 s. The video freezes its last frame as the fine-tuned walker continues to 8 s. The [paired results](../dp-dppo/walker2d/results/paired.csv) include all 100 starts. They describe two fixed policies from a single fine-tuning run.
3. **Warnings have a cost.** In the [interactive replay](../fall-prediction/walker2d/replay_91021.html), an alert at 3.288 s precedes a fall at 3.552 s. Download the HTML file and open it locally. Across the [held-out tests](../fall-prediction/), false alarms averaged 1.715 per eligible background minute on Walker2d and 2.888 on Humanoid.
4. **Later checkpoints can perform worse.** The [DSRL continuation test](../dsrl/runs/online_continuation_confirmation/analysis/Online_Continuation_Confirmation_Findings.md) compared 100 fresh pairs for each of three training seeds. A [separate exploratory study](../dsrl/runs/risk_checkpoint_selection_exploratory/analysis/Risk_Checkpoint_Selection_Findings.md) evaluated checkpoint selection using 1,800 validation episodes and 1,200 test episodes. Independent training seeds are needed to establish whether this rule generalizes.

## Which trials belong together?

| Study | Evaluation set | What it measures |
| --- | --- | --- |
| Humanoid DDPG | 3 replay schedules × 3 training seeds × 200 starts | Weight transfers and walking duration |
| Walker2d DPPO | 100 matched pairs | Change in distance and duration after fine-tuning |
| Fall prediction | 200 other Walker2d pairs and 200 Humanoid recordings from checkpoint E | Held-out warning timing and false alarms |
| Walker2d DSRL | Independent policies, with separate continuation and selection tests | Return across training seeds and performance in poor episodes |

The [PushT experiment](../dp-dppo/pusht/) was a tabletop study of how to evaluate a diffusion policy. The DSRL selection study evaluated its own policies. We compare results within each experiment because the robots, stopping rules and rewards differ.

All experiments ran in simulation under standard conditions. We did not apply external pushes or test whether a warning could help a controller regain balance.
