# Learning to walk on Humanoid-v5

**Kaidi Kang** · [English study](bipedal-locomotion/README.md) · [中文说明](bipedal-locomotion/README.zh-CN.md) · [Code and data](bipedal-locomotion/) · [Team overview](../)

A robot can move forward while falling. We counted a transfer when the next foot lifted more than 2 cm, landed at least 5 cm ahead and took at least 25% of body weight while the episode continued. We trained a DDPG controller and tested whether giving later steps more space in its training batches helped it keep walking.

[![Three replay schedules compared from the same starting pose](bipedal-locomotion/assets/figures/replay.gif)](bipedal-locomotion/assets/humanoid/comparison.mp4)

[Watch the comparison](bipedal-locomotion/assets/humanoid/comparison.mp4) · [Watch a twelve-transfer trial](bipedal-locomotion/assets/humanoid/twelve-transfers.mp4)

## Confirmation on fresh starts

Three training seeds per schedule each used the same 200 fresh starts. The numbers in the schedule names count examples from early, middle and late stages in each batch of 128.

| Replay schedule | At least 6 transfers | At least 7 transfers | Mean duration |
| --- | ---: | ---: | ---: |
| Uniform | 256/600 | 76/600 | 3.347 s |
| 48 / 48 / 32 | 217/600 | 29/600 | 3.122 s |
| 72 / 36 / 20 | 256/600 | 58/600 | 3.336 s |

None of these 1,800 trials lasted 15 seconds. The [full study](bipedal-locomotion/README.md#results) also reports 4,000 evaluations across two panels, each covering the starting checkpoint and nine continuations. The [fall warning study](../fall-prediction/humanoid/) used a separate 200 recordings from checkpoint E.

## Explore the experiment

Download the team repository and open [the offline demo](bipedal-locomotion/index.html) locally. For the [analysis and simulation commands](bipedal-locomotion/README.md#quick-start), start at the team repository root and enter the study directory once.

```bash
cd ddpg/bipedal-locomotion
```

[Confirmation CSVs](bipedal-locomotion/data/confirm/) · [Methods](bipedal-locomotion/docs/methods.md) · [Saved policies](bipedal-locomotion/checkpoints/)
