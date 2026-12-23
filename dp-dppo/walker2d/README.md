# Walker2d policy fine-tuning

The fine-tuned walker traveled **6.51 m farther on average** across 100 matched starts. It covered more ground in 96 pairs and less in four.

![Walker2d comparison with the pretrained policy on the left and DPPO on the right](demo/P001.png)

[Watch the synchronized comparison for pair P001](demo/P001.mp4). On the left, the pretrained policy crossed a health boundary at 3.280 s. The video holds its last frame while the fine-tuned policy on the right continues to 8 s.

## Training and evaluation

I started from the official pretrained Walker2d diffusion policy (EMA weights from `state_3000.pt`) and used DPPO to update the last 10 of 20 denoising steps. The policy generated four consecutive commands for six motors. Each command lasted 8 ms.

One training run used seed 8501, 40 parallel environments, 900 training iterations and 100 internal evaluation iterations. I used the predetermined final checkpoint `state_999.pt` for the comparison. Each pair shared a starting state and matched sampling randomness.

## Results

| Measure | Pretrained DP | Fine-tuned DPPO |
| --- | ---: | ---: |
| Mean net forward displacement | 17.116 m | 23.629 m |
| Mean duration | 6.508 s | 7.970 s |
| Reached the 8 s time limit | 42/100 | 98/100 |
| Stopped at a height or tilt boundary | 58/100 | 2/100 |
| Mean episode return | 2,950.48 | 3,946.43 |

Displacement equals final horizontal position minus starting position. A trial ended early if torso height left the open interval (0.8, 2.0) m or absolute pitch reached 1 radian. Return sums the rewards over the episode. All averages include early stops.

![Net forward displacement in 100 paired trials](figures/paired.png)

**Two instructive cases.** In P080 the fine-tuned walker was 2.965 m ahead when it stopped at 6.312 s. The other walker kept going and finished 2.445 m ahead. In P092 the pretrained walker lasted eight seconds but moved 0.381 m backward. The CSVs document these two pairs. The video above shows P001 only.

These results describe two fixed policies from one fine-tuning run under default simulation conditions. The study did not test recovery from external pushes.

## Recalculate the results

Run this command from the repository root with Python 3.9 or later. The script uses the standard library and requires no weights, simulator or GPU.

```bash
python dp-dppo/walker2d/summarize.py
```

The script checks the 200 recorded episodes against the 100 paired rows and recomputes the table and the displacement differences. It does not train or run either policy.

| Records | What to look for |
| --- | --- |
| [Episodes](results/episodes.csv) | Policy, pair ID, seeds, position change, duration and reason for stopping |
| [Paired differences](results/paired.csv) | Final and common-time differences, calculated as DPPO minus DP |
| [Training and validation](results/curves.csv) | 1,000 training or evaluation iterations, shown in the [training figure](figures/training.png) |
| [Duration figure](figures/continuity.png) | Fraction of trajectories still running at each time |

## Related team studies

I provided 200 **additional** pairs of Walker2d trajectories for the [fall prediction study](../../fall-prediction/). D developed and evaluated those predictors. H independently investigated how to improve a frozen diffusion policy in the [DSRL study](../../dsrl/).

## Scope and credits

**Contributor** [williamthescuter](https://github.com/williamthescuter)

This release contains the recorded results, figures, one synchronized video and a script for checking the evaluation. It excludes original training code and model weights. OpenAI Codex helped prepare the documentation and the summary script. The measurements come from the recorded simulation runs.

[Back to the two studies](../)
