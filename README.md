# Teaching Robots to Walk: Evaluating Reliability and Predicting Falls

**How can we tell whether a robot is learning to walk or just falling forward more slowly?** We measured how far two simulated robots moved, how often they shifted their weight and how long they stayed upright. We then tested whether their motion could warn us of a fall and whether additional training reliably improved performance.

[Team poster (PDF)](presentation/Team3_Locomotion_A0.pdf) · [Humanoid video](ddpg/bipedal-locomotion/assets/humanoid/twelve-transfers.mp4) · [Walker2d video](dp-dppo/walker2d/demo/P001.mp4) · [Fall warning replay](fall-prediction/walker2d/replay_91021.html)

[![Team 3 poster showing support transfers, paired walking trials, fall warnings and checkpoint selection](presentation/Team3_Locomotion_4K.png)](presentation/Team3_Locomotion_A0.pdf)

## What we found

| Question | Evidence | Contributor |
| --- | --- | --- |
| [Does emphasizing later steps help Humanoid keep walking?](ddpg/) | Uniform replay and the 72/36/20 schedule tied at 256 of 600 trials with at least six weight transfers. Across all three schedules, none of the 1,800 confirmation trials lasted 15 seconds. | Kaidi Kang |
| [Does fine-tuning help Walker2d?](dp-dppo/walker2d/) | On 100 matched starts, the fine-tuned diffusion policy (DPPO) gained **6.51 m** on average. It reached eight seconds in **98 trials**, up from 42. Four pairs lost distance. | Yuxiang Feng |
| [Can motion predict a fall?](fall-prediction/) | Offline alerts preceded 19 of 25 Walker2d falls and 35 of 40 Humanoid falls by 100–500 ms. Median lead times for timely warnings were 264 and 255 ms, respectively. | Koh Wei Long Dylan |
| [Should we always use the newer policy?](dsrl/) | Continuing DSRL training improved mean return for one of three training seeds. An exploratory selection rule improved two and retained the original policy for the third. | He Yangzhang |

The [PushT study](dp-dppo/pusht/) informed our evaluation methods. Walker2d used its own pretrained weights. DPPO updated the diffusion policy, while DSRL kept a separate diffusion network fixed and learned to steer its input noise.

The warning study used a separate 200 Walker2d pairs and 200 Humanoid episodes. All 25 held-out Walker2d falls came from the pretrained policy. We measured warnings offline. Recovery after an external push and the effect of feeding alerts back into the controller remain open questions.

## Check the results

Download the full repository and run this command from its top directory with Python 3.10 or later. It reads the archived CSV and JSON records using only the standard library.

```bash
python scripts/check_results.py
```

The [study guide](presentation/) links to the experiments and explains the different evaluation sets. To view the interactive replay, download the HTML file and open it in a browser.
