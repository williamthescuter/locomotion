# Fall warnings for Humanoid

**D developed and evaluated the predictor.** [K](../../ddpg/) supplied [200 recorded trials](data/humanoid_ddpg.csv.gz) from the DDPG controller checkpoint `ddpg_E_135000`. The simulations recorded torso motion at 15 ms intervals. All 200 trials ended in a fall.

The split contains 120 training trials, 40 validation trials and 40 test trials. The predictor uses a low torso height termination as the fall event. This study covers this specific controller checkpoint only.

## Results on held-out starts

![Timely warnings, median lead and false alarms per background minute for all five Humanoid models](comparison.png)

The validation procedure selected [model E](models/E.json). This feature set uses five current signals and their changes over the previous 210 ms. The letter E in the controller checkpoint name refers to a separate experiment.

| Test result for model E | Count or value |
| --- | ---: |
| Timely warning, 100–500 ms before the fall | 35/40 |
| Late warning only | 1/40 |
| No warning in the prediction window | 4/40 |
| Median lead among timely warnings | 255 ms |
| False alarms | 5 in 103.890 background seconds |
| False alarms per background minute | 2.888 |

Height alone (model A) caught 39 of 40 falls with a median lead of 165 ms. Model E gave a longer median lead among the falls it caught, but caught fewer falls. All five models exceeded the target of two false alarms per minute on the test set. Because every recording ended in a fall, false alarms during sustained successful walking remain unmeasured.

## Explore the data

- [Five-model comparison](comparison.csv), [validation](validation.csv), [test episodes](test_episodes.csv) and [recall intervals](recall_intervals.csv)
- [Data split](splits.csv), [predictor settings](settings.json) and [saved models](models/)

[Run the replay for seed 90018 and reproduce the analysis](../)
