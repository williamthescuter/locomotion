# Fall warnings for Walker2d

**D developed and evaluated the predictor.** [williamthescuter](../../dp-dppo/walker2d/) supplied 200 paired starts (91001–91200) from two fixed controllers. These 400 recordings are separate from the 100 pairs used to evaluate the walking policies.

| Controller | All trials | All falls | Test trials | Test falls | Test false alarms for model D |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Pretrained DP](data/walker_dp.csv.gz) | 200 | 105 | 40 | 25 | 15 in 232.752 background seconds |
| [Fine-tuned DPPO](data/walker_dppo.csv.gz) | 200 | 2 | 40 | 0 | 0 in 292.160 background seconds |

Each predictor trained on examples from both walking policies. Both trials from a start stayed together when splitting the data. A recorded fall meant torso height at or below 0.8 m or absolute pitch at or above 1 radian. Reaching the eight-second time limit counted as a timeout.

## Results on held-out starts

![Timely warnings, median lead and false alarms per background minute for all five Walker2d models](comparison.png)

[Model D](models/D.json) uses five current motion signals. On the test set, it warned in time for **19 of 25 falls**, with a median lead of **264 ms**. One fall had only a late warning and five had none in the prediction window. Model C caught more falls (22/25) but exceeded the validation target of two false alarms per background minute on the test set.

The pooled rate of 1.715 false alarms per minute masks a rate of **3.867 per minute on the pretrained policy**. Both fine-tuned falls occurred outside the test set, one in training and one in validation. Detection on fine-tuned falls therefore remains unknown.

## Explore the data

- [Interactive replay for seed 91021](replay_91021.html) — download and open in a browser. The model gave 264 ms of warning in this example. Its lead time happens to equal the median of all timely detections.
- [Five-model comparison](comparison.csv), [validation](validation.csv), [test episodes](test_episodes.csv) and [per-policy breakdown](../policy_metrics.csv)
- [Collection settings](collection_metadata.json), [data split](splits.csv), [predictor settings](settings.json) and [saved models](models/)

[Run the examples and reproduce the analysis](../)
