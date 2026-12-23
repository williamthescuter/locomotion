# Can a robot’s motion warn of a fall?

**D developed the fall predictors and evaluated their warnings.** [williamthescuter](../dp-dppo/walker2d/) supplied the Walker2d recordings. [K](../ddpg/) supplied the Humanoid recordings. The study covers 600 simulated episodes. The predictors read recorded motion and never changed the walking commands.

| Study | Recordings | Warning model | Timely warnings / test falls | Median lead | False alarms per background minute |
| --- | ---: | --- | ---: | ---: | ---: |
| [Walker2d with DP and DPPO](walker2d/) | 200 matched pairs | D | 19/25 | 264 ms | 1.715 |
| [Humanoid with DDPG](humanoid/) | 200 episodes | E | 35/40 | 255 ms | 2.888 |

D selected a feature set on each robot’s validation data. The letters A–E denote feature sets. The two robots have different dynamics, fall definitions and test populations. Their scores cannot establish which walking algorithm is better.

## One Walker2d example

At starting seed **91021**, the warning sounded at 3.288 s. The pretrained walker fell at 3.552 s. From the same starting state, the fine-tuned walker completed eight seconds without an alarm.

![In a matched Walker2d trial the pretrained policy triggers an alert before its torso crosses the height limit. The fine-tuned policy completes the trial.](figures/paired_warning_example.png)

[Download the interactive replay](walker2d/replay_91021.html) and open it locally in a browser. The page is self-contained. It shows the first held-out pair in seed order with a pretrained fall and a fine-tuned timeout. The team chose this pair without inspecting the alarms.

## How the study worked

For each robot, D fitted five logistic regression models. Each feature set includes the signals from the preceding row.

| Set | Inputs added |
| --- | --- |
| A | Torso height |
| B | Absolute torso tilt |
| C | Forward and vertical speed |
| D | Angular speed magnitude |
| E | Recent changes in all five signals |

- **Data split.** For each robot, 120 starting states went to training, 40 to validation and 40 to testing (split seed 42). Both Walker2d policies stayed together for each start. The predictor received no policy identifier.
- **Prediction.** After 0.2 s of history, each model used current and past signals to predict a logged fall within 0.5 s. The final state never entered the predictor. Model scores are uncalibrated.
- **Timing.** A fall counted as detected in time if an alarm came 100–500 ms before it. Median lead uses only these detections. Alerts in the final 100 ms alone count as late.
- **False alarms.** The rate divides false alerts by eligible background minutes. This excludes the warm-up, the last half second before a fall and incomplete follow-up at time limits. Alerts more than half a second before a later fall count as false. A new alert requires 0.25 s below threshold.
- **Selection.** D chose thresholds on validation data with a target of at most two false alarms per background minute. That target need not hold on new trials. The [selection record](validation_selection.json) explains how the demonstration models were chosen.

A fall here means a recorded simulator termination based on posture. The team did not test recovery from external pushes or interventions to prevent falls.

## Replay saved models

From the repository root, run the following commands with Python. These replays use only the standard library. The scripts read the compressed CSV files directly. No simulator or walking-policy checkpoint is required.

```bash
cd fall-prediction
python code/replay_demo.py --csv walker2d/data/walker_dp.csv.gz --model walker2d/models/D.json --seed 91021
python code/replay_demo.py --csv walker2d/data/walker_dppo.csv.gz --model walker2d/models/D.json --seed 91021
python code/replay_demo.py --csv humanoid/data/humanoid_ddpg.csv.gz --model humanoid/models/E.json --seed 90018
```

The first two commands reproduce the Walker2d example above. In the Humanoid example the alarm comes at 2.595 s and the fall at 2.760 s, a lead of 165 ms.

## Reproduce the analysis

Continue from `fall-prediction/` in a Python environment. Use an unused output directory for each run. The original analyses recorded NumPy 2.3.5 and scikit-learn 1.8.0. Small numerical differences may occur with other versions.

```bash
python -m pip install -r code/requirements.txt
python code/check_exports.py walker2d/data/walker_dp.csv.gz walker2d/data/walker_dppo.csv.gz --episodes 200
python code/ablation.py --humanoid humanoid/data/humanoid_ddpg.csv.gz --walker2d walker2d/data/walker_dp.csv.gz walker2d/data/walker_dppo.csv.gz --out rerun
python code/complete_analysis.py --results rerun --humanoid humanoid/data/humanoid_ddpg.csv.gz --walker2d walker2d/data/walker_dp.csv.gz walker2d/data/walker_dppo.csv.gz
```

The first analysis script fits the ten warning models on saved trajectories. The second evaluates the saved models by controller, checks time-step predictions against batch predictions and recreates the example. Neither script trains the walking policies.

## Study records

- [Held-out results for all ten models](test_summary.csv) and [results by walking policy](policy_metrics.csv)
- [Episode counts by split](policy_split_counts.csv), [input checks](input_audit.json) and [scoring checks](verification.json)
- [Implementation](code/) and [example selection](case_selection.json)

The CSV checksums in the input audit refer to the original uncompressed bytes. The public package uses neutral filenames, lossless gzip compression and a small [CSV reader](code/trajectory_io.py). OpenAI Codex assisted with documentation, packaging and these file-reading changes. The saved predictor parameters, splits and measured results come from D’s study.
