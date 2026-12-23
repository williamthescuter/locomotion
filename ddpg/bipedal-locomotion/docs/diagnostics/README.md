# Diagnosing the starting controller

[Project overview](../../README.md) · [中文说明](../../README.zh-CN.md) · [DDPG update](../methods.md#ddpg-update)

We tested the frozen [checkpoint E](../../checkpoints/E.pt) on 100 starting states with reset seeds 170000–170099. This diagnostic examines the controller all three training schedules inherited. It uses a separate set of starts and contributes no episodes to the 4,000-episode replay comparison.

## How much room did the actor have to correct a movement?

The [controller](../../humanoid/controller.py) adds a learned correction of at most 0.048 to each normalized motor command, then clips the sum to the interval [−1, 1]. For example, a base command of 0.99 with a correction of +0.03 produces 1.02 before clipping. The motor receives 1.00. Increasing the correction further leaves that command unchanged.

We computed each fraction across all control steps and all 17 commands in a rollout, then averaged the 100 rollout fractions with equal weight. In [diagnostic.csv](diagnostic.csv), the mean of `prior_ge99` was **96.6%** and the mean of `hard_clip` was **21.4%**. The first counts base commands with magnitude at least 0.99. The second counts corrected commands strictly outside the allowed range before clipping. At those values the clipping operation has zero local gradient. The actor can still learn to move commands away from a limit through updates on other samples.

## Did the critic rank nearby actions correctly?

At the start of an episode, the critic’s mean predicted discounted return was 4.087. The observed mean was 3.513 using the [training reward](../../humanoid/train.py) and a discount factor of 0.98. A value estimate can be high while still ordering actions correctly, so we checked the ordering separately.

Of the 100 initial states, 86 reached the fourth transfer. Immediately afterward, we replayed each state with two alternative actions. We moved the policy’s action a small distance along the critic’s action gradient and the same proposed distance against it. We scaled the largest absolute change to 0.01 before enforcing both the residual and motor limits. After that single decision, the same frozen actor controlled the rest of each rollout.

| Quantity in [directions.csv](directions.csv) | Result |
|---|---:|
| Pairs where the critic preferred the positive direction | 86/86 |
| Pairs where that direction earned a higher discounted return | 42/86 |
| Pairs where it earned a lower discounted return | 44/86 |
| Mean realized difference, positive minus negative direction | +0.021 |

The positive direction was chosen to increase predicted value, so the first row is a check on the construction. The next rows measure what actually happened. The critic’s preference did not consistently translate into a better outcome at this particular point in the walk. This test changes one action and leaves the network weights fixed. It cannot establish the effect of a complete actor update or explain the replay results by itself.

## Recompute the summary

Run the following from the repository root with NumPy installed. The CSV rows preserve the original measurements. The main replay analysis is separate and runs with `python reproduce.py`.

```python
from pathlib import Path
import numpy as np

folder = Path("docs/diagnostics")
e = np.genfromtxt(folder / "diagnostic.csv", delimiter=",", names=True)
d = np.genfromtxt(folder / "directions.csv", delimiter=",", names=True)
np.testing.assert_array_equal(e["seed"], np.arange(170000, 170100))
np.testing.assert_array_equal(d["seed"], e["seed"][e["transfers"] >= 4])

for key in ("prior_ge99", "hard_clip"):
    print(key, f"{e[key].mean():.1%}")
for key in ("Q_start", "return_start"):
    print(key, round(e[key].mean(), 3))

delta = d["return_plus"] - d["return_minus"]
print("Predicted wins", np.sum(d["predicted_plus"] > d["predicted_minus"]))
print("Actual wins and losses", np.sum(delta > 0), np.sum(delta < 0))
print("Mean return difference", round(delta.mean(), 3))
```
