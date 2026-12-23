# DDPG and stage-stratified replay

[Project overview](../README.md) · [中文说明](../README.zh-CN.md) · [Controller diagnostics](diagnostics/README.md)

## Replication

Run `cd ddpg/bipedal-locomotion` once from the team repository root. Use this subdirectory for all commands below. The complete simulation workflow was checked on an Apple silicon Mac with Python 3.12.10 on CPU. Use the exact [simulation versions](../requirements.txt) for numerical comparisons. Small floating-point changes can alter contact timing and eventually a fall. If a different platform diverges, report the first mismatched seed, metric and dependency versions.

### Release checks

On the reference machine, all 4,000 archived Humanoid episodes matched the nine recorded fields within the tolerance below. We also repeated all nine continuations from E for 540,000 control steps in total. The six tensors of every final actor matched the original tensors exactly.

### Check the archived results

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python reproduce.py
python reproduce.py --json > results.json
python -m unittest discover -s tests -p test_analysis.py
python build_demo.py --check
```

[reproduce.py](../reproduce.py) checks hashes, column names, seed order, time units, counts, the archived means and paired intervals. It also checks the end of each illustrated foot trace and verifies the transition from the middle to the late stage in the 378-action example. The offline path uses no policy inference. [build_demo.py](../build_demo.py) reads the underlying observations to generate the interactive dataset. Omit `--check` to rebuild `web/records.js`. The page can be opened directly from disk.

### Re-run Humanoid evaluation

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m humanoid.verify
python -m humanoid.verify --split both --count 200 --workers 3
python -m humanoid.evaluate --model mild104 --start 211073 --count 1 --out runs/episode.csv
python -m humanoid.render mild104 runs/example --seed 211073
python figures.py
```

The short verification checks the first confirmation start for each of the ten controllers. The full run compares all nine fields on 4,000 episodes with absolute tolerance `1e-7` and zero relative tolerance. Reduce `--workers` to 1 on a small machine. [Rendering](../humanoid/render.py) projects MuJoCo geometry in software. It does not require a display or GPU. The example should finish after 378 actions, covering about 4.257 m with 12 transfers. [figures.py](../figures.py) regenerates the three PNG plots from recorded observations.

Use new names for output files and directories on each run. Model identifiers are `baseline` for the frozen backbone alone, `E` for the common starting controller, and `uniform104` through `mild106` for the nine continued policies. Only E and the nine continuations have archived test sets.

### Repeat training from E

With a clean runs directory, `python -m humanoid.replicate` repeats all nine continuations and compares every tensor in each final actor against its archived counterpart. This is the longest check, with 540,000 control steps. Use `python -m humanoid.replicate --seeds 104` for one matched set of three or add `--check-only` to inspect existing runs. Strict parameter equality depends on the software and hardware used.

To run the branches individually for one matched training seed, use the following commands. Repeat with 105 and 106, changing both the seed and the destination names, to run the full nine-branch design.

```bash
python -m humanoid.train u104 --seed 104 --steps 60000 --uniform
python -m humanoid.train s104 --seed 104 --steps 60000 --quotas 48 48 32
python -m humanoid.train m104 --seed 104 --steps 60000 --quotas 72 36 20
python -m humanoid.evaluate --run runs/m104 --start 211000 --count 200 --out runs/m104-confirm.csv
```

Each run writes the configuration, development results, actors, optimizer snapshots and the final replay buffer to `runs/<name>/`. Evaluation reads the last actor by default. Add `--step 30000` to inspect an earlier saved actor. Use new, disjoint starts for any further tuning study. The existing confirmation starts are already visible.

## Humanoid-v5

### DDPG update

The [actor](../humanoid/controller.py) first computes a 17-dimensional normalized command from the full 348-dimensional observation using a frozen network with two 256-unit hidden layers. The trainable correction sees 45 state features, the current support side, a flag indicating whether the opposite foot has lifted, and the 17 backbone outputs. We recenter height and compress velocities with the inverse hyperbolic sine. The 64 inputs feed two 128-unit hidden layers.

```text
u0 = frozen_backbone(observation)
u  = clip(u0 + 0.048 × tanh(correction(features)), −1, 1)
```

The environment receives commands mapped to its motor limits. A single critic takes the same 64 inputs and the scaled action difference `4 × (u − u0)`. The [DDPG update](../humanoid/core.py) fits a one-step discounted target and trains the actor to maximize the critic’s estimate. A health termination removes the bootstrap value. A time limit alone retains it.

In [Deep Deterministic Policy Gradient](https://arxiv.org/abs/1509.02971), each experience stores a state s, the executed action a, reward r, next state s′ and a termination indicator d. The actor μ produces a deterministic action. Critic Q estimates the discounted return from a state and action. Target networks are slower copies of both. In this implementation, exploration noise affects the stored action during training. The actor update reevaluates the current policy on the sampled states.

```text
next_action  = target_actor(s′)
future_value = target_critic(s′, next_action)
y            = r + 0.98 × (1 − d) × future_value
critic_loss  = mean((Q(s, a) − y)²)
actor_loss   = −mean(Q(s, μ(s)))
target       ← 0.995 × target + 0.005 × online
```

The critic minimizes its error against a fixed target for that batch. The actor then minimizes the negative predicted value. The gradient flows through Q with respect to its action input into μ while the critic parameters stay fixed. Each target network moves toward its matching online network after the update. For an implementation-oriented introduction, see [OpenAI Spinning Up on DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html).

A numerical example illustrates why future value matters. Suppose an action gives reward 0.2 and the target critic predicts 1.5 at the next state. The learning target is 0.2 + 0.98 × 1.5 = 1.67. If the action terminates the episode, the same immediate reward would give a target of 0.2. These illustrative values are independent of the measured rollouts.

The [training code](../humanoid/train.py) uses the following shaped reward. Velocities are in m/s, upright is the torso’s vertical alignment and each indicator is either zero or one.

```text
r = 0.1 × (1 + 0.85 × clip(forward_velocity, −1.5, 1.1)
           + 7 × transfer − 1.8 × no_foot_contact
           − 0.3 × abs(lateral_velocity) − 2 × (1 − upright)
           − 6 × health_termination)
```

| Fixed setting | Value |
|---|---|
| Common starting point | Frozen 490,000-step backbone and residual checkpoint E at control step 135,000 |
| Restored from E | Actor, critic, two target networks and both Adam optimizers |
| New per branch | Empty replay buffer, random generator and environment reset |
| Training seeds | 104, 105, 106 paired across schedules |
| Control steps and batch size | 60,000 and 128 |
| Critic and actor start indices | 5,000 and 10,000, then every second step |
| Learning rates | Actor 0.000018, critic 0.0005 |
| Discount and target mixing | 0.98 and 0.005 |
| Exploration noise | Gaussian standard deviation 0.032 in normalized action space, off in evaluation |
| Monitoring | 12 development starts, 180000–180011, every 10,000 steps |
| Evaluated continuation | Final 60,000-step actor in every branch |

The `steps` field in [E.json](../checkpoints/E.json) records the original run budget of 145,000. The selected [E.pt](../checkpoints/E.pt) snapshot stores step 135,000. The original study reused three existing uniform runs and trained six quota branches. We package the starting weights so the comparison can begin from the same state without repeating the earlier model search.

### Replay sampling

The [replay buffer](../humanoid/replay.py) holds 100,000 transitions in a ring. It tracks the slot indices in each stage and the position of each slot within that list. Removing a slot swaps the last entry into the vacated position. This avoids scanning the entire buffer to find late examples.

```python
completed = env.landings  # read before taking the action
stage = 0 if completed < 4 else 1 if completed < 6 else 2
```

Uniform replay samples all slots with equal probability. The quota schedules sample with replacement inside each group. If a group has fewer members than its quota, the sampler caps that group at its occupancy and redirects the remaining draws to the largest group. No fallback occurred in the six recorded quota runs. Actor and critic use the same batch without importance weighting, so the schedules change the relative contribution of each stage to the loss.

Each branch produced 27,500 batches, or 3,520,000 draws. [Sampling counts](../data/sampling.csv) distinguish stored transitions from draws. The original experiment reconstructed the uniform draws from the saved random seeds and sampling order, checking the final generator state. The release includes those counts and the training logs. The original intermediate replay snapshots are omitted.

### Why the stage labels matter

The unit of sampling is one control transition. A support transfer can take many control steps. The 0–3 group includes the actions that lead to four transfers, the 4–5 group includes the actions that lead to six, and the 6+ group supplies examples of how to act afterward. Labels reset on every episode. They depend on the count so far, without using the eventual length of the walk. Late-stage experience can include the fall itself.

For [the illustrated run](../data/traces/mild_max.csv), the trace records the count **after** each action. We recover the training label by shifting that count one row and inserting zero at the beginning. [stage_data.py](../stage_data.py) reconstructs 106 early actions, 57 middle actions and 215 late actions. The [replay tests](../tests/test_replay.py) check every label against the training buffer. When recording action 163, the count moves from five to six and the right foot bears 1,306.3 N. Action 164 is the first late example.

The average batch composition is the sum of draws by stage across three matched training seeds divided by 82,500 batches. Uniform sampling yields 78.065, 37.593 and 12.342 draws. Under 48/48/32 the first group gives up 30.065 draws on average, of which 10.407 go to the middle and 19.658 go to the late stage. Under 72/36/20 the first two groups give up 6.065 and 1.593 draws, respectively, to make room for 7.658 additional late examples. Counts in the fixed schedules are exact for this study because no fallback occurred.

The supplementary milestone counts in [reproduce.py](../reproduce.py) use the same denominator at four, six and seven transfers. Four marks completion of the early stage. Six marks completion of the middle stage. Seven is the first additional transfer that must be achieved from a late-stage state. Counts are cumulative and overlap. These descriptive comparisons do not separate the causal effects of changing multiple quotas.

### Walking criterion

The [contact wrapper](../humanoid/core.py) converts each contact force into a vertical load and sums foot–floor contacts separately for the two feet. A foot bearing at least one quarter of body weight establishes initial support. This first contact earns no transfer. The opposite foot must lift more than 0.02 m, then carry at least one quarter of body weight with a forward lead of at least 0.05 m. Health termination on that action invalidates the transfer.

One control step lasts 0.015 s. To pass the complete [walking test](../humanoid/controller.py), an episode must meet every condition below.

| Measurement | Required value |
|---|---|
| Duration | 1,000 steps or 15 s without health termination |
| Average forward speed | At least 0.5 m/s |
| Transfer rate | At least one per second |
| Longest gap, including start and end | At most 2 s |
| Samples without foot contact after first contact | At most 5% |
| Longest continuous period without contact | At most 3 samples or 45 ms |

Six transfers is an intermediate milestone. None of the 4,000 episodes reached the 15-second horizon. The [12-transfer example](../data/traces/mild_max.csv) spent 9.46% of post-contact samples without foot contact, with a maximum streak of 75 ms. Its transfer count alone cannot establish sustained walking.

### Evaluation and uncertainty

| Set | Reset seeds | Purpose |
|---|---|---|
| [Exploratory](../data/exploratory/) | 210000–210199 | Informed the 72/36/20 schedule after inspecting 48/48/32 |
| [Confirmation](../data/confirm/) | 211000–211199 | Fresh starts shared by all frozen models |

Each set contains one starting model and nine continued models, each with 200 episodes. E has a single 200-episode estimate per set. The three continuations per schedule yield 600 episodes per set. The original summary CSVs use `tests` for the exploratory set, `stage` for 48/48/32, `mild` for 72/36/20 and `switches` in the episode logs for transfers.

For each metric, subtract the uniform result at the same training seed and reset seed. First average the three paired differences within each start. Then resample the 200 starts with replacement 10,000 times, using NumPy seed 719. The 2.5th and 97.5th percentiles form the interval. The 600 observations share starts, so treating all 600 as independent would lose that structure. Intervals condition on these fitted models.

The [side-by-side example](../assets/humanoid/comparison.mp4) uses training seed 105 and start 211107, selected for proximity to each group’s mean duration, distance and transfer count. All three achieved five transfers. The [longer example](../assets/humanoid/twelve-transfers.mp4) uses training seed 104 and start 211073, selected for the highest transfer count under 72/36/20 on confirmation. These selections serve different purposes.
