# Learning to walk with DDPG

[中文说明](README.zh-CN.md) · [Quick start](#quick-start) · [Stage-stratified replay](#stage-stratified-replay) · [Results](#results) · [Repository guide](#repository-guide)

We use deep reinforcement learning to train a simulated humanoid to shift its weight between its feet and keep walking. This **PyTorch** project implements [DDPG](https://arxiv.org/abs/1509.02971) in **Gymnasium Humanoid-v5** with **MuJoCo**. It includes a stage-based replay sampler, trained policies, evaluation logs and an offline demo.

[![Three DDPG controllers walking from the same initial pose at half speed](assets/figures/replay.gif)](assets/humanoid/comparison.mp4)

*Same initial pose, three ways to sample past experience. All three controllers changed support five times. The last frame holds after each fall.* [Full comparison video](assets/humanoid/comparison.mp4)

## Motivation

We wanted to see how much of walking a robot could learn through trial and error. Consider the instant its right foot touches down. A small change in torso angle can change how much the knee should bend, how the hip should move and when the left foot can safely lift. A fixed sequence of joint commands is hard to adapt to every landing. We wanted the controller to learn how to adjust its next movement from the state of its body.

One problem showed up in how we measured progress. A robot can travel forward as it falls. Even a successful landing can leave it unable to lift the other foot. We therefore track how often the robot **transfers weight onto the opposite foot**, alongside distance and time upright. Our full goal is 15 seconds of sustained walking.

The training logs revealed a second problem. Every episode contains the start of a walk. Far fewer contain the actions that follow the sixth transfer. We tested whether giving those rare actions more space in each training batch would help the robot keep walking.

## Quick start

**Explore the demo.** Download and extract the full team repository. Open [ddpg/bipedal-locomotion/index.html](index.html) locally in a browser. The demo works offline. It shows how each action gets its stage label, how training batches differ and how the policies performed on the same starting states.

**Recompute the results.** From the team repository root, run `cd ddpg/bipedal-locomotion` once. Then run these commands in that directory with Python 3.12. The recorded-data analysis only needs NumPy.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python reproduce.py
```

On Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two lines.

**Run a simulation.** Install the full dependencies in the same environment and render an episode using a saved policy.

```bash
python -m pip install -r requirements.txt
python -m humanoid.render mild104 runs/example --seed 211073
```

The command creates `runs/example/rollout.mp4` and `runs/example/foot_contacts.csv`. Use a new output directory for each run. See [Replication](docs/methods.md#replication) for tests, custom replay quotas and training from the shared checkpoint.

## How the controller learns

Deep Deterministic Policy Gradient (DDPG) learns a policy for continuous actions. Here the robot receives 17 motor commands every 15 ms. Our experiments resume checkpoint E and keep its base controller frozen. The trainable part learns a small correction to each command.

- The **actor** chooses a movement using posture, velocity and foot support. We add noise during training for exploration and turn it off during evaluation.
- The **critic** estimates the discounted return from that movement. A balanced landing leaves the robot able to earn future rewards. A fall ends the episode and removes the future term from the learning target.
- The **replay buffer** stores the state, action, reward, next state and termination flag. The critic learns from batches of these records. The actor uses the critic’s gradient to adjust its actions toward higher predicted returns. Slowly updated target networks stabilize the critic’s targets.

We changed which experiences enter a batch while keeping the reward, network architecture and training budget fixed. [Controller code](humanoid/controller.py) · [DDPG update equations](docs/methods.md#ddpg-update)

## Problems we found

| Observation | Evidence | Why it matters |
|---|---|---|
| Late actions rarely entered a batch | Uniform replay drew an average of **12.34 out of 128** examples after at least six transfers, or 9.64%. | Giving every record the same chance of selection still favors the stages that generate the most records. |
| Motor limits reduced room for correction | 96.6% of base commands had magnitude at least 0.99. After the learned correction, 21.4% exceeded the allowed range. | Once a command clips at a limit, pushing it farther in the same direction leaves the applied command unchanged. |
| The critic struggled to rank nearby actions | Just after transfer four, the critic’s preferred action earned a higher return in **42 of 86** paired trials and a lower one in 44. | At this point in the walk, a higher predicted value did not reliably identify the better of two small adjustments. |

We investigated the last two observations in a [separate diagnostic of checkpoint E](docs/diagnostics/README.md) using 100 other starting states. The replay experiment directly tests the sampling problem. It cannot determine how much action clipping or critic error contributed to falls.

## Stage-stratified replay

We count a support transfer when the opposite foot lifts more than 2 cm, lands at least 5 cm ahead, bears at least 25% of body weight and the robot remains healthy. The first supporting foot establishes the starting side. [Contact detector](humanoid/core.py) · [Ground forces](assets/figures/foot-load.png)

The [training loop](humanoid/train.py) reads the transfer count **before each action**. The [sampler](humanoid/replay.py) groups transitions into early (0–3), middle (4–5) and late (6+) experience. Each episode starts at zero. All three groups train the same actor and critic.

![The three stages of one recorded episode and the distribution of samples in each training batch](assets/figures/stage-sampling.png)

In [this recorded episode](assets/humanoid/twelve-transfers.mp4), action 163 takes the robot from five transfers to six. It belongs to the middle group. Action 164 is the first late example. The distinction matters because learning **how to reach six** and learning **how to continue after six** draw on different experiences. [Inspect the trace](data/traces/mild_max.csv)

We first reserved 32 of the 128 slots for late examples. On the exploratory set, the share of episodes reaching even three transfers dropped from 95.8% for uniform replay to 80.2%. We then tested 72/36/20 to restore more early practice while keeping 20 late examples. We sampled with replacement within each stage. More draws can repeat an existing example without creating a new successful walk.

## Results

Each schedule ran for 60,000 additional control steps per training seed, using seeds 104, 105 and 106. We froze the final policies and evaluated each on the same 200 fresh starts. Every threshold below uses all 600 episodes per schedule.

| Batch allocation (early / middle / late) | ≥4 transfers | ≥6 transfers | ≥7 transfers | Mean duration |
|---|---:|---:|---:|---:|
| Uniform (mean 78.07 / 37.59 / 12.34) | 492 | 256 | 76 | 3.347 s |
| 48 / 48 / 32 | 438 | 217 | 29 | 3.122 s |
| 72 / 36 / 20 | 512 | 256 | 58 | 3.336 s |

**The initial improvement did not hold on fresh starts.** The 72/36/20 schedule led uniform replay by seven percentage points at six transfers on the exploratory set used during tuning. Both reached 42.67% on confirmation. At seven transfers, 72/36/20 had 18 fewer qualifying episodes.

The difference in mean transfers between 72/36/20 and uniform replay was +0.027 per episode, with a [95% paired interval](docs/methods.md#evaluation-and-uncertainty) of −0.117 to +0.170 over starting states. The interval describes these fixed controllers. We used only three training seeds.

Across the starting model and nine continuations, none of the 4,000 evaluation episodes met the [15-second walking criterion](docs/methods.md#walking-criterion). We kept uniform replay as the baseline. A useful next experiment would keep the early quota fixed while moving samples between the middle and late groups.

[Results plot](assets/figures/replay-results.png) · [Per-seed results](data/results.csv) · [Paired intervals](data/differences.csv) · [Sampling counts](data/sampling.csv)

## Repository guide

| Path | Contents |
|---|---|
| [humanoid/](humanoid/) | Controller, replay buffer, training, evaluation and rendering |
| [checkpoints/](checkpoints/) | Frozen backbone, checkpoint E and nine final actors |
| [data/](data/) | Training logs, episode measurements, foot loads and sampling counts |
| [reproduce.py](reproduce.py) | Archive checks and statistical analysis |
| [tests/](tests/) | Stage boundaries, sampling quotas, simulator and analysis tests |
| [docs/methods.md](docs/methods.md) | Training parameters, evaluation criteria, uncertainty and replication instructions |
