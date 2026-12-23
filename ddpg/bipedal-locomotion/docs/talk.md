# S8 · Can a robot practice the part of a walk it rarely reaches?

**15 minutes of presentation and live demonstration, followed by 5 minutes of questions.** Open [index.html](../index.html) in a browser. The most important live action is pressing **+1** after **6th transfer**. Keep the [sampling diagram](../assets/figures/stage-sampling.png) open as a backup.

## 0:00–1:00 · Why count transfers?

**Play the opening clip. Pause when the robot falls.**

“This robot covered 4.257 meters and changed its supporting foot twelve times. It still fell after 5.67 seconds. This is an unusually long trial. How does a robot learn what to do late in the walk if it usually falls earlier?”

Explain that falling forward adds displacement. A transfer requires the opposite foot to swing forward and take weight. The full aim is 15 seconds of sustained walking. Six transfers give an intermediate milestone.

## 1:00–3:30 · How DDPG learns

**Select DDPG. Use the right foot landing as the example.**

“DDPG stands for Deep Deterministic Policy Gradient. Every 15 milliseconds the robot chooses 17 continuous motor commands. Think of the moment before its right foot lands. The actor picks the movement. The critic estimates the return the robot can expect from that decision and the actions that follow.”

“Suppose two movements both carry the body forward. One ends with a fall. The other lands the right foot securely and lets the robot take another step. The second movement has a chance to earn future rewards. The critic learns to account for that difference.”

**Expand the update equations.** The critic learns from the immediate reward plus 0.98 times an estimate of future value. The future term drops out on a fall. The actor uses the critic’s gradient to improve the commands it would choose in the sampled states. Slow target networks keep the prediction target from changing too quickly.

“The actor is deterministic for a given state. We add noise to explore during training. We save each decision and its outcome in a replay buffer. Our experiment changes which 128 of these records the networks learn from at each update.”

## 3:30–5:00 · The sampling problem

**Select Stages. Expand the transfer detector and show the [load trace](../assets/figures/foot-load.png).**

“We start by identifying the supporting foot. For a transfer, the opposite foot rises over two centimeters, lands at least five centimeters ahead and carries at least a quarter of body weight. We reject transfers on the action that terminates the walk.”

A control action takes 15 ms. It can take dozens of actions to complete one transfer. Starting actions occur in every episode. Actions after six transfers are harder to collect. Uniform sampling gave only about 12 late actions per batch of 128.

“Our hypothesis was that more practice on those scarce states might help the controller keep walking. The fixed batch size poses a second question. Which other examples should give up their slots?”

## 5:00–7:30 · Which stage gets the sixth transfer?

**Collapse the load trace. Select 4th transfer, then +1.**

“Action 106 starts with three transfers and finishes with four. It stays in the early group. Action 107 starts with four, so it is the first middle example.”

**Press 6th transfer. Pause for a prediction from the audience.**

“Look at the force under the right foot. The robot has just shifted its weight. Would you assign this action to the middle group or to the late group?”

Point to **Before 5 → After 6**. Then press **+1**.

“Action 163 is the decision that gets the robot to six. The controller made that decision with five transfers complete. It goes in the middle group. Action 164 starts with six and belongs to the late group.”

**Expand the code.** The [training loop](../humanoid/train.py) reads the counter before stepping. The [replay buffer](../humanoid/replay.py) assigns the label. Each reset restarts the count. Every group trains the same actor and critic.

“This matters for our experiment. If we increase the late quota, the controller sees more examples of what to do after reaching six. The action that actually gets it to six still comes from the middle group.”

## 7:30–10:00 · Allocate the 128 samples

**Scroll to the schedule selector. Switch through the following three settings.**

| Select | What to point out |
|---|---|
| Uniform | The observed average is about 78 early, 38 middle and 12 late. All stored transitions have equal sampling probability. |
| 48 / 48 / 32 | Late examples rise to a quarter of the batch. Early examples drop by about 30. We may be giving up practice on the actions needed to reach the late stage. |
| 72 / 36 / 20 | We restore most early practice while keeping about eight extra late examples relative to uniform. |

“The three numbers always add to 128. The colors tell us which part of a walk supplied each experience. We sample within each stage with replacement. All nine runs started at the same checkpoint. We kept the reward, networks and training budget fixed and matched three training seeds across the three schedules.”

**Play the half-speed comparison.** All three made five transfers from this start. One video alone would miss any differences elsewhere.

## 10:00–13:30 · Did the robot keep walking?

**Select Results. Set all training seeds, six transfers and Exploratory.**

“Uniform replay reached six in 36.5% of trials. The gentler schedule reached 43.5%. The apparent seven-point gain looked promising. But this set helped us choose the second schedule.”

**Switch to Confirmation.** Uniform and 72/36/20 each reach 256 of 600. Point to the paired grid. There are 108 trials where only uniform reached six and 108 where only the gentler schedule did.

**Move the threshold from four to six to seven.** Keep the evaluation set and seeds unchanged.

| Threshold | Uniform | 48/48/32 | 72/36/20 | Interpretation |
|---|---:|---:|---:|---|
| 4 | 492 | 438 | 512 | The first schedule already trails at the early boundary. |
| 6 | 256 | 217 | 256 | The gentler schedule’s early lead disappears. |
| 7 | 76 | 29 | 58 | Neither schedule leads on the first transfer after reaching six. |

“Every count uses the same 600 episodes per schedule. The first allocation had fewer trials reach the middle group. With the second allocation, 20 extra trials reached four, but 18 fewer reached seven. This is why we look at several stages of the walk.”

**Press Reset.** None of the 4,000 episodes across the starting and continued policies reached 15 seconds.

## 13:30–15:00 · Conclusion

**Scroll to Findings and Run.**

“We succeeded in changing what the controller practiced. Neither schedule improved the six-transfer rate on fresh starts, and no controller met the full walking goal. Our strongest clue is the trade-off between reaching a stage and knowing how to continue once there.”

“In a follow-up I would keep early practice at 78 examples. I would shift eight samples from middle to late, comparing 78/38/12 with 78/30/20 on fresh seeds. That experiment would isolate one change. It is a proposal for future work.”

Show `python reproduce.py` to connect the claims to the logs. The [detailed protocol](methods.md) also gives commands for rerunning the policies and training from checkpoint E.

## 15:00–20:00 · Questions

**Why use boundaries at four and six?** Four separates the initial sequence from the immediate approach to six. Six identifies the less common states we wanted to study. These are design choices. We have not established that they are optimal.

**Why not count seconds instead?** A robot could spend time balancing without stepping. The transfer counter measures progress through alternating foot contacts. We still report duration and displacement.

**Does replay increase the amount of data?** It changes how often existing experiences enter training. Drawing the same late experience twice does not give us two independent observations.

**Did the first schedule fail because it sampled too few early actions?** That is plausible. The schedule also changed the middle and late shares, so this experiment cannot isolate one cause.

**Why resample 200 starts instead of 600 episodes?** The three training seeds share the same 200 starts. We first average the three paired differences for each start, then resample those starts. The resulting intervals describe the fixed policies.

**Is 5.015 better than 4.988?** The observed difference was +0.027 transfers. The paired 95% interval ranged from −0.117 to +0.170. Those results are compatible with a small loss as well as a small gain.

**What can we reproduce?** The package includes the training code, ten evaluated controllers, a frozen backbone, 4,000 evaluation records and four contact traces. It supports exact checks of the nine continuations on the reference setup. Earlier model selection is outside this project.
