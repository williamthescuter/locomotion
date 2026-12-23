# 展示讲解稿与中文提示

这份稿子对应 15 页英文 PPT。英文部分可以直接照着说；中文部分是帮助你理解，不需要读出来。正常语速约 13–16 分钟，剩余时间用于问答。

## 第 1 页：标题

**English**

Today I will present a controlled audit of DSRL reliability. We asked whether additional actor or critic optimization actually improves deployed walking. Across three independent training seeds, critic-only gains were inconsistent, while actor-only 200k updates reduced K1 return in all three seeds.

**中文理解**

开场直接说结论：我们不是只展示训练过程，而是检验“多训练是否真能让机器人更可靠”。critic 的结果不稳定，actor 单独续训则三个种子都变差。

## 第 2 页：研究问题

**English**

Our research question is whether optimizing one module improves the complete policy across independent training runs. We measure deployment using return and early termination, value learning using ranking metrics, and replication using three training seeds. The key point is that evaluation episodes are not independent training replicates.

**中文理解**

这一页说明研究问题与指标。重点记住：100 个评估回合只是把一个模型测得更准，不等于做了 100 次独立训练。

## 第 3 页：DSRL 背景

**English**

DSRL-NA keeps the diffusion generator fixed. The noise actor steers the initial noise, the action critic learns values in the real action space, and the noise critic distills those values for actor updates. Because these modules interact, final return alone cannot tell us which module is responsible for a failure.

**中文理解**

DSRL 不改原来的扩散生成器，而是学习输入噪声。action critic 给真实动作打分，noise critic 学这个评分，再帮助 noise actor 更新。我们的实验就是把它们拆开检查。

## 第 4 页：K=4 方法

**English**

K1 samples one action chunk. In our added K4 intervention, we sample four chunks, score each with the minimum of the twin action critics, and execute the highest-scoring candidate. This is our test-time intervention, not an original DSRL deployment step.

**中文理解**

K=4 就是同一个状态生成四个动作，critic 打分，选最高分。一定要主动说明这是我们加上的测试时方法，不是论文原生部署，避免老师误解。

## 第 5 页：实验设计

**English**

We use two controlled interventions. In the critic-only arm, we add critic training while freezing the actor and other modules. In the actor-only arm, we apply zero, 50k, or 200k actor updates while freezing both critics and replay, with no new environment interactions. This separation prevents one changed module from being hidden by changes in the others.

**中文理解**

critic 实验只多练 critic；actor 实验只多练 actor。这样结果变化才能和对应模块联系起来。actor 实验没有新增环境数据，这一点后面讲局限时还会提到。

## 第 6 页：指标与统计

**English**

Each training seed contributes one effect estimate. Episode bootstrap intervals describe evaluation variability, while the three-seed interval summarizes training-run variability and has only two degrees of freedom. We use these intervals as descriptive evidence, not as a substitute for a larger training-seed study.

**中文理解**

这一页是在主动防止统计误解。三种子的区间很宽是正常现象，所以我们说“描述性区间”，不说“强统计证明”。

## 第 7 页：critic 主要结果

**English**

The primary critic-only comparison is against source K4, not against K1. The three return changes are positive, negative, and positive, with a mean of plus 31.15. The cross-seed interval crosses zero, so the fixed continuation protocol does not confirm a stable deployment improvement.

**中文理解**

最重要的是比较对象：critic-only K4 必须和 source K4 比，不能把原来 K4 本身的收益算到续训头上。结果有正有负，不能说稳定提高。

## 第 8 页：critic 排名

**English**

Spearman correlation increases slightly in all three seeds, but the absolute ranking remains weak. Pairwise ordering after continuation is 51.6 percent, close to random, and top-1 selection does not consistently improve. Therefore we describe this as a weak value-related signal, not a solved ranking problem.

**中文理解**

分数相关性略有进步，但实际选动作仍接近随机。这里可以体现出我们没有只挑好看的指标，而是同时看部署和排名。

## 第 9 页：actor 主要结果

**English**

With critics and replay fixed, actor-only 200k updates reduce K1 return by 147.33, 77.96, and 126.35 in seeds two, three, and four. The mean change is minus 117.21, and the descriptive cross-seed interval is entirely below zero. Early termination also increases in every seed, although that interval still crosses zero.

**中文理解**

这是最强的一条结果：三个独立训练种子都下降。回报区间全为负；提前结束率虽然都上升，但区间跨零，所以语气稍弱一些。

## 第 10 页：actor 剂量

**English**

The dose response is not monotonic. The 50k effect is positive in one seed and negative in two, and none of the three seeds improves monotonically from zero to 50k to 200k. K4 also gives mixed effects, so it does not consistently compensate for the K1 degradation.

**中文理解**

50k 不是稳定甜头，200k 也不是更多就更好。K4 有时高有时低，不能说 K4 能稳定挽救 actor。

## 第 11 页：综合解释

**English**

The supported conclusion is specific to each intervention. We do not claim to have identified a unique root cause. One plausible hypothesis is that the actor over-optimizes errors in the fixed critics, but testing that mechanism requires additional value-error and calibration experiments.

**中文理解**

可以说“过优化是一个合理假设”，不能说“我们已经证明就是过优化”。科学展示要把观察、解释和尚未证明的部分分开。

## 第 12 页：定性视频

**English**

This rendered example uses the same environment and policy seeds for both models. The source policy completes 1000 raw steps, while the actor-200k policy terminates at 396 steps. This is only an illustrative case selected after the confirmatory analysis; all quantitative claims come from the complete evaluation set.

**中文理解**

这里播放 MP4。明确说视频只是帮助理解，不是靠挑选一个失败视频证明结论；定量结论来自全部回合。

## 第 13 页：复现

**English**

The project includes the fixed protocols, training and evaluation code, raw per-episode results, analysis scripts, and validation files. Across the two confirmatory protocols, we evaluated 3,600 full episodes and 4,608 candidate rollouts. The scripts check checkpoint integrity, frozen modules, replay hashes, and evaluation seeds.

**中文理解**

这一页展示工作量与可复核性。3600 是两个正式协议各 1800 回合，4608 是 critic 候选轨迹，不要把它们混成同一种实验单位。

## 第 14 页：结论与局限

**English**

Our contribution is a reproducible audit that separates module optimization, critic ranking, and deployed behavior. The conclusions are limited to shortened Walker simulation, three training seeds, and the specified interventions. They do not show that full joint DSRL training fails, and they do not establish real-robot performance.

**中文理解**

最后把能说的和不能说的都讲清楚。老师如果问真机，回答：当前没有真机证据，下一步需要更多种子、价值误差诊断和其他任务。

## 第 15 页：参考与问答

**English**

The paper, protocols, raw results, analysis code, and rendered comparison are included with the project. Thank you, and I welcome your questions.

**中文理解**

到这里结束，不要再加入新结果。若被问不确定的问题，可以回答：“We have not tested that yet, so I cannot make that claim from the current evidence.”

## 常见问答准备

**Q: Does your actor result prove that more training is harmful?**  
A: No. It shows a negative effect for actor-only optimization with fixed critics, fixed replay, and no new environment interactions. Full joint training remains a separate question.

**Q: Why only three training seeds?**  
A: Each seed requires an independent base run and controlled continuations. Three seeds are enough to expose instability in our pilot conclusion, but not enough for strong statistical guarantees. Five or more seeds are the next step.

**Q: Is K4 part of DSRL?**  
A: No. K4 is our added inference-time candidate-selection intervention. K1 is the original deployment condition in this comparison.

**Q: Is early termination the same as falling?**  
A: No. It is an environment-level proxy. We did not manually annotate falls from video.

**Q: What is your strongest result?**  
A: The actor-only 200k K1 return decrease is negative in all three independent training seeds, with a descriptive cross-seed interval entirely below zero.
