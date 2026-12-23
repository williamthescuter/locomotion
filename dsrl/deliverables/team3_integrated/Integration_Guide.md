> **历史草稿。** 本文保留了早期三人版方案。完整实验结果和四位贡献者署名见[团队海报与实验指南](../../../presentation/)。

# 三人整合展示与摘要说明

## 1. 一句话看懂共同方向

**我们三个人不是比较“谁的算法分数最高”，而是共同回答：怎样判断一个学习型双足机器人真的走得更稳定、训练真的更可靠？**

这条主线保留了每个人原来的选题，不需要把我们的 DSRL 改成玉祥的 DPPO，也不需要把不同机器人、不同训练预算的结果放进同一个排行榜。

## 2. 三个人各自回答什么

| 成员 | 原有方向 | 在共同研究中的角色 | 当前证据能说明什么 | 当前证据不能说明什么 |
|---|---|---|---|---|
| 玉祥 | Walker2D + DPPO | **预训练与在线微调能否改善行走** | 已跑通官方数据、预训练模型、闭环行走和初始在线更新 | 初始两轮平均回报不同，不等于微调变好或变差；仍需同条件独立配对评估 |
| 凯迪 | Humanoid-v5 + DDPG | **多次换脚是否等于持续、稳定步态** | 平均有效换脚从 0.20 提升到 4.90；最佳单次回放达到 12 次换脚 | 所有复测仍在 15 秒前结束，尚不能证明局部轨道稳定或极限环 |
| 洋彰 | Walker2D + DSRL-NA | **更多 actor／critic 局部训练是否一定更可靠** | critic-only 的三种子结果不一致；actor-only 200K 在三种子上均退步 | 不能据此宣称完整联合 DSRL 无效，也不能直接外推到真实机器人 |

## 3. 为什么这三个工作能合在一起

它们分别检查三个不同层次：

1. **任务表现（Task performance）**：走多远、回报多少、能维持多久——玉祥的 DPPO 配对评估重点回答这一层。
2. **步态稳定（Gait stability）**：是否真正交替承重、经过扰动能否回到原步态——凯迪的换脚事件、庞加莱映射和极限环分析回答这一层。
3. **优化可靠性（Optimization reliability）**：critic 的评分是否可信、继续训练是否稳定改善部署表现——我们的 DSRL 多种子干预实验回答这一层。

共同的科学观点是：**高回报、长距离、多次换脚和更多训练都不是“可靠行走”的充分条件。** 这三个层次相互补充，但不是同一个指标，也不能互相替代。

## 4. 英文摘要的中文讲解

英文成品在 `Team3_Integrated_Abstract.md`，逻辑如下：

- **第一段：提出问题。** 只看回报和距离可能误判，因为机器人可能高分却很快摔倒，也可能训练越多反而越差。
- **第二段：玉祥的工作。** 已把 DPPO 的预训练、仿真和初始微调跑通，但现在只能证明系统可运行，不能提前宣称微调有效。下一步必须在相同条件下比较微调前后的模型。
- **第三段：凯迪的工作。** 机器人已经能多次换脚，这是真实进展；但“短时交替承重”不等于“长期稳定步态”，所以还需要极限环和扰动恢复测试。
- **第四段：我们的工作。** 增加 critic 训练没有产生跨种子一致收益；固定 critic 和数据后继续训练 actor 200K，却在三个独立种子上都退步。新诊断实验正在进一步检查动作漂移以及 Q 分数是否脱离真实回报。
- **第五段：共同结论。** 三人共同支持一种更严格的评估方式：同时看任务表现、步态稳定和优化可靠性，并诚实报告失败与局限。

## 5. 建议的合并展示顺序

| 页码 | 内容 | 主讲人 |
|---|---|---|
| 1 | 共同问题：怎样判断双足机器人真的稳定、训练真的可靠？ | 玉祥或全队代表 |
| 2 | 三层评估框架：任务表现／步态稳定／优化可靠性 | 同上 |
| 3 | DPPO 方法：离线预训练、扩散动作生成、在线微调 | 玉祥 |
| 4 | DPPO 当前证据与配对评估设计 | 玉祥 |
| 5 | DDPG 方法与“有效换脚”的严格定义 | 凯迪 |
| 6 | 从 0.20 到 4.90 次平均换脚、最佳 12 次的真实进展 | 凯迪 |
| 7 | 为什么换脚仍不等于极限环：15 秒内终止与扰动测试 | 凯迪 |
| 8 | DSRL-NA 的 actor、action critic、noise critic 与 K 值 | 洋彰 |
| 9 | 多种子 critic-only 与 actor-only 干预结果 | 洋彰 |
| 10 | 失败案例与正在进行的 Q 对齐／动作漂移诊断 | 洋彰 |
| 11 | 三人结果的共同含义：单一指标和单次训练都不足以宣称可靠 | 三人依次一句或全队代表 |
| 12 | 下一步：DPPO 配对评估、Humanoid 扰动测试、DSRL 诊断收尾 | 三人分别一句 |

## 6. 展示时必须守住的边界

- **不要说 DPPO 已经优于预训练模型。** 目前报告明确说明仍需独立配对测试。
- **不要说 Humanoid 已证明极限环稳定。** 12 次换脚是最佳单次结果，且该回合在 5.67 秒结束。
- **不要说我们的实验证明 DSRL 整体失败。** 结果只针对缩短训练的 Walker2D checkpoint 和固定模块的局部干预。
- **不要把 DPPO、DDPG、DSRL 的回报直接排名。** 机器人、任务、训练数据、更新预算和评估协议并不相同。
- **不要把计划中的实验写成已完成结果。** 正在运行的 actor 诊断只能称为 follow-up diagnostic，结果出来后再更新摘要。

## 7. 三人下一步如何形成闭环

1. **玉祥**：用相同初始状态和评估规则比较预训练与微调模型，报告均值、样本量、波动、摔倒案例和计算成本。
2. **凯迪**：对能维持多个周期的策略施加小扰动，观察同侧脚再次承重时的状态是否收敛，而不只统计换脚次数。
3. **洋彰**：完成 9 个现有模型的 4,608 条候选轨迹诊断，比较 actor 0／50K／200K 的 Q 分数、真实回报、排序能力和动作漂移。
4. **共同收尾**：把结果放进同一个“任务表现—步态稳定—优化可靠性”框架，不合并原始回报，不夸大因果。

## 8. 可发群里的英文说明（尚未发送）

Hi Yuxiang and Kaidi, I drafted a unified abstract based on your reports and my DSRL-NA experiments. The shared question is: **how should we evaluate whether learned bipedal locomotion is genuinely stable and whether additional training is genuinely reliable?** Your DPPO study addresses pretrained-to-finetuned task performance, Kaidi’s DDPG study addresses gait recurrence and stability, and my study addresses actor–critic optimization reliability across independent training seeds. I kept the three original topics intact and avoided a direct return leaderboard because the robots and training protocols differ. The draft clearly separates completed results from planned evaluations. Please check whether the descriptions of your work are accurate, especially the claims that are still pending confirmation.

## 9. 交付文件

- `Team3_Integrated_Abstract.md`：可直接共同修改的英文摘要。
- `Integration_Guide.md`：中文讲解、展示结构和群内英文说明草稿。
- 原始依据：玉祥的 4 页英文进展报告、凯迪的中文开题报告，以及我们已有的 DSRL 多种子实验结果。
