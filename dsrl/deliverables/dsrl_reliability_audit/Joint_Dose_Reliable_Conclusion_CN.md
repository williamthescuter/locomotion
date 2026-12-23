# DSRL 固定 replay 联合训练对照：可靠结论

日期：2026-12-22

## 一句话结论

**在这套 Walker2D、固定 8,004 条 replay、零新增环境交互的条件下，恢复官方 DSRL 的联合更新不仅没有阻止性能下降，反而比只训练 actor 造成了更大、更稳定的性能退化。因此，“actor-only 变差只是因为 critic 被冻结”不是一个充分解释。**

这是一个经三个独立训练种子和独立评估种子复测支持的**可靠阴性结果**，不是“DSRL 原方法无效”或“完整在线 DSRL 会失败”的证明。

## 实验设计

- 仿真环境：`walker2d-medium-v2`，算法：`dsrl_na`。
- 独立训练种子：2、3、4；每个种子使用自己的 400K source checkpoint。
- 两组从相同 source 和相同的 8,004-transition replay 出发，新增环境交互均为 0。
- actor-only：只更新 noise actor 及其优化器，冻结 action critic、noise critic、熵系数和 target。
- official joint：使用未修改的官方 `DSRL.train`，联合更新 actor、action critic、target、noise critic、熵系数及对应优化器。
- 剂量：0、50K、200K 次 actor 更新；joint-200K 同时包含 200K 次 action-critic 更新和 100K 次 noise-critic 更新。
- 原始评估：joint 两个新模型、两种 K、三个种子，共 1,200 个完整回合；与既有 source／actor 数据使用相同配对种子。
- 独立复测：在看到 joint 主要结果前预登记新环境种子 `73000..73099` 和新策略种子 `74000..74099`，共 900 个完整回合。
- 主要终点：每个训练种子内，joint-200K 减 actor-200K 的 K=1 配对平均回报差。

## K=1 原始评估结果

| 模型 | Seed 2 平均回报 | Seed 3 平均回报 | Seed 4 平均回报 | 三种子均值 | 平均提前终止率 |
|---|---:|---:|---:|---:|---:|
| source | 3721.84 | 3494.87 | 3663.66 | 3626.79 | 18.7% |
| actor-50K | 3559.66 | 3565.69 | 3558.41 | 3561.25 | 23.0% |
| actor-200K | 3574.50 | 3416.91 | 3537.31 | 3509.57 | 29.7% |
| joint-50K | 2357.95 | 2036.45 | 2248.27 | 2214.22 | 93.0% |
| joint-200K | 2008.65 | 1697.24 | 1758.13 | 1821.34 | 98.3% |

这里的变化不是轻微波动：

- actor-200K 相对 source 的平均回报下降 **117.21**。
- joint-50K 相对 source 已下降 **1412.56**。
- joint-200K 相对 source 下降 **1805.45**。
- joint-200K 相对 actor-200K 的平均回报差为 **−1688.23**，三个种子的差值全部为负。
- joint-200K 相对 actor-200K 的提前终止率平均增加 **68.7 个百分点**。
- K=4 探索性结果也一致：joint-200K 减 actor-200K 的平均回报差为 **−1834.20**，三个种子同样全部为负，说明现象不是 K=1 特有的评估偶然性。

## 独立评估种子复测

| 训练种子 | 原始 joint−actor 回报差 | 复测 joint−actor 回报差 | 原始提前终止率差 | 复测提前终止率差 |
|---|---:|---:|---:|---:|
| 2 | −1565.86 | −1297.87 | +73 pp | +68 pp |
| 3 | −1719.67 | −1770.18 | +62 pp | +73 pp |
| 4 | −1779.18 | −1783.12 | +71 pp | +75 pp |
| 三种子均值 | **−1688.23** | **−1617.06** | **+68.7 pp** | **+72.0 pp** |

三个种子在原始评估和复测中方向全部一致（3/3）。原始三种子均值的描述性 95% 区间为 `[−1961.69, −1414.78]`，复测为 `[−2303.92, −930.19]`。这些跨种子区间只有 2 个自由度，只作描述，不能包装成强统计证明。

## 可以得出的结论

1. **联合更新没有解决问题。** 在相同 source、固定 replay 和匹配 actor 剂量下，official joint 的表现显著差于 actor-only，而不是恢复或超过 source。
2. **“只是 critic 冻结导致下降”不充分。** 如果解冻并联合训练 critic 足以解决问题，joint 组不应在三个种子和两批评估种子上持续出现如此大的负效应。
3. **退化在 50K 已出现，200K 更严重。** joint 的三种子平均回报从 50K 的 2214.22 进一步降到 200K 的 1821.34，提前终止率从 93.0% 升到 98.3%。
4. **这是一个有价值的机制排除结果。** 它把后续问题从“要不要简单增加 critic 训练”推进到“固定数据上的联合优化为何发生严重退化，以及哪个组件或交互导致退化”。

## 不能得出的结论

- 不能据此宣称完整在线 DSRL 失败，因为本实验没有新增环境数据，且只使用 8,004 条历史 replay。
- 不能唯一归因于某一个 critic。官方 joint 同时改变 action critic、noise critic、target 和熵系数更新，当前对照把它们作为整体测试。
- 不能据此推断真实机器人或其他任务的表现；提前终止率是 MuJoCo 环境代理指标，不是人工标注摔倒。
- 三个训练种子仍属小样本，episode bootstrap 只描述评估波动，不能把同一训练种子的 100 个回合适作 100 个独立训练重复。

## 可靠性检查

- 训练与复测协议均在看到联合组主要结果前固定，未根据结果更换种子、剂量、checkpoint 或终点。
- 所有 source、replay、actor 和 joint checkpoint 均有 SHA-256 记录并核验。
- 联合训练冒烟测试及同配置独立重复中，模型参数、优化器状态和评估结果完全一致。
- 分析脚本通过合成数据端到端测试，并能拒绝篡改的 checkpoint 哈希和评估种子配对。
- 最终主要结果已从下载的原始回合数据独立复算，1,200 个原始 joint 回合和 900 个复测回合全部通过完整性检查，复算值与报告一致。

## 结果文件

- [原始联合训练图](../../dsrl_walker_reliability/runs/joint_dose_multiseed/analysis/joint_dose_primary.png)
- [原始与复测对照图](../../dsrl_walker_reliability/runs/joint_dose_holdout/analysis/joint_dose_holdout_replication.png)
- [原始英文分析](../../dsrl_walker_reliability/runs/joint_dose_multiseed/analysis/Joint_Dose_Findings.md)
- [复测英文分析](../../dsrl_walker_reliability/runs/joint_dose_holdout/analysis/Joint_Dose_Holdout_Findings.md)

若继续研究，下一步应保持其他条件不变，一次只恢复一个联合更新组件，并增加一个新数据联合训练组；这样才能区分固定 replay 的分布限制与具体优化组件的作用。
