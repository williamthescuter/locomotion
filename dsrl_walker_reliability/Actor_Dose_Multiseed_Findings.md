# DSRL Walker：Actor 单独续训的三种子剂量复核

日期：2026-12-19  
范围：独立训练种子 2、3、4；从各自的 400k source checkpoint 出发，只训练 noise actor。

> 本实验是固定 critic、固定 replay、零新增环境交互的 actor 优化消融，不是完整在线 DSRL 的训练步数实验。K=4 是本项目新增的测试时候选选择；提前结束率是 MuJoCo 环境代理指标，不是人工视频标注的摔倒率。

## 一、研究问题

在 critic 与数据保持不变时，继续优化 noise actor 是否能改善原始 DSRL 部署（K=1）的行走表现？如果 50k 与 200k 次额外 actor 更新没有稳定收益，说明“更多局部优化”本身不能保证部署可靠性。

实验协议在训练前固定于 `actor_dose_protocol.json`，主要终点为每个训练种子内的：

**actor 200k K1 − source K1 配对平均回报差。**

## 二、实验控制与完整性

- 三个独立训练种子：2、3、4。
- 每个种子使用自己的 source checkpoint、critic 和 replay。
- actor 剂量：0、50,000、200,000 次梯度更新；50k 与 200k 来自同一优化轨迹。
- 新增环境交互：0。
- 冻结并逐值验证：action critic、action-critic target、noise critic、熵系数、相关 optimizer 和 replay。
- 仅 actor 与 actor optimizer 更新。
- 每个模型使用相同 100 对环境/策略评估种子：环境 `53000..53099`，策略 `64000..64099`。
- 三模型 × K1/K4 × 100 回合 × 三种子，共 **1,800 个完整回合**。
- 三个种子的训练与评估验证文件均为 `passed: true`，所有 checkpoint ZIP 完整性检查通过。

## 三、主要结果

| 训练种子 | Source K1 | Actor 200k K1 | 配对回报差 | 种子内评估区间 | 提前结束率变化 |
|---|---:|---:|---:|---:|---:|
| Seed 2 | 3721.84 | 3574.50 | **−147.33** | [−306.09, +8.10] | +10 pp |
| Seed 3 | 3494.87 | 3416.91 | **−77.96** | [−278.48, +122.40] | +7 pp |
| Seed 4 | 3663.66 | 3537.31 | **−126.35** | [−307.18, +58.09] | +16 pp |
| 三种子汇总 | — | — | **均值 −117.21** | 跨种子 [−205.59, −28.83] | 均值 +11 pp，跨种子 [−0.38, +22.38] pp |

三个训练种子的回报差均为负，跨种子描述性区间完全低于零。提前结束率三个种子也都上升，但跨种子区间仍略跨零，因此回报负向证据比提前结束率更一致。

![Actor 200k 主要终点](runs/actor_dose_multiseed/analysis/actor_dose_primary_contrasts.png)

## 四、剂量反应与 K4 次要结果

1. **50k 不是稳定的中间改善点。** 50k K1 − source K1 在种子 2、3、4 上分别为 −162.18、+70.82、−105.25，三种子均值 −65.53，跨种子区间跨零。
2. **从 50k 增加到 200k 没有形成单调改善。** 200k−50k 的 K1 回报差分别为 +14.85、−148.78、−21.10；三个种子的 0/50k/200k 序列都不是单调不减。
3. **K4 也没有一致方向。** 200k K4 − source K4 分别为 +45.96、+185.75、−183.00，均值 +16.24，跨种子区间 [−446.23, +478.70]。因此不能把 actor 200k 写成“K1 变差但 K4 稳定补救”。

![Actor 剂量反应](runs/actor_dose_multiseed/analysis/actor_dose_response.png)

## 五、与 critic 复核合并后的结论

- **Critic-only：** 20k 续训后的 K4 增量在三个种子上为 +78.08、−19.46、+34.81，均值 +31.15，区间跨零；没有确认稳定部署收益。
- **Actor-only：** 固定 critic 与 replay 的 200k 续训使 K1 回报在 3/3 种子下降，均值 −117.21。
- **联合判断：** 当前结果不支持“只要继续训练 actor 或 critic，就能单调提高可靠性”。更合理的研究方向是分别诊断价值误差、actor 对 critic 误差的过优化，以及二者数据分布的变化。

## 六、结论边界

1. 本实验刻意冻结 critic 和 replay，可能暴露 actor 对 critic 误差的过优化；负向结果不证明完整联合 DSRL 训练一定失败。
2. 固定 replay 含 8,004 条 transition，不是 source 训练时的完整历史 replay；结论限于这一受控状态分布。
3. 只有三个训练种子，跨种子 Student-t 区间 df=2，仅作描述性汇总。
4. 回合 bootstrap 只描述评估种子波动，不包含训练种子不确定性。
5. 所有结果均为缩短训练量的 MuJoCo Walker 仿真，不能外推到真机或其他任务。
6. K4 是新增测试时干预；提前结束率不是人工标注摔倒率。

## 七、可复核文件

- 预注册协议：`actor_dose_protocol.json`
- 训练入口：`run_actor_dose_multiseed.sh`
- 训练实现：`upstream/train_dsrl_actor_dose.py`
- 统计脚本：`runs/analyze_actor_dose_multiseed.py`
- 总汇总：`runs/actor_dose_multiseed/analysis/actor_dose_summary.json`
- 逐种子验证：`runs/actor_dose_multiseed/seed2/seed_validation.json`、`seed3/seed_validation.json`、`seed4/seed_validation.json`
