# DSRL 后续工作与当前 Walker 实验的可借鉴性比较

## 1. 当前实验到底在做什么

当前复现使用固定的 DPPO diffusion generator，在线训练 DSRL-NA 的 noise actor、双 action critic 和双 noise critic。原模型是缩短训练量版本；额外训练量对照只改变训练步数，不修改 diffusion generator。

K=4 是我们新增的**测试时干预**：在同一个状态生成 4 个动作块，以官方双 action critic 的 `min(Q1,Q2)` 选最高分。原 DSRL 论文并不采用这个部署步骤。因此，K4 的问题不能直接归因于 DSRL 原算法，也不能把 K4 的结果当作原论文复现指标。

## 2. DSRL 原论文

**核心机制**

- 冻结预训练 diffusion/flow policy，只学习输入噪声空间中的 actor。
- DSRL-NA 的 action critic 通过真实动作空间中的 TD 学习。
- noise critic 用 MSE 拟合 action critic 对生成动作的评分。
- noise actor 再通过 noise critic 更新。

**可借鉴点**

- 必须分别评估 action critic、noise critic 和 noise actor，不能用最终行走回报替代所有模块的诊断。
- 原论文通常使用 5 个训练种子。当前“同一 checkpoint 的 200 个评估种子”不能替代独立训练种子。
- 原论文强调 base policy 必须具有可 steering 的动作覆盖；如果好动作根本不在生成器覆盖范围内，仅提高 critic 排名也不够。

**局限**

- 依赖 frozen generator 的动作覆盖与可转向性。
- action critic 的估计误差会继续影响 noise critic 和 actor。
- 原论文的成功不保证我们新增的 Best-of-K 部署有效。

来源：[Steering Your Diffusion Policy with Latent Space Reinforcement Learning](https://arxiv.org/html/2506.15799)，CoRL 2025。

## 3. LPS：绕开 noise critic 蒸馏

**核心机制**

LPS 使用可微的一步 MeanFlow base policy，把 action-space critic 的梯度直接通过生成器传回 latent actor，从而去掉 noise critic。它还将 base policy 和 latent actor 限制在同一球面 latent typical set 上，减少 latent norm 失控。

**对当前问题的启发**

- 如果后续证据表明 action critic 本身排名合理，但 noise actor 学不到对应行为，LPS 的“直接传 action-critic 梯度”比继续调 K 更有针对性。
- 一步生成也降低了多步采样的训练和部署开销。

**不能直接嫁接的地方**

- 当前实验把 DPPO generator 当作固定的黑盒采样器；LPS 要求可微 MeanFlow 架构和相应训练流程。
- 当前 K4 直接读取 action critic，不经过 noise critic，所以 LPS 所针对的蒸馏误差不能解释 K4 的选错。
- LPS 的主要 offline 对比使用共享 Q-Chunking 设置，与当前在线、带熵 DSRL-NA 不是同一训练目标。

**局限**

- 仍受 base policy 的质量与覆盖限制。
- 球面约束有稳定作用，但也可能限制超出示范分布的行为。
- 不能把其仿真或真机结果直接外推到当前 Walker 设置。

来源：[Latent Policy Steering through One-Step Flow Policies](https://arxiv.org/html/2603.05296)，当前按预印本表述。

## 4. RTN：用候选评分训练 actor，而不是部署时选候选

**核心机制**

RTN 保留 action-space critic，以 score-function/REINFORCE 和相对候选基线更新 Gaussian noise actor，并加入朝向噪声先验的 KL 正则。它去掉 noise critic；部署时只采样一次，不做 critic 评估或候选选择。其 critic 使用 IQL 风格更新。

**对当前问题的启发**

- 可以把“生成多个候选并由 action critic 打分”从测试时选择改成训练信号，避免把最终可靠性完全押在单次 argmax 上。
- 其部署噪声消融提示：训练后缩小随机采样尺度可能值得作为一个独立、需重新验证的实验。
- KL 到噪声先验提供了明确的约束，而不是我们试过的启发式双 critic 分歧惩罚。

**不能直接嫁接的地方**

- RTN 的 IQL critic 与当前 SAC 风格、含熵项的 action critic 不同。
- 改成 RTN 是训练算法替换，不是当前 K4 的小幅调参。
- 它仍依赖 critic 准确性和 frozen generator 的动作覆盖。

**局限**

- Gaussian actor 可能不足以表示目标噪声分布。
- 训练需要多个 generator/candidate 评估；虽然部署不需要候选选择，训练开销并未消失。
- shared actor 的收益可能小于 task-specific actor。

来源：[Reward-Tilted Noise for Generative Robot Policies](https://arxiv.org/html/2612.03730)，当前按预印本表述。

## 5. LQL：针对长时程 TD 误差累积

**核心机制**

LQL 在 TD loss 上加入由长轨迹构造的两侧 hinge 约束，抑制价值误差的累积；不需要额外 critic 网络，并测试了 Best-of-N 等策略提取方式。

**对当前问题的启发**

- 如果训练量对照显示 action critic 排名持续弱，并且 replay 中存在长时程价值不一致，LQL 是比“盲目增大 K”更接近 value-learning 根因的方向。
- 其 Best-of-N 实验说明候选选择与价值学习质量可以联合研究。

**不能直接嫁接的地方**

- LQL 的不等式针对最优价值 \(Q^*\)；当前 DSRL-NA 的 action critic 是带熵项的策略价值 \(Q^\pi\)。直接复制 penalty 缺乏同一理论依据。
- 要用于当前实验，需要重新推导或至少明确这是经验性改造，并进行独立消融。
- 当前 MuJoCo Walker 是稠密回报任务，不等同于 LQL 最能体现优势的稀疏、超长时程任务。

**局限**

- 随机环境中的单样本 hinge penalty 存在理论偏差。
- 价值学习改善不自动等于 actor 或候选覆盖改善。

来源：[Long-Horizon Q-Learning: Accurate Value Learning via n-Step Inequalities](https://arxiv.org/html/2605.05812)，当前按预印本表述。

## 6. 对当前项目最合理的优先级

1. **先完成同训练种子的 100k/400k 对照**：判断训练量是否同时改变 actor 行走表现与 action-critic 排名。
2. **分别报告 actor、critic、候选覆盖证据**：不能只用最终回报把问题归给某一个模块。
3. **保留多训练种子的必要性**：最终若资源允许，应向原论文的 5-seed 协议靠近，而不是用大量评估回合替代训练种子。
4. **根据诊断选后续方法**：
   - action critic 排名弱、TD 误差明显：研究 LQL 启发，但必须处理 \(Q^*\) 与 \(Q^\pi\) 的差异。
   - action critic 尚可、noise actor 学习差：LPS 或 RTN 更有针对性。
   - 候选池没有好动作：优先解决 base-policy 覆盖或训练 actor，继续增加 K 不一定有效。
5. **不把未复现的论文结果当当前成果**：上述后续论文只作为方法依据；当前项目只报告实际运行并保存的结果。

## 7. 双方共同的评估边界

当前实验的优势是固定种子配对、相同状态候选 rollout、独立新种子复核和保存逐回合数据；局限是 Walker 仿真、缩短训练量、当前训练量对照只有一个训练种子，以及以环境提前结束作为回合结束代理，而不是视频标注摔倒率。

后续论文各自有更完整的任务或真机验证，但它们也有不同 base policy、数据、训练目标和评估协议。最合理的比较是**机制与证据链的比较**，不是直接横向比较一个回报数字或成功率。
