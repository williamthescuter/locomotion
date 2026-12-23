# 从 DPPO 到 DSRL：可独立复现并与团队统一的行走研究方向调研

调研日期：2026-12-17  
目标：为“10/26 Boston Dynamics Team 3”寻找一个与冯玉祥的 Walker2d＋DPPO 工作相关、但能独立训练和形成自身结果的实验方向，并判断近期顶会方法的复现价值。

## Executive Summary

**首选方向是：在相同 Walker2d 预训练模型上独立复现 DSRL，与冯玉祥的 DPPO 做受控比较，并增加动力学扰动下的鲁棒性评估。** 推荐题目为 **Weight-Space versus Latent-Space Fine-Tuning of Diffusion Policies for Robust Locomotion**。DPPO 直接更新扩散策略网络，DSRL 则冻结扩散网络，只学习如何选择初始噪声；二者共享同一个官方 `state_3000.pt` 起点，因此比较的是微调机制，而不是谁的数据或预训练模型更好。DSRL 是 CoRL 2025 论文，官方代码直接建立在 DPPO 上，并提供 Walker2d 配置；论文报告其在线实验使用 5 个随机种子，样本效率相对已有方法提高约 5–10 倍，但这些是原论文结果，必须通过本次复现重新验证。[PMLR](kimi-cite://web?url=https%3A%2F%2Fproceedings.mlr.press%2Fv305%2Fwagenmaker25a.html&text=adapting%20the%20BC%20policy%20by%20running%20RL%20over%20its%20latent-noise%20space "citation")[DSRL 论文附录](kimi-cite://web?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmlresearch%2Fv305%2Fmain%2Fassets%2Fwagenmaker25a%2Fwagenmaker25a.pdf&text=at%20least%20a%205-10x%20improvement%20in%20efficiency "citation")

不建议为了“独立”而刻意换一个完全不同的机器人或任务。独立实验的核心是独立的算法、训练过程和研究问题；如果换成 Humanoid-v5，再与 Walker2d 比较原始 return，环境、动作空间和奖励尺度都不同，反而难以形成科学结论。最清楚的团队故事是：**同一个扩散策略起点，冯玉祥研究权重空间微调，你研究噪声空间微调，最后在相同测试条件下比较样本效率、最终表现、鲁棒性和计算成本。** ReinFlow、LP-DS、鲁棒 DPPO、DynaGuide 和 FastTD3 都有参考价值，但或因复现链条更长，或因与 DPPO 的比较不够直接，优先级低于 DSRL。

![DPPO 与 DSRL 的共同起点和独立训练路线](dppo_dsrl_comparison.png)

## 1. 研究边界：什么才算“独立但可合并”

### 1.1 独立不等于换环境

本项目的独立性应体现在研究问题和实验所有权上，而不是刻意使用不同环境。若冯玉祥完成 DPPO，你独立训练 DSRL，即使他提前完成全部标准实验，你的工作仍然存在：他的结果是权重空间微调基线，你的结果是噪声空间微调路线。双方只需在最终评估阶段共享 checkpoint、配置和测试协议，不需要你等待他的训练结束才能开跑。DSRL 官方仓库的 `dsrl_walker.yaml` 已指定 Walker2d、17 维状态、6 维动作、4 步动作块以及与 DPPO 相同的预训练权重路径，这为独立复现提供了直接依据。[DSRL 官方配置](kimi-cite://web?url=https%3A%2F%2Fraw.githubusercontent.com%2Fajwagen%2Fdsrl%2Fmain%2Fcfg%2Fgym%2Fdsrl_walker.yaml&text=base_policy_path%3A%20.%2Fdppo%2Flog%2Fgym-pretrain%2Fwalker2d-medium-v2_pre_diffusion_mlp_ta4_td20%2F2024-06-12_23-06-12%2Fcheckpoint%2Fstate_3000.pt "citation")

真正需要避免的是双方重复做同一件事。如果冯玉祥已经负责标准 DPPO 训练，你就不应再复制一套相同的 DPPO 训练；如果他已经负责正常环境下的 return 曲线，你的主要贡献就应是 DSRL 的独立训练、与 DPPO 的同起点比较，以及新增的统一鲁棒性测试。双方会在最终评价指标上相遇，这是正常的协作接口，不等于研究内容重复。Kaidi 的具体算法和评估计划仍需确认，因此本报告只能判断与冯玉祥已知计划的分工，不能提前保证与 Kaidi 完全无交集。

### 1.2 原 GRITS 工作放在哪里

原来的 Isaac Sim 铲取实验不应继续充当主任务，也不能把铲取成功率、洒落指标或风险引导结果直接搬到行走结论中。它最适合被压缩为前期方法探索：过去的配对 checkpoint 实验说明，离线指标更好并不保证闭环执行更好，因此本项目的所有比较都以真实闭环 rollout 为准，并采用固定初始状态、固定评估种子和失败视频复核。旧工作为实验方法提供动机，新工作则必须在 MuJoCo 行走任务中重新产生证据。

这种处理既保留已有工作量，又避免把“用勺子挖食物”和“双足行走”硬说成同一种工程场景。统一标题关注的是扩散策略微调与可靠运动，旧操作任务不再进入主结果表。若最终篇幅有限，旧工作只需一句话；若需要展示前期积累，可以放一页附录，明确其任务是 manipulation pilot，而不是 Walker2d 结果。

## 2. 近期论文与候选方向筛选

### 2.1 候选方法对比

下表的项目适配评分是针对当前团队、单张云端 5090、需要独立训练并形成统一汇报的工程判断，不是论文排名。顶会出处与开源情况优先依据论文和官方仓库，而不是二手解读。DPPO 是 ICLR 2025 的扩散策略在线微调框架，官方论文将其定位为连续控制和机器人任务中的预训练后微调方法。[ICLR 2025](kimi-cite://web?url=https%3A%2F%2Fproceedings.iclr.cc%2Fpaper_files%2Fpaper%2F2025%2Fhash%2Fc0749c39aaff9e9e4c91f7118bf21b1e-Abstract-Conference.html&text=DPPO%20achieves%20the%20strongest%20overall%20performance%20and%20efficiency%20for%20fine-tuning%20in%20common%20benchmarks "citation")

| 候选 | 核心问题 | 与 DPPO 的关系 | 复现条件与主要障碍 | 项目适配判断 |
|---|---|---|---|---|
| **DSRL，CoRL 2025** | 冻结扩散网络，在 latent-noise 空间进行 RL | 官方代码直接基于 DPPO；同一 Walker2d 权重 | 配置完整；主要风险是旧依赖和训练成本实测 | **首选：独立训练、直接比较、故事最清楚** |
| **ReinFlow，NeurIPS 2025** | 用 flow matching 减少去噪步数和微调成本 | 论文直接比较 DPPO，包含 Walker2d | 更换策略表示和预训练流程，复现链条更长 | 第二候选，适合效率主题；官方称代码、模型和 checkpoint 可用。[NeurIPS 2025](kimi-cite://web?url=https%3A%2F%2Fproceedings.neurips.cc%2Fpaper_files%2Fpaper%2F2025%2Fhash%2F98d6f928497d9eaad9f320fb2db3040d-Abstract-Conference.html&text=Code%2C%20model%2C%20and%20checkpoints%20available%20on%20the%20project%20website "citation") |
| **LP-DS，ICML 2026** | 给噪声空间控制加入拉格朗日信任区域，缓解不稳定和 mode collapse | 直接比较 DSRL、DPPO，包含 Walker2d | 很前沿，但本次未核实到明确官方训练仓库 | 适合作为最新相关工作，不宜把“简单加约束”再宣称创新。[ICML 2026](kimi-cite://web?url=https%3A%2F%2Ficml.cc%2Fvirtual%2F2026%2Fposter%2F65007&text=We%20propose%20Lagrangian%20Perturbation%20Diffusion%20Steering "citation") |
| **扰动训练 DPPO** | 微调时随机化外力或动力学，提升抗扰动 | 与冯玉祥标准 DPPO 互补 | 需要修改环境、训练两组策略并标定扰动范围 | 有价值但范围较大；DPPO 原论文已讨论一定鲁棒性，必须谨慎界定增量 |
| **DynaGuide，NeurIPS 2025** | 用外部动力学模型在推理时引导扩散策略 | 与旧 GRITS 引导思路相近 | 需要额外动力学模型；原实验集中于 CALVIN 操作任务 | 迁移成本高，不建议当前转向。[NeurIPS 2025](kimi-cite://web?url=https%3A%2F%2Fproceedings.neurips.cc%2Fpaper_files%2Fpaper%2F2025%2Fhash%2F3ec6c6fc9065aa57785eb05dffe7c3db-Abstract-Conference.html&text=integrating%20an%20external%20dynamics%20model "citation") |
| **HumanoidBench＋FastTD3** | 用高效 off-policy RL 训练完整人形 | 无扩散预训练，和 DPPO 关系较远 | FastTD3 是 arXiv 技术报告；完整人形比较难以统一 | 可作补充背景，不作主线；官方报告部分任务单张 A100 三小时内完成。[FastTD3](kimi-cite://web?url=https%3A%2F%2Farxiv.org%2Fabs%2F2505.22642&text=under%203%20hours%20on%20a%20single%20A100%20GPU "citation") |

### 2.2 被排除路线的原因

Policy Decorator 虽是 ICLR 2025 的模型无关在线改进方法，也能处理 Diffusion Policy，但其官方实验是 ManiSkill 和 Adroit 的八个任务，迁移到双足行走需要自行补齐环境、预训练策略与比较基线，容易重新演变成另一项操作任务研究。[ICLR 2025](kimi-cite://web?url=https%3A%2F%2Fproceedings.iclr.cc%2Fpaper_files%2Fpaper%2F2025%2Fhash%2F45c361d4117d598d4bb6568b407e9ac9-Abstract-Conference.html&text=eight%20tasks%20across%20two%20benchmarks%E2%80%94ManiSkill%20and%20Adroit "citation") HumanoidBench 本身是 RSS 2024 的完整基准，提供 PPO、SAC、DreamerV3 和 TD-MPC2，但官方训练设置包含 10M 环境步，部分配置约 48 小时，短期复现成本明显偏高。[RSS 2024](kimi-cite://web?url=https%3A%2F%2Fwww.roboticsproceedings.org%2Frss20%2Fp061.pdf&text=DreamerV3%20and%20SAC%20are%20trained%20for%2010M "citation")

只做 checkpoint 选择、只减少去噪步数或只施加一种外力，也不建议作为核心题目。这些实验可以成为消融，但单独拿出来容易再次落入“只调整一个变量”的小问题。DSRL 路线则包含一个明确的算法级对照：更新整个扩散策略的一部分权重，与冻结网络并训练外部噪声控制器，是两种不同的在线适配范式。鲁棒性扩展应服务于这个主问题，而不是重新变成孤立的扰动工程。

## 3. 推荐题目与科学问题

### 3.1 推荐题目

**Weight-Space versus Latent-Space Fine-Tuning of Diffusion Policies for Robust Locomotion**  
中文解释：**面向鲁棒行走的扩散策略微调：修改网络权重，还是学习控制噪声空间？**

DPPO 官方 Walker2d 配置使用 20 个去噪步骤，并微调其中 10 步；DSRL 配置则冻结同一个预训练网络，通过 5 步 DDIM 前向生成动作，训练噪声空间控制器。两种方法并不只是“两个名字不同的 RL 算法”，而是对预训练知识采取不同处理：DPPO 允许原策略网络改变，DSRL 试图保留原策略并改变其采样过程。[DPPO 官方配置](kimi-cite://web?url=https%3A%2F%2Fraw.githubusercontent.com%2Firom-princeton%2Fdppo%2Fmain%2Fcfg%2Fgym%2Ffinetune%2Fwalker2d-v2%2Fft_ppo_diffusion_mlp.yaml&text=denoising_steps%3A%2020%0Aft_denoising_steps%3A%2010 "citation")[DSRL 官方配置](kimi-cite://web?url=https%3A%2F%2Fraw.githubusercontent.com%2Fajwagen%2Fdsrl%2Fmain%2Fcfg%2Fgym%2Fdsrl_walker.yaml&text=ddim_steps%3A%205 "citation")

### 3.2 四个研究问题

| 研究问题 | 要回答的内容 | 主要证据 |
|---|---|---|
| **RQ1：样本效率** | 在相同原始环境步数下，哪种方法提升更快 | return／环境步曲线、达到指定表现所需步数 |
| **RQ2：最终表现** | 在各自官方推荐配置下，最终行走表现如何 | return、净位移、存活时间、健康终止率 |
| **RQ3：鲁棒性** | 面对未见过的动力学变化，哪种微调方式更稳定 | 配对扰动测试、性能保持率、摔倒视频 |
| **RQ4：计算成本** | 样本效率是否以更高墙钟或显存成本为代价 | 训练墙钟、峰值显存、可训练参数量、推理延迟 |

鲁棒性是复现之外的扩展贡献，但目前只能称为“拟研究的空白”，不能在完成系统查重和实验前宣称首次提出。DSRL 原论文主要证明样本效率、在线适配和黑盒策略改进，其“鲁棒性”讨论并不等同于对 Walker2d 动力学扰动的系统比较。DPPO 原论文则已讨论初始状态与动力学扰动，因此你的新增价值应是**在统一协议下比较 DPPO 与 DSRL**，而不是单独证明 DPPO 有鲁棒性。

## 4. 可执行实验设计

### 4.1 最小训练与评估矩阵

正式复现最好使用 3 个训练随机种子；若要严格对齐 DSRL 原论文的在线实验，应扩展到 5 个。工程上可先用 1 个种子完成短程 smoke test，确认环境、日志和 checkpoint 均能运行，再启动 3 个正式种子。原论文报告 5 个种子和 5–10 倍样本效率提升，本项目的职责是验证这些结论能否在当前配置下重现，而不是预先写成自己的结果。[DSRL 论文附录](kimi-cite://web?url=https%3A%2F%2Fraw.githubusercontent.com%2Fmlresearch%2Fv305%2Fmain%2Fassets%2Fwagenmaker25a%2Fwagenmaker25a.pdf&text=Each%20experiment%20is%20averaged%20over%205%20seeds "citation")

| 组别 | 预训练起点 | 微调方式 | 训练责任 | 主要用途 |
|---|---|---|---|---|
| BC | 官方 `state_3000.pt` | 无 | 双方共享 | 测量初始性能 |
| DPPO | 同一官方权重 | 权重空间 PPO 微调 | 冯玉祥 | 权重空间基线 |
| DSRL | 同一官方权重 | 冻结网络，训练 latent-noise controller | 你 | 独立算法路线 |
| DSRL-SAC，可选 | 同一官方权重 | 不使用 noise aliasing 的版本 | 你 | 判断 noise aliasing 是否必要 |

每个最终 checkpoint 建议在相同条件下先运行 20 个配对评估 episode，确认方差和失败模式后再扩大到 50 个。这里的 20 和 50 是本项目建议的评估预算，不是论文原始数字。选择 checkpoint 时使用 validation seeds，最终只报告未参与选择的 test seeds。若比较鲁棒性，所有方法必须使用完全相同的初始状态、策略噪声种子和扰动序列，并保存配置清单与配对视频。

### 4.2 公平比较规则

样本效率必须按**原始环境步数**比较，不能直接比较 iteration：DPPO 默认 40 个并行环境，DSRL 官方 Walker2d 配置为 4 个环境，且二者每次执行 4 步动作块。最终性能可以先采用各自官方推荐配置，这是“最佳可行方法”的比较；推理效率则应另做相同硬件、相同 batch 和相同 episode 条件的测量。DPPO 的 20 步与 DSRL 的 5 步 DDIM 不能简单强行统一，否则可能损害其中一方；若要研究去噪预算，应把它列为单独消融，并清楚标注不是官方主配置。

| 比较维度 | 必须统一 | 不应直接统一或混用 |
|---|---|---|
| 预训练 | 同一 checkpoint、normalization、17 维状态、6 维动作、4 步动作块 | 不同数据集或不同预训练质量 |
| 训练 | 记录原始环境步数、训练种子、代码版本、奖励与 episode 长度 | 用 iteration 数代替环境步数 |
| 评估 | 相同 test seeds、初始状态、扰动序列和 episode 条件 | Walker2d 与 Humanoid-v5 的原始 return 排名 |
| 计算成本 | 同 GPU、同测量脚本、同 batch、含通信与仿真的墙钟 | 把不同机器上的训练时间直接比较 |
| 推理预算 | 主结果用各自官方配置；附加实验再控制去噪预算 | 把 DDIM 与 DDPM 步数当作完全等价 |

### 4.3 鲁棒性扩展

鲁棒性建议只选两类扰动，避免实验无限膨胀：第一类是**动力学参数变化**，例如 torso mass 或地面 friction；第二类是**短时外部推力**。先用小规模 pilot 标定扰动强度，使基线既不全成功也不全部摔倒，再固定测试范围。正式测试应包含训练未见过的强度，并同时报告原始 return、存活时间、净位移和性能保持率，防止某一方法仅靠保守站立获得“更稳但不动”的表面优势。

推荐的最终图表包括：三种策略在正常环境下的学习曲线、相同环境步数下的表现、不同扰动强度下的性能保持曲线、训练墙钟与样本效率散点图，以及典型失败的配对视频。所有图表必须来自本次日志；原论文曲线只能用于文献回顾，不能与自己的训练结果混画。若 DSRL 未优于 DPPO，也可以形成有价值的负面结论，例如噪声空间控制虽然样本效率高，但对某类动力学偏移更敏感，或样本效率被更高的单步计算成本抵消。

## 5. 团队整合方式

### 5.1 统一叙事

团队最终可以按“共享起点—两条微调路线—统一可靠性评价—可选人形扩展”组织，而不是三个人分别展示互不相关的机器人。冯玉祥负责标准 DPPO 及其训练日志，你负责 DSRL 和统一对照实验，Kaidi 的 Humanoid-v5 工作只在方法与环境明确后决定是否作为跨 embodiment 扩展。跨机器人比较应使用相对基线提升、存活时间或性能保持率，不应直接比较不同奖励函数的绝对 return。

旧 GRITS 工作只在开头承担一个动机：前期操作任务中，离线表现更好的 checkpoint 可能出现更差的闭环结果，因此本项目坚持通过受控 rollout 判断微调收益。随后全部进入 Walker2d，不再展开铲取实验。这样既不浪费过去工作，也不会让最终汇报显得由“挖食物”和“机器人走路”两段硬拼而成。

### 5.2 开跑前的最小确认

开始前只需与队友确认三个边界：冯玉祥提供 DPPO 的配置、checkpoint 和原始环境步日志；你独立负责 DSRL，不重复他的标准 DPPO 训练；Kaidi 说明自己是否已经在做 DPPO／DSRL 或相同的动力学扰动比较。如果 Kaidi 只是 Humanoid-v5 基线训练，则没有直接重复；如果他也在做相同的 DPPO–DSRL 对照，就需要重新划分算法或评估范围。

推荐先把第一条 DSRL smoke run 跑通，再承诺完整复现。烟雾测试只验证环境、权重、日志和视频，不作为性能结论；正式结果至少包含训练种子、原始环境步、统一测试种子和局限性。5090 的算力条件看起来足够覆盖官方 A5000 实验的硬件层级，但旧版 MuJoCo／Gym 依赖、CUDA 兼容、40 个 DPPO 并行环境的显存，以及实际训练墙钟，都必须实测，不能提前保证与原论文一致。

## 6. 最终建议

**选择 DSRL，而不是另起一个完整人形环境，也不是继续修改 GRITS 铲取任务。** 这个方向同时具备近期顶会依据、官方代码、相同预训练起点、独立训练空间和清晰的团队比较接口。你的核心结果不是“我也训练了一个 Walker2d”，而是回答：**当同一个扩散策略需要在线适应时，修改网络权重与学习控制噪声空间，哪一种在样本、鲁棒性和计算成本之间更值得？**

实验范围应保持克制：先完成 BC／DPPO／DSRL 的正常环境对照，再加入一种动力学参数变化和一种外力扰动；DSRL-SAC 消融、ReinFlow 和 Humanoid 都列为可选扩展。这样即使时间不足，也能交付完整的算法级比较，而不会只剩一堆未完成的复杂环境搭建。
