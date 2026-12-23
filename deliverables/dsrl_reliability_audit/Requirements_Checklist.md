# 讲座要求对应清单

来源：`blendedlearning_talk_20261211 s7.pdf`（Session 7，2026-12-11）。

| PDF 要求 | 已准备的材料 |
|---|---|
| 展示最终项目，遵循 intro / related work / method / experimental result | `dsrl_reliability_audit.pptd` 及交付后的 PPTX，共 15 页 |
| 写摘要：问题、先前方法、改进思路、方法、实验结果 | `Abstract.md`；同样写入 GitHub README |
| 定义指标并提出瓶颈假设 | PPT 第 2、5、6、11 页；回报、提前结束率、Spearman、top-1 与训练种子单位 |
| 定量结果 | PPT 第 7–10 页；两个正式协议共 3,600 个完整回合，另有 4,608 条候选轨迹 |
| 定性结果：图片与视频 | `runs/qualitative/source_vs_actor200k_seed2.mp4`、对应 poster PNG 和 PPT 第 12 页 |
| 易于理解、定义术语、解释关键代码 | PPT 第 3–4 页；`Speaker_Guide.md` 提供英文稿和中文解释 |
| GitHub 项目页面 | `dsrl_walker_reliability/README.md`，含摘要、结果图、视频、文件结构与运行命令 |
| 描述如何运行代码 | README 的安装、完整复现、视频渲染命令；PPT 第 13 页 |
| 结论边界 | PPT 第 11、14 页；README 的 Limitations；两份中文实验报告 |

## 使用顺序

1. 先看 `Speaker_Guide.md`，理解每页在讲什么。
2. 用英文 PPT 展示，到第 12 页时播放 Walker MP4。
3. 把 `dsrl_walker_reliability` 目录上传到 GitHub 后，根目录 `README.md` 会自动成为项目页面。
4. 不要把三种子描述性区间说成很强的统计证明，不要把 K4 说成 DSRL 原论文部署步骤，也不要把 actor-only 的负向结果外推成完整联合训练必然失败。
