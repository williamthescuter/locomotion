"""Validate the preregistered multiseed report against saved analysis outputs."""
import csv
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "critic_continuation_multiseed"
ANALYSIS = ROOT / "analysis"
summary = json.loads((ANALYSIS / "multiseed_confirmation_summary.json").read_text(encoding="utf-8"))
protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
report = (RUNS.parent / "Critic_Multiseed_Confirmation_Findings.md").read_text(encoding="utf-8")
old_report = (RUNS.parent / "Critic_Only_vs_Joint_Findings.md").read_text(encoding="utf-8")

assert protocol["status"] == "fixed_before_training"
assert protocol["new_independent_training_seeds"] == [2, 3, 4]
assert summary["experimental_unit"] == "Training seed"
assert summary["total_new_policy_episodes"] == 1800
assert summary["total_new_critic_candidate_rollouts"] == 4608
assert all(summary["validation"][str(seed)]["passed"] for seed in (2, 3, 4))
for seed in (2, 3, 4):
    assert (ROOT / f"seed{seed}" / "continuation" / "training_validation.json").is_file()
    for model in ("source_400k", "critic_only", "joint"):
        assert (ROOT / f"seed{seed}" / "evaluation" / f"{model}_policy.json").is_file()
        assert (ROOT / f"seed{seed}" / "evaluation" / f"{model}_critic_audit.json").is_file()

cross = summary["cross_seed"]
primary = cross["primary_critic_only_k4_minus_source_k4_return"]
assert primary["positive_seeds"] == 2 and primary["negative_seeds"] == 1
assert round(primary["mean"], 2) == 31.15
assert [round(x, 2) for x in primary["per_seed"]] == [78.08, -19.46, 34.81]
assert [round(x, 2) for x in primary["descriptive_student_t_95pct_ci_df2"]] == [-90.26, 152.55]
assert round(cross["joint_k1_minus_source_k1_return"]["mean"], 2) == -64.06
assert round(cross["critic_only_minus_source_spearman"]["mean"], 4) == 0.0375
assert cross["critic_only_minus_source_spearman"]["positive_seeds"] == 3
for seed in (2, 3, 4):
    joint_k4 = summary["per_seed"][str(seed)]["policy_contrasts"]["joint_k4_minus_source_k4"]["return_mean_change"]
    assert joint_k4 < 0

expected = [
    "+78.08、−19.46、+34.81", "+31.15", "[−90.26, +152.55]",
    "−2、+3、−4 个百分点", "−64.06", "[−222.69, +94.58]",
    "−286.15、−38.81、−267.26", "0.0375", "[−0.0401, +0.1151]",
    "51.6%", "1800 个完整回合", "4608 条候选轨迹", "2/3 为正",
    "训练种子，不是回合", "seed 1 的单次运行现象", "不能把 seed 1 的积极点估计当作可靠改进",
]
for value in expected:
    assert value in report, f"Missing or changed report claim: {value}"
assert "后续复核更新" in old_report and "seed 1 探索记录" in old_report
assert "后续三个独立种子没有复现" in old_report

with (ANALYSIS / "multiseed_primary_contrasts.csv").open(encoding="utf-8", newline="") as handle:
    rows = list(csv.DictReader(handle))
assert [int(row["training_seed"]) for row in rows] == [2, 3, 4]
for row in rows:
    seed = row["training_seed"]
    effect = float(row["return_change"])
    formatted = f"{effect:+.2f}"
    assert formatted in report or formatted.replace("-", "−") in report
    assert summary["per_seed"][seed]["policy_contrasts"]["primary_critic_only_k4_minus_source_k4"]["return_mean_change"] == effect

for path in (
    ANALYSIS / "multiseed_primary_replication.png",
    ANALYSIS / "multiseed_critic_ranking.png",
):
    assert path.is_file() and path.stat().st_size > 10000
for path in (
    ANALYSIS / "multiseed_policy_metrics.csv",
    ANALYSIS / "multiseed_primary_contrasts.csv",
):
    assert path.is_file() and path.stat().st_size > 500
print("Multiseed protocol, all seed validations, primary/joint/critic effects, report corrections, tables and charts passed.")
