"""Validate key claims and artifacts in the Chinese continuation report."""
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "critic_continuation_20k"
FORMAL = ROOT / "evaluation"
DOSE = ROOT / "dose_analysis"
report_path = RUNS.parent / "Critic_Only_vs_Joint_Findings.md"
text = report_path.read_text(encoding="utf-8")
formal = json.loads((FORMAL / "continuation_analysis_summary.json").read_text(encoding="utf-8"))
dose = json.loads((DOSE / "critic_only_dose_summary.json").read_text(encoding="utf-8"))

assert "<!-- DOSE_TREND -->" not in text
assert formal["validation"]["source_vs_critic_only_k1_return_max_abs_difference"] == 0.0
assert formal["validation"]["source_vs_critic_only_k1_exact_return_episodes"] == 100
assert formal["validation"]["extra_transitions_per_arm"] == 20000
assert formal["validation"]["extra_raw_environment_steps_per_arm"] == 80000
assert formal["validation"]["extra_critic_updates_per_arm"] == 50000
assert formal["validation"]["fresh_critic_seeds"].endswith("followup=30000..30127")
assert dose["extra_transitions"] == [0, 5000, 10000, 15000, 20000]
assert len({row["checkpoint_sha256"] for row in dose["per_checkpoint"].values()}) == 5
for steps in (5000, 10000, 15000, 20000):
    assert dose["paired_vs_source"][str(steps)]["critic"]["pool_return"]["mean_change"] == 0.0
    assert dose["paired_vs_source"][str(steps)]["critic"]["oracle_return"]["mean_change"] == 0.0

expected_text = [
    "3649.79", "14%", "2916.90", "+88.93", "[−92.43, +272.22]",
    "+273.95", "[+34.81, +522.79]", "−0.1750", "44.27%", "9.38%",
    "86.94", "10.31", "100/100", "30000..30127", "20,000 transitions",
    "80,000 raw environment steps", "50,000 次 action critic 梯度更新",
    "不是已经证实的机制",
]
for value in expected_text:
    assert value in text, f"Missing report claim: {value}"
for steps, label in ((0, "0"), (5000, "5k"), (10000, "10k"), (15000, "15k"), (20000, "20k")):
    row = dose["per_checkpoint"][str(steps)]
    assert f"| {label} |" in text
    assert f"{row['policy_k4']['return_mean']:.2f}" in text
    assert f"{row['policy_k4']['early_termination_rate']:.0%}" in text

for path in (
    FORMAL / "continuation_critic_comparison.png",
    FORMAL / "continuation_policy_comparison.png",
    DOSE / "critic_only_value_trend.png",
    DOSE / "critic_only_policy_trend.png",
):
    assert path.is_file() and path.stat().st_size > 10000, f"Missing or suspicious chart: {path}"
for path in (
    FORMAL / "continuation_critic_states.csv",
    FORMAL / "continuation_policy_episodes.csv",
    DOSE / "critic_only_dose_metrics.csv",
):
    assert path.is_file() and path.stat().st_size > 1000, f"Missing data table: {path}"
print("Report claims, checkpoint identities, frozen-actor controls, tables and chart files passed validation.")
