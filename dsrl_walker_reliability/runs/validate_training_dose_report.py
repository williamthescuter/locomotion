"""Validate the final Chinese report against saved result files."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
REPORT = ROOT / "Training_Dose_and_Critic_Findings.md"
text = REPORT.read_text(encoding="utf-8")

training = json.loads((RUNS / "400k_seed1" / "training_dose_seed1_summary.json").read_text(encoding="utf-8"))
fresh = json.loads((RUNS / "fresh_critic_confirmation" / "fresh_critic_confirmation_summary.json").read_text(encoding="utf-8"))
policy = json.loads((RUNS / "policy_confirmation_100" / "policy_confirmation_summary.json").read_text(encoding="utf-8"))
conservative = {
    dose: json.loads((RUNS / "conservative_policy_confirmation_100" / f"conservative_policy_confirmation_{dose}_summary.json").read_text(encoding="utf-8"))
    for dose in ("100k", "400k")
}

assert training["training"]["100k"]["raw_environment_steps_including_initial_collection"] == 100016
assert training["training"]["400k"]["raw_environment_steps_including_initial_collection"] == 400016
assert training["training"]["400k"]["config_to_final_save_elapsed_seconds"] == 2720.547716856003
assert training["validation"]["prefix_exactly_reproduced"] is False
assert fresh["validation"]["candidate_rollouts_per_model"] == 512
assert fresh["per_dose"]["400k"]["mean_candidate_pool_return"] > fresh["per_dose"]["100k"]["mean_candidate_pool_return"]
assert fresh["per_dose"]["400k"]["pairwise_concordance_rate"] < 0.5
assert policy["validation"]["total_episodes"] == 400

for dose in ("100k", "400k"):
    result = conservative[dose]
    assert result["validation"]["total_episodes"] == 300
    assert result["validation"]["checkpoint_sha256"] == training["training"][dose]["checkpoint_sha256"]
    assert result["paired_contrasts"]["conservative_vs_k4"]["return_mean_change"] < 0
    assert result["paired_contrasts"]["conservative_vs_k4"]["early_termination_rate_change"] > 0
    csv_path = RUNS / "conservative_policy_confirmation_100" / f"conservative_policy_confirmation_{dose}_episodes.csv"
    with csv_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 300
    assert len({(r["method"], r["env_seed"], r["policy_seed"]) for r in rows}) == 300

required_text = [
    "100,016", "400,016", "2720.5477", "52.60%", "47.92%", "1191.32",
    "−174.59", "−77.93", "+4 pp", "不是一个确定状态无损续训".replace("不是一个确定状态无损续训", "不是从同一个确定状态无损续训"),
    "不是人工观看视频标注的摔倒率", "不声称已被顶会录用",
]
for snippet in required_text:
    assert snippet in text, snippet

for target in re.findall(r"!\[[^]]*\]\(([^)]+)\)", text):
    assert (ROOT / target).is_file(), target

assert "total_timesteps=cfg.train.get(\"total_timesteps\", 20000000)" in (ROOT / "upstream" / "train_dsrl_limited.py").read_text(encoding="utf-8")
print("PASS: report figures, hashes, episode counts, key claims, image links, and upstream default verified.")
