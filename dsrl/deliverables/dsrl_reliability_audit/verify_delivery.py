from pathlib import Path
import json
import re

root = Path(r"<workspace>")
deck = root / "deliverables" / "dsrl_reliability_audit"
repo = root / "dsrl_walker_reliability"

critic = json.loads((repo / "runs/critic_continuation_multiseed/analysis/multiseed_confirmation_summary.json").read_text(encoding="utf-8"))
actor = json.loads((repo / "runs/actor_dose_multiseed/analysis/actor_dose_summary.json").read_text(encoding="utf-8"))
video = json.loads((repo / "runs/qualitative/source_vs_actor200k_seed2.json").read_text(encoding="utf-8"))

c = critic["cross_seed"]["primary_critic_only_k4_minus_source_k4_return"]
a = actor["cross_seed"]["primary_actor200k_k1_minus_source_k1_return"]
assert [round(v, 2) for v in c["per_seed"]] == [78.08, -19.46, 34.81]
assert round(c["mean"], 2) == 31.15
assert [round(v, 2) for v in c["descriptive_student_t_95pct_ci_df2"]] == [-90.26, 152.55]
assert [round(v, 2) for v in a["per_seed"]] == [-147.33, -77.96, -126.35]
assert round(a["mean"], 2) == -117.21
assert [round(v, 2) for v in a["descriptive_student_t_95pct_ci_df2"]] == [-205.59, -28.83]
assert critic["total_new_policy_episodes"] == 1800
assert actor["total_policy_episodes"] == 1800
assert critic["total_new_critic_candidate_rollouts"] == 4608
assert all(v["passed"] for v in critic["validation"].values())
assert all(v["passed"] for v in actor["validation"].values())
assert critic["cross_seed"]["critic_only_minus_source_spearman"]["mean"] == 0.0375
assert actor["new_environment_interactions_during_actor_training"] == 0
assert round(video["source"]["return"], 2) == 3845.32 and video["source"]["raw_steps"] == 1000
assert round(video["actor_200k"]["return"], 2) == 1356.54 and video["actor_200k"]["raw_steps"] == 396

required = [
    deck / "dsrl_reliability_audit.pptd",
    deck / "Abstract.md",
    deck / "Speaker_Guide.md",
    deck / "Requirements_Checklist.md",
    repo / "README.md",
    repo / "runs/qualitative/source_vs_actor200k_seed2.mp4",
    repo / "runs/qualitative/source_vs_actor200k_seed2_poster.png",
    repo / "run_critic_multiseed_confirmation.sh",
    repo / "run_actor_dose_multiseed.sh",
    repo / "runs/analyze_critic_multiseed_confirmation.py",
    repo / "runs/analyze_actor_dose_multiseed.py",
]
for path in required:
    assert path.is_file() and path.stat().st_size > 0, f"Missing or empty: {path}"

pages = sorted((deck / "pages").glob("*.page"))
assert len(pages) == 15
page_text = "\n".join(p.read_text(encoding="utf-8") for p in pages)
for expected in ["+31.15", "−117.21", "+0.0375", "51.6%", "3,600", "4,608", "8,004", "not the original", "not human-annotated"]:
    assert expected in page_text, f"Missing deck claim or guardrail: {expected}"

readme = repo / "README.md"
for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", readme.read_text(encoding="utf-8")):
    if not re.match(r"https?://", target):
        assert (repo / target).is_file(), f"Broken README local link: {target}"

print("PASS: raw metrics, validation flags, video metadata, 15 pages, required files, and README local links verified.")
