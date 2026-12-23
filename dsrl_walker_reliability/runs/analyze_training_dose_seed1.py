import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS_DIR = Path(__file__).resolve().parent
EXTENDED_DIR = RUNS_DIR / "400k_seed1"

old_dev = json.loads((RUNS_DIR / "candidate_eval_seed1.json").read_text(encoding="utf-8"))
old_fresh = json.loads((RUNS_DIR / "candidate_confirm_stochastic_k4_seed1.json").read_text(encoding="utf-8"))
new_dev = json.loads((EXTENDED_DIR / "paired_dev.json").read_text(encoding="utf-8"))
new_fresh = json.loads((EXTENDED_DIR / "paired_fresh.json").read_text(encoding="utf-8"))
old_audit = json.loads((RUNS_DIR / "critic_audit_seed1.json").read_text(encoding="utf-8"))
new_audit = json.loads((EXTENDED_DIR / "critic_audit.json").read_text(encoding="utf-8"))
old_training = json.loads((RUNS_DIR / "100k_seed1" / "pilot_verification.json").read_text(encoding="utf-8"))
new_training = json.loads((EXTENDED_DIR / "pilot_verification.json").read_text(encoding="utf-8"))
prefix_audit = json.loads((EXTENDED_DIR / "training_prefix_validation.json").read_text(encoding="utf-8"))

assert old_dev["checkpoint_sha256"] != new_dev["checkpoint_sha256"]
assert new_dev["checkpoint_sha256"] == new_fresh["checkpoint_sha256"] == new_audit["checkpoint_sha256"]
assert new_training["checkpoints"][0]["sha256"] == new_dev["checkpoint_sha256"]
assert old_training["seed"] == new_training["seed"] == 1
assert new_training["passed"] is True
assert prefix_audit["covers_original_logged_prefix"] is True
assert prefix_audit["unexpected_config_changes"] == []
assert old_audit["checkpoint_sha256"] == old_dev["checkpoint_sha256"]
assert [(r["env_seed"], r["candidate_policy_seed"], r["followup_policy_seeds"]) for r in old_audit["states_data"]] == [(r["env_seed"], r["candidate_policy_seed"], r["followup_policy_seeds"]) for r in new_audit["states_data"]]
for old_data, new_data, env_start, policy_start in [(old_dev, new_dev, 10000, 20000), (old_fresh, new_fresh, 11000, 21000)]:
    for method in ["stochastic_k1", "stochastic_k4"]:
        old_rows = old_data["method_results"][method]["episodes_data"]
        new_rows = new_data["method_results"][method]["episodes_data"]
        assert len(old_rows) == len(new_rows) == 20
        expected = [(env_start + i, policy_start + i) for i in range(20)]
        assert [(r["env_seed"], r["policy_seed"]) for r in old_rows] == expected
        assert [(r["env_seed"], r["policy_seed"]) for r in new_rows] == expected


def metrics(rows):
    returns = np.array([row["return"] for row in rows], dtype=np.float64)
    lengths = np.array([row["raw_steps"] for row in rows], dtype=np.int64)
    return {
        "return_mean": float(returns.mean()),
        "early_termination_rate": float((lengths < 1000).mean()),
        "worst_20pct_return_mean_cvar": float(np.sort(returns)[:4].mean()),
        "mean_action_selection_ms": float(np.mean([row["mean_action_selection_ms"] for row in rows])),
    }


def bootstrap_mean_interval(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(10000, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def paired_episode_change(old_rows, new_rows, key, seed):
    if key == "return":
        delta = np.array([new["return"] - old["return"] for old, new in zip(old_rows, new_rows)])
    elif key == "early_termination_rate":
        delta = np.array([(new["raw_steps"] < 1000) - (old["raw_steps"] < 1000) for old, new in zip(old_rows, new_rows)], dtype=np.float64)
    else:
        raise ValueError(key)
    return {
        "mean_change": float(delta.mean()),
        "paired_bootstrap_95pct_ci": bootstrap_mean_interval(delta, seed),
        "note": "Percentile bootstrap over 20 matched seed pairs; descriptive uncertainty, not proof across training seeds.",
    }


paired = {}
for split, old_data, new_data in [("development", old_dev, new_dev), ("fresh", old_fresh, new_fresh)]:
    paired[split] = {}
    for dose, data in [("100k", old_data), ("400k", new_data)]:
        baseline_rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        k4_rows = data["method_results"]["stochastic_k4"]["episodes_data"]
        baseline = metrics(baseline_rows)
        k4 = metrics(k4_rows)
        paired[split][dose] = {
            "stochastic_k1": baseline,
            "stochastic_k4": k4,
            "k4_minus_baseline": {key: k4[key] - baseline[key] for key in baseline},
        }


def audit_metrics(data):
    summary = data["summary"]
    return {
        "mean_spearman": summary["mean_spearman_per_state"],
        "pairwise_concordance_rate": summary["pairwise_concordance_rate"],
        "top1_oracle_accuracy": summary["top1_oracle_accuracy"],
        "selection_lift_over_pool": summary["mean_selection_lift_over_candidate_pool"],
        "regret_magnitude_oracle_minus_selected": -summary["mean_top1_regret"],
        "candidate_pool_return": summary["mean_candidate_pool_return"],
        "oracle_return": summary["mean_oracle_return"],
    }


critic = {"100k": audit_metrics(old_audit), "400k": audit_metrics(new_audit)}
critic_change = {key: critic["400k"][key] - critic["100k"][key] for key in critic["100k"]}

policy_uncertainty = {}
for split_index, (split, old_data, new_data) in enumerate([("development", old_dev, new_dev), ("fresh", old_fresh, new_fresh)]):
    old_baseline = old_data["method_results"]["stochastic_k1"]["episodes_data"]
    new_baseline = new_data["method_results"]["stochastic_k1"]["episodes_data"]
    policy_uncertainty[split] = {
        "training_dose_change_stochastic_k1": {
            key: paired_episode_change(old_baseline, new_baseline, key, 3100 + split_index * 10 + key_index)
            for key_index, key in enumerate(["return", "early_termination_rate"])
        },
        "k4_minus_k1": {},
    }
    for dose_index, (dose, data) in enumerate([("100k", old_data), ("400k", new_data)]):
        baseline = data["method_results"]["stochastic_k1"]["episodes_data"]
        k4 = data["method_results"]["stochastic_k4"]["episodes_data"]
        policy_uncertainty[split]["k4_minus_k1"][dose] = {
            key: paired_episode_change(baseline, k4, key, 3200 + split_index * 20 + dose_index * 5 + key_index)
            for key_index, key in enumerate(["return", "early_termination_rate"])
        }

critic_uncertainty = {}
for key_index, (key, extractor) in enumerate({
    "mean_spearman": lambda row: row["spearman_q_vs_actual"],
    "selection_lift_over_pool": lambda row: row["selection_lift_over_candidate_pool_mean"],
    "regret_magnitude_oracle_minus_selected": lambda row: -row["top1_regret_selected_minus_oracle"],
    "top1_oracle_accuracy": lambda row: float(row["selected_is_actual_best"]),
}.items()):
    delta = np.array([extractor(new) - extractor(old) for old, new in zip(old_audit["states_data"], new_audit["states_data"])], dtype=np.float64)
    critic_uncertainty[key] = {
        "mean_change": float(delta.mean()),
        "paired_state_bootstrap_95pct_ci": bootstrap_mean_interval(delta, 4100 + key_index),
    }

report = {
    "scope": "Same-training-seed dose control: approximately 100k versus 400k raw environment steps including initial collection",
    "training": {
        "seed": 1,
        "100k": {
            **{key: old_training[key] for key in ["target_summed_environment_transitions", "actual_summed_environment_transitions", "raw_training_environment_steps", "raw_initial_collection_environment_steps", "raw_environment_steps_including_initial_collection", "config_to_final_save_elapsed_seconds"]},
            "checkpoint_sha256": old_training["checkpoints"][0]["sha256"],
        },
        "400k": {
            **{key: new_training[key] for key in ["target_summed_environment_transitions", "actual_summed_environment_transitions", "raw_training_environment_steps", "raw_initial_collection_environment_steps", "raw_environment_steps_including_initial_collection", "config_to_final_save_elapsed_seconds"]},
            "checkpoint_sha256": new_training["checkpoints"][0]["sha256"],
        },
        "diffusion_policy_remains_fixed": True,
        "other_optimization_hyperparameters_unchanged": True,
    },
    "paired_policy_evaluation": paired,
    "policy_paired_uncertainty": policy_uncertainty,
    "critic_audit": {"100k": critic["100k"], "400k": critic["400k"], "change_400k_minus_100k": critic_change},
    "critic_paired_uncertainty": critic_uncertainty,
    "validation": {
        "extended_checkpoint_verified": True,
        "extended_checkpoint_differs_from_original": True,
        "same_fixed_policy_evaluation_seeds": True,
        "same_critic_audit_states_and_random_seeds": True,
        "unexpected_config_changes": prefix_audit["unexpected_config_changes"],
        "prefix_exactly_reproduced": prefix_audit["prefix_exactly_reproduced"],
        "note": "This is one matched-configuration training-seed dose control, not a bit-exact continuation. Improvement would support undertraining but still requires fresh-state confirmation; no improvement would argue against training amount as the sole explanation. GPU and parallel-environment nondeterminism plus one training seed limit causal attribution.",
    },
}
(EXTENDED_DIR / "training_dose_seed1_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (EXTENDED_DIR / "training_dose_seed1_policy_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["split", "dose", "method", "return_mean", "early_termination_rate", "worst_20pct_return_mean_cvar", "mean_action_selection_ms"])
    for split, split_data in paired.items():
        for dose, dose_data in split_data.items():
            for method in ["stochastic_k1", "stochastic_k4"]:
                values = dose_data[method]
                writer.writerow([split, dose, method, values["return_mean"], values["early_termination_rate"], values["worst_20pct_return_mean_cvar"], values["mean_action_selection_ms"]])

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Does more training fix the critic? — seed 1 dose control", fontsize=18, fontweight="bold", y=0.985)
x = np.arange(2)
colors = ["#6B7280", "#2563EB"]
labels = ["100k raw steps", "400k raw steps"]
panels = [
    ("mean_spearman", "A. Q ranking correlation", "Mean Spearman (higher is better)", False),
    ("pairwise_concordance_rate", "B. Pairwise ordering accuracy", "Accuracy (higher is better)", True),
    ("regret_magnitude_oracle_minus_selected", "C. Selection regret", "Oracle − selected (lower is better)", False),
    ("selection_lift_over_pool", "D. Benefit over a random candidate", "Selected − pool mean (higher is better)", False),
]
for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    values = [critic[dose][key] for dose in ["100k", "400k"]]
    bars = ax.bar(x, values, color=colors, alpha=0.55, width=0.56)
    for index, value in enumerate(values):
        label = f"{value:.1%}" if percentage else f"{value:.3f}" if key == "mean_spearman" else f"{value:.2f}"
        ax.text(index, value, label, ha="center", va="bottom" if value >= 0 else "top", fontweight="bold")
    if key == "mean_spearman":
        ax.axhline(0, color="#111827", linestyle="--", linewidth=1.2)
    if percentage:
        ax.axhline(0.5, color="#111827", linestyle="--", linewidth=1.2, label="Chance = 50%")
        ax.set_ylim(0, max(0.75, max(values) * 1.2))
        ax.legend(loc="best")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, labels)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.20)
fig.text(0.5, 0.015, "Identical 16 states, candidate seeds and paired follow-up seeds at both training doses. The diffusion policy remains fixed.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(EXTENDED_DIR / "training_dose_seed1_critic_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps(report, indent=2))
