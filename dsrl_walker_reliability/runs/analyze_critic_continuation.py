"""Analyze fresh-state and 100-episode evaluations of matched continuations."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "critic_continuation_20k"
EVAL = ROOT / "evaluation"
MODELS = ["source_400k", "critic_only", "joint"]
METHODS = ["stochastic_k1", "stochastic_k4"]
LABELS = {"source_400k": "400k source", "critic_only": "Critic-only", "joint": "Joint"}
COLORS = {"source_400k": "#6B7280", "critic_only": "#D97706", "joint": "#2563EB"}
N_BOOTSTRAP = 10000

training = {
    mode: json.loads((ROOT / mode / "continuation_manifest.json").read_text(encoding="utf-8"))
    for mode in ("critic_only", "joint")
}
assert training["critic_only"]["source_checkpoint_sha256"] == training["joint"]["source_checkpoint_sha256"]
assert training["critic_only"]["initial_replay_sha256"] == training["joint"]["initial_replay_sha256"]
assert training["critic_only"]["extra_critic_gradient_updates"] == training["joint"]["extra_critic_gradient_updates"] == 50000
for key in ("actor", "noise_critic", "entropy_coefficient", "actor_optimizer", "noise_critic_optimizer", "entropy_optimizer"):
    assert training["critic_only"]["unchanged"][key]
expected_hashes = {
    "source_400k": training["critic_only"]["source_checkpoint_sha256"],
    "critic_only": training["critic_only"]["final_checkpoint_sha256"],
    "joint": training["joint"]["final_checkpoint_sha256"],
}
critics = {
    model: json.loads((EVAL / f"{model}_critic_audit.json").read_text(encoding="utf-8"))
    for model in MODELS
}
policies = {
    model: json.loads((EVAL / f"{model}_policy.json").read_text(encoding="utf-8"))
    for model in MODELS
}
for model in MODELS:
    assert critics[model]["checkpoint_sha256"] == expected_hashes[model]
    assert policies[model]["checkpoint_sha256"] == expected_hashes[model]
    assert critics[model]["states_completed"] == 32
    assert critics[model]["candidate_k"] == 4
    assert critics[model]["followups_per_candidate"] == 4
    for index, row in enumerate(critics[model]["states_data"]):
        assert row["env_seed"] == 16000 + index
        assert row["candidate_policy_seed"] == 29000 + index
    assert set(policies[model]["method_results"]) == set(METHODS)
    for method in METHODS:
        rows = policies[model]["method_results"][method]["episodes_data"]
        assert len(rows) == 100
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(17000 + i, 31000 + i) for i in range(100)]
for index in range(32):
    seeds = None
    for model in MODELS:
        row = critics[model]["states_data"][index]
        current = (row["env_seed"], row["candidate_policy_seed"], row["followup_policy_seeds"])
        seeds = current if seeds is None else seeds
        assert current == seeds


def candidate_diversity(row):
    actions = np.asarray(row["candidate_action_chunks"], dtype=np.float64)
    return float(np.mean([
        np.sqrt(np.mean((actions[i] - actions[j]) ** 2))
        for i in range(4) for j in range(i + 1, 4)
    ]))


def critic_values(data):
    rows = data["states_data"]
    return {
        "spearman": np.asarray([r["spearman_q_vs_actual"] for r in rows], dtype=np.float64),
        "regret_magnitude": -np.asarray([r["top1_regret_selected_minus_oracle"] for r in rows], dtype=np.float64),
        "selection_lift": np.asarray([r["selection_lift_over_candidate_pool_mean"] for r in rows], dtype=np.float64),
        "top1_accuracy": np.asarray([r["selected_is_actual_best"] for r in rows], dtype=np.float64),
        "pool_return": np.asarray([r["candidate_pool_mean_return"] for r in rows], dtype=np.float64),
        "oracle_return": np.asarray([r["oracle_actual_return"] for r in rows], dtype=np.float64),
        "q_score_spread": np.asarray([np.ptp(r["scores_min_q"]) for r in rows], dtype=np.float64),
        "mean_twin_disagreement": np.asarray([np.mean(r["twin_disagreement_abs"]) for r in rows], dtype=np.float64),
    }


def critic_summary(data):
    values = critic_values(data)
    rows = data["states_data"]
    return {
        "states": 32,
        "candidate_rollouts": 512,
        "mean_spearman": float(values["spearman"].mean()),
        "pairwise_concordance_rate": float(sum(r["pairwise_concordant"] for r in rows) / sum(r["pairwise_total"] for r in rows)),
        "top1_oracle_accuracy": float(values["top1_accuracy"].mean()),
        "mean_regret_magnitude": float(values["regret_magnitude"].mean()),
        "mean_selection_lift": float(values["selection_lift"].mean()),
        "mean_candidate_pool_return": float(values["pool_return"].mean()),
        "mean_oracle_return": float(values["oracle_return"].mean()),
        "mean_q_score_spread": float(values["q_score_spread"].mean()),
        "mean_twin_disagreement": float(values["mean_twin_disagreement"].mean()),
    }


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def critic_contrast(left, right, seed):
    left_values = critic_values(critics[left])
    right_values = critic_values(critics[right])
    result = {}
    for index, key in enumerate(left_values):
        delta = right_values[key] - left_values[key]
        result[key] = {
            "right_minus_left_mean": float(delta.mean()),
            "paired_state_bootstrap_95pct_ci": bootstrap(delta, seed + index),
        }
    left_rows = critics[left]["states_data"]
    right_rows = critics[right]["states_data"]
    old = np.asarray([[r["pairwise_concordant"], r["pairwise_total"]] for r in left_rows])
    new = np.asarray([[r["pairwise_concordant"], r["pairwise_total"]] for r in right_rows])
    rng = np.random.default_rng(seed + 100)
    samples = np.empty(N_BOOTSTRAP)
    for i in range(N_BOOTSTRAP):
        selected = rng.integers(0, 32, 32)
        samples[i] = new[selected, 0].sum() / new[selected, 1].sum() - old[selected, 0].sum() / old[selected, 1].sum()
    result["pairwise_concordance_rate"] = {
        "right_minus_left_mean": critic_summary(critics[right])["pairwise_concordance_rate"] - critic_summary(critics[left])["pairwise_concordance_rate"],
        "paired_state_bootstrap_95pct_ci": [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))],
    }
    return result


def policy_metrics(rows):
    returns = np.asarray([r["return"] for r in rows], dtype=np.float64)
    lengths = np.asarray([r["raw_steps"] for r in rows], dtype=np.int64)
    return {
        "episodes": len(rows),
        "return_mean": float(returns.mean()),
        "return_std_sample": float(returns.std(ddof=1)),
        "early_termination_rate": float((lengths < 1000).mean()),
        "early_termination_episodes": int((lengths < 1000).sum()),
        "worst_20pct_return_mean_cvar": float(np.sort(returns)[:20].mean()),
        "mean_action_selection_ms": float(np.mean([r["mean_action_selection_ms"] for r in rows])),
    }


def policy_contrast(left_model, left_method, right_model, right_method, seed):
    left = policies[left_model]["method_results"][left_method]["episodes_data"]
    right = policies[right_model]["method_results"][right_method]["episodes_data"]
    left_returns = np.asarray([r["return"] for r in left])
    right_returns = np.asarray([r["return"] for r in right])
    left_early = np.asarray([r["raw_steps"] < 1000 for r in left], dtype=np.float64)
    right_early = np.asarray([r["raw_steps"] < 1000 for r in right], dtype=np.float64)
    returns_delta = right_returns - left_returns
    early_delta = right_early - left_early
    return {
        "right_minus_left": f"{right_model}/{right_method} minus {left_model}/{left_method}",
        "return_mean_change": float(returns_delta.mean()),
        "return_change_bootstrap_95pct_ci": bootstrap(returns_delta, seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_bootstrap_95pct_ci": bootstrap(early_delta, seed + 1),
        "return_improved_episodes": int((returns_delta > 1e-4).sum()),
        "return_worsened_episodes": int((returns_delta < -1e-4).sum()),
        "early_terminations_prevented": int((early_delta == -1).sum()),
        "early_terminations_induced": int((early_delta == 1).sum()),
    }


critic_per_model = {model: critic_summary(critics[model]) for model in MODELS}
critic_changes = {
    "critic_only_minus_source": critic_contrast("source_400k", "critic_only", 7100),
    "joint_minus_source": critic_contrast("source_400k", "joint", 7200),
    "joint_minus_critic_only": critic_contrast("critic_only", "joint", 7300),
}
policy_per_model = {
    model: {method: policy_metrics(policies[model]["method_results"][method]["episodes_data"]) for method in METHODS}
    for model in MODELS
}
policy_k4_vs_k1 = {
    model: policy_contrast(model, "stochastic_k1", model, "stochastic_k4", 8100 + i * 100)
    for i, model in enumerate(MODELS)
}
policy_between_models = {}
for i, (left, right) in enumerate((("source_400k", "critic_only"), ("source_400k", "joint"), ("critic_only", "joint"))):
    for j, method in enumerate(METHODS):
        policy_between_models[f"{right}_minus_{left}/{method}"] = policy_contrast(left, method, right, method, 8500 + i * 100 + j * 10)
source_k1 = policies["source_400k"]["method_results"]["stochastic_k1"]["episodes_data"]
frozen_k1 = policies["critic_only"]["method_results"]["stochastic_k1"]["episodes_data"]
k1_return_differences = np.asarray([b["return"] - a["return"] for a, b in zip(source_k1, frozen_k1)])

report = {
    "scope": "Matched 20k continuation from one 400k seed-1 checkpoint: action-critic-only versus joint training",
    "validation": {
        "source_checkpoint_sha256": expected_hashes["source_400k"],
        "final_checkpoint_sha256": expected_hashes,
        "shared_initial_replay_sha256": training["critic_only"]["initial_replay_sha256"],
        "extra_transitions_per_arm": 20000,
        "extra_raw_environment_steps_per_arm": 80000,
        "extra_critic_updates_per_arm": 50000,
        "critic_only_frozen_state_verified": training["critic_only"]["unchanged"],
        "states_per_model": 32,
        "candidate_rollouts_per_model": 512,
        "episodes_per_method_per_model": 100,
        "total_policy_episodes": 600,
        "fresh_critic_seeds": "env=16000..16031; candidate=29000..29031; followup=30000..30127",
        "fresh_policy_seeds": "env=17000..17099; policy=31000..31099",
        "source_vs_critic_only_k1_return_max_abs_difference": float(np.max(np.abs(k1_return_differences))),
        "source_vs_critic_only_k1_exact_return_episodes": int(np.isclose(k1_return_differences, 0, atol=1e-4).sum()),
    },
    "critic_per_model": critic_per_model,
    "critic_paired_changes": critic_changes,
    "policy_per_model": policy_per_model,
    "policy_k4_minus_k1": policy_k4_vs_k1,
    "policy_between_models": policy_between_models,
    "guardrails": [
        "One source training seed and two continuations; evaluation seeds are not independent training seeds.",
        "Critic-only freezes actor, noise critic and entropy optimizer state; only action critic and its target are trained.",
        "Both arms receive the same initial replay and matched post-load RNG seeds, but later joint data naturally diverges as its actor changes.",
        "Four paired follow-ups are Monte Carlo estimates, not exact expected Q values.",
        "Early termination is an environment proxy, not a video-annotated fall label.",
        "K=4 is an added inference-time intervention, not original DSRL deployment.",
    ],
}
(EVAL / "continuation_analysis_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (EVAL / "continuation_critic_states.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    keys = list(critic_values(critics["source_400k"]))
    writer.writerow(["model", "state_index", "env_seed", "candidate_policy_seed", "selected_index", "oracle_index", *keys])
    for model in MODELS:
        values = critic_values(critics[model])
        for index, row in enumerate(critics[model]["states_data"]):
            writer.writerow([model, index, row["env_seed"], row["candidate_policy_seed"], row["selected_index"], row["oracle_index"], *[values[key][index] for key in keys]])
with (EVAL / "continuation_policy_episodes.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["model", "method", "episode_index", "env_seed", "policy_seed", "return", "raw_steps", "early_termination"])
    for model in MODELS:
        for method in METHODS:
            for row in policies[model]["method_results"][method]["episodes_data"]:
                writer.writerow([model, method, row["episode_index"], row["env_seed"], row["policy_seed"], row["return"], row["raw_steps"], row["raw_steps"] < 1000])

plt.style.use("seaborn-v0_8-whitegrid")
x = np.arange(3)
fig, axes = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle("Does critic-only continuation improve value ranking?", fontsize=18, fontweight="bold", y=0.985)
panels = [
    ("mean_spearman", "A. Q ranking correlation", "Mean Spearman", None),
    ("pairwise_concordance_rate", "B. Pairwise ordering accuracy", "Accuracy", 0.5),
    ("top1_oracle_accuracy", "C. Top-1 oracle accuracy", "Accuracy", 0.25),
    ("mean_selection_lift", "D. Benefit over random candidate", "Return lift", 0.0),
]
for ax, (key, title, ylabel, reference) in zip(axes.flat, panels):
    values = [critic_per_model[model][key] for model in MODELS]
    bars = ax.bar(x, values, color=[COLORS[m] for m in MODELS], alpha=0.5, width=0.62)
    for bar, value in zip(bars, values):
        label = f"{value:.1%}" if "accuracy" in key or "rate" in key else f"{value:.3f}" if key == "mean_spearman" else f"{value:.2f}"
        ax.text(bar.get_x() + bar.get_width() / 2, value, label, ha="center", va="bottom" if value >= 0 else "top", fontweight="bold")
    if reference is not None:
        ax.axhline(reference, color="#111827", linestyle="--", linewidth=1.2)
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.22)
fig.text(0.5, 0.015, "32 untouched states × 4 candidates × 4 paired follow-ups per model. All models use identical audit seeds.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(EVAL / "continuation_critic_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(15, 9))
fig.suptitle("Fresh 100-episode walking confirmation after continuation", fontsize=18, fontweight="bold", y=0.985)
panels = [
    ("return_mean", "A. Mean episode return", "Return", False),
    ("early_termination_rate", "B. Early-termination rate", "Rate", True),
    ("worst_20pct_return_mean_cvar", "C. Worst-20% mean return", "Return", False),
    ("mean_action_selection_ms", "D. Action-selection time", "Milliseconds", False),
]
width = 0.36
for ax, (key, title, ylabel, percentage) in zip(axes.flat, panels):
    for j, method in enumerate(METHODS):
        values = [policy_per_model[model][method][key] for model in MODELS]
        bars = ax.bar(x + (j - 0.5) * width, values, width, alpha=0.42, label="K=1" if method == "stochastic_k1" else "K=4", color=["#9CA3AF", "#3B82F6"][j])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.1%}" if percentage else f"{value:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x, [LABELS[m] for m in MODELS])
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.22)
    ax.legend(fontsize=9)
    if percentage:
        ax.set_ylim(0, 0.75)
fig.text(0.5, 0.015, "100 untouched fixed seed pairs per model/method; 600 episodes total. Paired intervals are in the JSON report.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(EVAL / "continuation_policy_comparison.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(report, indent=2))
