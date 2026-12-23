"""Analyze the preregistered independent-seed continuation confirmation.

The independent experimental unit is the training seed (2/3/4). Episode and
state bootstrap intervals quantify evaluation variability within a seed only.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "critic_continuation_multiseed"
OUT = ROOT / "analysis"
SEEDS = [2, 3, 4]
MODELS = ["source_400k", "critic_only", "joint"]
METHODS = ["stochastic_k1", "stochastic_k4"]
LABELS = {"source_400k": "Source", "critic_only": "Critic-only", "joint": "Joint"}
N_BOOTSTRAP = 10000
T975_DF2 = 4.302652729911275

protocol = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_before_training"
assert protocol["new_independent_training_seeds"] == SEEDS
assert protocol["continuation"]["checkpoint_used_for_evaluation"] == "Prespecified 20k final only; no intermediate checkpoint selection."


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def critic_values(data):
    rows = data["states_data"]
    return {
        "spearman": np.asarray([r["spearman_q_vs_actual"] for r in rows], dtype=np.float64),
        "top1_accuracy": np.asarray([r["selected_is_actual_best"] for r in rows], dtype=np.float64),
        "selection_lift": np.asarray([r["selection_lift_over_candidate_pool_mean"] for r in rows], dtype=np.float64),
        "pool_return": np.asarray([r["candidate_pool_mean_return"] for r in rows], dtype=np.float64),
        "oracle_return": np.asarray([r["oracle_actual_return"] for r in rows], dtype=np.float64),
        "q_score_spread": np.asarray([np.ptp(r["scores_min_q"]) for r in rows], dtype=np.float64),
        "twin_disagreement": np.asarray([np.mean(r["twin_disagreement_abs"]) for r in rows], dtype=np.float64),
    }


def critic_summary(data):
    rows = data["states_data"]
    values = critic_values(data)
    return {
        "mean_spearman": float(values["spearman"].mean()),
        "pairwise_concordance_rate": float(sum(r["pairwise_concordant"] for r in rows) / sum(r["pairwise_total"] for r in rows)),
        "top1_accuracy": float(values["top1_accuracy"].mean()),
        "mean_selection_lift": float(values["selection_lift"].mean()),
        "mean_candidate_pool_return": float(values["pool_return"].mean()),
        "mean_oracle_return": float(values["oracle_return"].mean()),
        "mean_q_score_spread": float(values["q_score_spread"].mean()),
        "mean_twin_disagreement": float(values["twin_disagreement"].mean()),
    }


def policy_summary(data, method):
    rows = data["method_results"][method]["episodes_data"]
    returns = np.asarray([r["return"] for r in rows], dtype=np.float64)
    early = np.asarray([r["raw_steps"] < 1000 for r in rows], dtype=np.float64)
    return {
        "episodes": len(rows),
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "early_termination_rate": float(early.mean()),
        "early_termination_episodes": int(early.sum()),
        "worst_20pct_return_mean": float(np.sort(returns)[:20].mean()),
    }


critics = {seed: {} for seed in SEEDS}
policies = {seed: {} for seed in SEEDS}
validation = {}
for seed in SEEDS:
    seed_root = ROOT / f"seed{seed}"
    validation[str(seed)] = load_json(seed_root / "seed_validation.json")
    training = load_json(seed_root / "continuation" / "training_validation.json")
    assert validation[str(seed)]["passed"] is True and validation[str(seed)]["seed"] == seed
    assert training["passed"] is True and training["seed"] == seed
    expected_hashes = {
        "source_400k": training["source_sha256"],
        "critic_only": training["final_sha256"]["critic_only"],
        "joint": training["final_sha256"]["joint"],
    }
    for model in MODELS:
        critics[seed][model] = load_json(seed_root / "evaluation" / f"{model}_critic_audit.json")
        policies[seed][model] = load_json(seed_root / "evaluation" / f"{model}_policy.json")
        c = critics[seed][model]
        p = policies[seed][model]
        assert c["training_seed"] == p["training_seed"] == seed
        assert c["checkpoint_sha256"] == p["checkpoint_sha256"] == expected_hashes[model]
        assert c["states_completed"] == 32 and c["candidate_k"] == 4 and c["followups_per_candidate"] == 4
        for i, row in enumerate(c["states_data"]):
            assert (row["env_seed"], row["candidate_policy_seed"]) == (32000 + i, 42000 + i)
            assert row["followup_policy_seeds"] == list(range(43000 + 4 * i, 43000 + 4 * i + 4))
        for method in METHODS:
            rows = p["method_results"][method]["episodes_data"]
            assert len(rows) == 100
            assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(33000 + i, 44000 + i) for i in range(100)]
    source_k1 = policies[seed]["source_400k"]["method_results"]["stochastic_k1"]["episodes_data"]
    frozen_k1 = policies[seed]["critic_only"]["method_results"]["stochastic_k1"]["episodes_data"]
    assert all(a["return"] == b["return"] and a["raw_steps"] == b["raw_steps"] for a, b in zip(source_k1, frozen_k1))
    for a, b in zip(critics[seed]["source_400k"]["states_data"], critics[seed]["critic_only"]["states_data"]):
        assert np.allclose(a["realized_discounted_returns"], b["realized_discounted_returns"], rtol=0, atol=1e-6)


def policy_contrast(seed, left_model, left_method, right_model, right_method, random_seed):
    left = policies[seed][left_model]["method_results"][left_method]["episodes_data"]
    right = policies[seed][right_model]["method_results"][right_method]["episodes_data"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(left, right)], dtype=np.float64)
    early_delta = np.asarray([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(left, right)], dtype=np.float64)
    return {
        "left": f"{left_model}/{left_method}",
        "right": f"{right_model}/{right_method}",
        "return_mean_change": float(return_delta.mean()),
        "return_change_evaluation_bootstrap_95pct_ci": bootstrap(return_delta, random_seed),
        "early_termination_rate_change": float(early_delta.mean()),
        "early_termination_change_evaluation_bootstrap_95pct_ci": bootstrap(early_delta, random_seed + 1),
        "return_improved_episodes": int((return_delta > 1e-4).sum()),
        "return_worsened_episodes": int((return_delta < -1e-4).sum()),
    }


def critic_contrast(seed, left, right, random_seed):
    left_values = critic_values(critics[seed][left])
    right_values = critic_values(critics[seed][right])
    result = {}
    for i, key in enumerate(left_values):
        delta = right_values[key] - left_values[key]
        result[key] = {
            "mean_change": float(delta.mean()),
            "evaluation_bootstrap_95pct_ci": bootstrap(delta, random_seed + i),
        }
    left_rows = critics[seed][left]["states_data"]
    right_rows = critics[seed][right]["states_data"]
    result["pairwise_concordance_rate"] = {
        "mean_change": critic_summary(critics[seed][right])["pairwise_concordance_rate"] - critic_summary(critics[seed][left])["pairwise_concordance_rate"],
        "evaluation_bootstrap_95pct_ci": None,
    }
    return result


per_seed = {}
for seed_index, seed in enumerate(SEEDS):
    per_seed[str(seed)] = {
        "critic_per_model": {model: critic_summary(critics[seed][model]) for model in MODELS},
        "policy_per_model": {
            model: {method: policy_summary(policies[seed][model], method) for method in METHODS}
            for model in MODELS
        },
        "policy_contrasts": {
            "primary_critic_only_k4_minus_source_k4": policy_contrast(seed, "source_400k", "stochastic_k4", "critic_only", "stochastic_k4", 51000 + seed_index * 100),
            "joint_k1_minus_source_k1": policy_contrast(seed, "source_400k", "stochastic_k1", "joint", "stochastic_k1", 51100 + seed_index * 100),
            "joint_k4_minus_source_k4": policy_contrast(seed, "source_400k", "stochastic_k4", "joint", "stochastic_k4", 51200 + seed_index * 100),
            "joint_k4_minus_critic_only_k4": policy_contrast(seed, "critic_only", "stochastic_k4", "joint", "stochastic_k4", 51300 + seed_index * 100),
        },
        "critic_only_minus_source": critic_contrast(seed, "source_400k", "critic_only", 52000 + seed_index * 100),
    }


def cross_seed(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=1))
    half_width = T975_DF2 * std / math.sqrt(len(values))
    return {
        "training_seeds": SEEDS,
        "per_seed": [float(x) for x in values],
        "mean": mean,
        "min": float(values.min()),
        "max": float(values.max()),
        "sample_std": std,
        "descriptive_student_t_95pct_ci_df2": [mean - half_width, mean + half_width],
        "positive_seeds": int((values > 0).sum()),
        "negative_seeds": int((values < 0).sum()),
        "zero_seeds": int((values == 0).sum()),
    }


primary = [per_seed[str(s)]["policy_contrasts"]["primary_critic_only_k4_minus_source_k4"]["return_mean_change"] for s in SEEDS]
primary_early = [per_seed[str(s)]["policy_contrasts"]["primary_critic_only_k4_minus_source_k4"]["early_termination_rate_change"] for s in SEEDS]
joint_k1 = [per_seed[str(s)]["policy_contrasts"]["joint_k1_minus_source_k1"]["return_mean_change"] for s in SEEDS]
spearman = [per_seed[str(s)]["critic_only_minus_source"]["spearman"]["mean_change"] for s in SEEDS]
cross_seed_summary = {
    "primary_critic_only_k4_minus_source_k4_return": cross_seed(primary),
    "primary_critic_only_k4_minus_source_k4_early_termination_rate": cross_seed(primary_early),
    "joint_k1_minus_source_k1_return": cross_seed(joint_k1),
    "critic_only_minus_source_spearman": cross_seed(spearman),
}
OUT.mkdir(parents=True, exist_ok=False)
report = {
    "scope": "Preregistered three-new-independent-training-seed confirmation; seed 1 excluded as pilot",
    "protocol_version": protocol["protocol_version"],
    "experimental_unit": "Training seed",
    "validation": validation,
    "total_new_policy_episodes": 1800,
    "total_new_critic_candidate_rollouts": 4608,
    "per_seed": per_seed,
    "cross_seed": cross_seed_summary,
    "interpretation_guardrails": [
        "Three training seeds remain a small replication sample.",
        "Episode/state bootstrap intervals do not capture training-seed variability.",
        "The cross-seed Student-t interval is descriptive with only df=2.",
        "No intermediate checkpoint selection is permitted.",
        "Early termination is an environment proxy, not annotated falls.",
        "K=4 is an added inference-time intervention, not original DSRL deployment.",
    ],
}
(OUT / "multiseed_confirmation_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

with (OUT / "multiseed_policy_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "model", "method", "return_mean", "return_median", "early_termination_rate", "worst_20pct_return_mean"])
    for seed in SEEDS:
        for model in MODELS:
            for method in METHODS:
                row = per_seed[str(seed)]["policy_per_model"][model][method]
                writer.writerow([seed, model, method, row["return_mean"], row["return_median"], row["early_termination_rate"], row["worst_20pct_return_mean"]])
with (OUT / "multiseed_primary_contrasts.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["training_seed", "return_change", "return_eval_ci_low", "return_eval_ci_high", "early_termination_change", "early_eval_ci_low", "early_eval_ci_high", "spearman_change", "joint_k1_return_change"])
    for seed in SEEDS:
        row = per_seed[str(seed)]["policy_contrasts"]["primary_critic_only_k4_minus_source_k4"]
        joint = per_seed[str(seed)]["policy_contrasts"]["joint_k1_minus_source_k1"]
        writer.writerow([seed, row["return_mean_change"], *row["return_change_evaluation_bootstrap_95pct_ci"], row["early_termination_rate_change"], *row["early_termination_change_evaluation_bootstrap_95pct_ci"], per_seed[str(seed)]["critic_only_minus_source"]["spearman"]["mean_change"], joint["return_mean_change"]])

plt.style.use("seaborn-v0_8-whitegrid")
x = np.arange(3)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Independent-seed replication: critic-only K4 minus source K4", fontsize=18, fontweight="bold", y=0.98)
for ax, values, key, title, ylabel, scale in (
    (axes[0], primary, "return_change_evaluation_bootstrap_95pct_ci", "A. Mean return change", "Return difference", 1.0),
    (axes[1], primary_early, "early_termination_change_evaluation_bootstrap_95pct_ci", "B. Early-termination rate change", "Percentage-point difference", 100.0),
):
    means = np.asarray(values) * scale
    lows = []
    highs = []
    for seed in SEEDS:
        interval = per_seed[str(seed)]["policy_contrasts"]["primary_critic_only_k4_minus_source_k4"][key]
        lows.append(interval[0] * scale)
        highs.append(interval[1] * scale)
    errors = np.vstack([means - np.asarray(lows), np.asarray(highs) - means])
    bars = ax.bar(x, means, yerr=errors, capsize=6, color=["#D97706", "#2563EB", "#059669"], alpha=0.5, width=0.62)
    ax.axhline(0, color="#111827", linestyle="--", linewidth=1.2)
    for bar, value in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:+.1f}", ha="center", va="bottom" if value >= 0 else "top", fontweight="bold")
    ax.set_xticks(x, [f"Seed {s}" for s in SEEDS])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.25)
fig.text(0.5, 0.015, "Bars use training seed as the unit. Error bars describe paired evaluation variability within each seed, not cross-seed significance.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(OUT / "multiseed_primary_replication.png", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle("Independent-seed critic ranking after critic-only continuation", fontsize=18, fontweight="bold", y=0.98)
for ax, key, title, ylabel, reference in (
    (axes[0], "mean_spearman", "A. Spearman ranking correlation", "Mean Spearman", 0.0),
    (axes[1], "pairwise_concordance_rate", "B. Pairwise ordering accuracy", "Accuracy", 0.5),
):
    width = 0.34
    for j, model in enumerate(("source_400k", "critic_only")):
        values = [per_seed[str(s)]["critic_per_model"][model][key] for s in SEEDS]
        bars = ax.bar(x + (j - 0.5) * width, values, width, alpha=0.5, label=LABELS[model], color=["#6B7280", "#D97706"][j])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}", ha="center", va="bottom" if value >= 0 else "top", fontsize=9, fontweight="bold")
    ax.axhline(reference, color="#111827", linestyle="--", linewidth=1.2)
    ax.set_xticks(x, [f"Seed {s}" for s in SEEDS])
    ax.set_title(title, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend()
    ax.margins(y=0.25)
fig.text(0.5, 0.015, "Same 32 states and candidate seeds per seed/model. Source and critic-only candidate outcomes match exactly.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.06, 1, 0.92])
fig.savefig(OUT / "multiseed_critic_ranking.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps({"cross_seed": cross_seed_summary, "output": str(OUT)}, indent=2))
