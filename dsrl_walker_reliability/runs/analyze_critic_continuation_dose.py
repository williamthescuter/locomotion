"""Analyze same-seed dose diagnostics for the critic-only continuation.

The 0/20k points reuse the formal evaluation. The 5k/10k/15k points are
checkpoint diagnostics, not independent model-selection confirmation.
"""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS / "critic_continuation_20k"
FORMAL = ROOT / "evaluation"
DIAGNOSTIC = ROOT / "checkpoint_evaluation"
OUT = ROOT / "dose_analysis"
N_BOOTSTRAP = 10000
POINTS = [0, 5000, 10000, 15000, 20000]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def point_paths(steps):
    if steps == 0:
        return FORMAL / "source_400k_critic_audit.json", FORMAL / "source_400k_policy.json"
    if steps == 20000:
        return FORMAL / "critic_only_critic_audit.json", FORMAL / "critic_only_policy.json"
    name = f"critic_only_{steps}"
    return DIAGNOSTIC / f"{name}_critic_audit.json", DIAGNOSTIC / f"{name}_policy.json"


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
        "early_termination_rate": float(early.mean()),
        "early_termination_episodes": int(early.sum()),
        "worst_20pct_return_mean": float(np.sort(returns)[:20].mean()),
    }


def bootstrap(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(N_BOOTSTRAP, len(values)))
    means = values[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


critics = {}
policies = {}
for steps in POINTS:
    critic_path, policy_path = point_paths(steps)
    critics[steps] = read_json(critic_path)
    policies[steps] = read_json(policy_path)
    assert critics[steps]["states_completed"] == 32
    assert critics[steps]["candidate_k"] == 4
    assert critics[steps]["followups_per_candidate"] == 4
    assert policies[steps]["episodes_per_method"] == 100
    for index, row in enumerate(critics[steps]["states_data"]):
        assert (row["env_seed"], row["candidate_policy_seed"]) == (16000 + index, 29000 + index)
        assert row["followup_policy_seeds"] == list(range(30000 + 4 * index, 30000 + 4 * index + 4))
    for method in ("stochastic_k1", "stochastic_k4"):
        rows = policies[steps]["method_results"][method]["episodes_data"]
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(17000 + i, 31000 + i) for i in range(100)]

# A frozen actor must produce exactly the same candidate outcomes and K=1 walks.
source_returns = np.asarray(critics[0]["states_data"][0]["realized_discounted_returns"])
for steps in POINTS[1:]:
    for index, (source, current) in enumerate(zip(critics[0]["states_data"], critics[steps]["states_data"])):
        assert source["env_seed"] == current["env_seed"]
        assert np.allclose(source["realized_discounted_returns"], current["realized_discounted_returns"], rtol=0, atol=1e-6)
        assert np.allclose(source["realized_raw_lengths"], current["realized_raw_lengths"], rtol=0, atol=0)
    source_k1 = policies[0]["method_results"]["stochastic_k1"]["episodes_data"]
    current_k1 = policies[steps]["method_results"]["stochastic_k1"]["episodes_data"]
    assert all(a["return"] == b["return"] and a["raw_steps"] == b["raw_steps"] for a, b in zip(source_k1, current_k1))

per_checkpoint = {}
paired_vs_source = {}
for steps in POINTS:
    k1 = policy_summary(policies[steps], "stochastic_k1")
    k4 = policy_summary(policies[steps], "stochastic_k4")
    per_checkpoint[str(steps)] = {
        "checkpoint_sha256": critics[steps]["checkpoint_sha256"],
        "critic": critic_summary(critics[steps]),
        "policy_k1": k1,
        "policy_k4": k4,
        "k4_minus_k1_return": k4["return_mean"] - k1["return_mean"],
        "k4_minus_k1_early_termination_rate": k4["early_termination_rate"] - k1["early_termination_rate"],
    }
    if steps == 0:
        continue
    critic_delta = {}
    source_values = critic_values(critics[0])
    current_values = critic_values(critics[steps])
    for i, key in enumerate(source_values):
        delta = current_values[key] - source_values[key]
        critic_delta[key] = {
            "mean_change": float(delta.mean()),
            "paired_state_bootstrap_95pct_ci": bootstrap(delta, 9100 + steps + i),
        }
    source_k4 = policies[0]["method_results"]["stochastic_k4"]["episodes_data"]
    current_k4 = policies[steps]["method_results"]["stochastic_k4"]["episodes_data"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(source_k4, current_k4)])
    early_delta = np.asarray([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(source_k4, current_k4)], dtype=np.float64)
    paired_vs_source[str(steps)] = {
        "critic": critic_delta,
        "k4_return_change": float(return_delta.mean()),
        "k4_return_change_bootstrap_95pct_ci": bootstrap(return_delta, 10100 + steps),
        "k4_early_termination_rate_change": float(early_delta.mean()),
        "k4_early_termination_change_bootstrap_95pct_ci": bootstrap(early_delta, 11100 + steps),
    }

OUT.mkdir(parents=True, exist_ok=False)
report = {
    "scope": "Same-seed critic-only continuation dose diagnostics at 0/5k/10k/15k/20k extra transitions",
    "interpretation_guardrail": "Diagnostic trends only. Do not select a best checkpoint here and claim independent confirmation; use fresh seeds for that. One source training seed and one continuation run.",
    "extra_transitions": POINTS,
    "extra_critic_updates": {str(s): int(s * 2.5) for s in POINTS},
    "evaluation_seeds": {
        "critic": "env=16000..16031; candidate=29000..29031; followup=30000..30127",
        "policy": "env=17000..17099; policy=31000..31099",
    },
    "per_checkpoint": per_checkpoint,
    "paired_vs_source": paired_vs_source,
}
(OUT / "critic_only_dose_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
with (OUT / "critic_only_dose_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["extra_transitions", "extra_critic_updates", "spearman", "pairwise_accuracy", "top1_accuracy", "selection_lift", "q_score_spread", "twin_disagreement", "k4_return", "k4_early_termination_rate", "k4_worst20_return", "k4_minus_k1_return"])
    for steps in POINTS:
        row = per_checkpoint[str(steps)]
        c = row["critic"]
        writer.writerow([steps, int(steps * 2.5), c["mean_spearman"], c["pairwise_concordance_rate"], c["top1_accuracy"], c["mean_selection_lift"], c["mean_q_score_spread"], c["mean_twin_disagreement"], row["policy_k4"]["return_mean"], row["policy_k4"]["early_termination_rate"], row["policy_k4"]["worst_20pct_return_mean"], row["k4_minus_k1_return"]])

plt.style.use("seaborn-v0_8-whitegrid")
x = np.asarray(POINTS) / 1000
color = "#D97706"
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Critic-only continuation: value diagnostics by training dose", fontsize=18, fontweight="bold", y=0.985)
panels = [
    ("mean_spearman", "A. Q ranking correlation", "Mean Spearman", 0.0, False),
    ("pairwise_concordance_rate", "B. Pairwise ordering accuracy", "Accuracy", 0.5, True),
    ("mean_q_score_spread", "C. Q score spread", "Q units", None, False),
    ("mean_twin_disagreement", "D. Twin-critic disagreement", "Q units", None, False),
]
for ax, (key, title, ylabel, reference, percent) in zip(axes.flat, panels):
    values = [per_checkpoint[str(s)]["critic"][key] for s in POINTS]
    ax.plot(x, values, marker="o", linewidth=2.2, color=color)
    for xx, value in zip(x, values):
        ax.annotate(f"{value:.1%}" if percent else f"{value:.2f}", (xx, value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    if reference is not None:
        ax.axhline(reference, linestyle="--", color="#4B5563", linewidth=1.2)
    ax.set(title=title, xlabel="Extra transitions (thousands)", ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.2)
fig.text(0.5, 0.015, "Same 32 states and rollout seeds at every point. Diagnostic trend only; not independent checkpoint selection.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(OUT / "critic_only_value_trend.png", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Critic-only continuation: K=4 walking diagnostics by training dose", fontsize=18, fontweight="bold", y=0.985)
panels = [
    ("return_mean", "A. Mean episode return", "Return", False),
    ("early_termination_rate", "B. Early-termination rate", "Rate", True),
    ("worst_20pct_return_mean", "C. Worst-20% mean return", "Return", False),
]
for ax, (key, title, ylabel, percent) in zip(axes.flat[:3], panels):
    values = [per_checkpoint[str(s)]["policy_k4"][key] for s in POINTS]
    ax.plot(x, values, marker="o", linewidth=2.2, color="#2563EB", label="K=4")
    if key == "return_mean":
        k1 = [per_checkpoint[str(s)]["policy_k1"][key] for s in POINTS]
        ax.plot(x, k1, linestyle="--", linewidth=1.5, color="#6B7280", label="K=1 (frozen actor)")
        ax.legend()
    for xx, value in zip(x, values):
        ax.annotate(f"{value:.0%}" if percent else f"{value:.1f}", (xx, value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
    ax.set(title=title, xlabel="Extra transitions (thousands)", ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(y=0.2)
ax = axes.flat[3]
values = [per_checkpoint[str(s)]["k4_minus_k1_return"] for s in POINTS]
ax.plot(x, values, marker="o", linewidth=2.2, color="#7C3AED")
ax.axhline(0, linestyle="--", color="#4B5563", linewidth=1.2)
for xx, value in zip(x, values):
    ax.annotate(f"{value:+.1f}", (xx, value), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")
ax.set(title="D. K=4 benefit over K=1", xlabel="Extra transitions (thousands)", ylabel="Return difference")
ax.spines[["top", "right"]].set_visible(False)
ax.margins(y=0.2)
fig.text(0.5, 0.015, "Same 100 episode seed pairs per point. Early termination is an environment proxy, not annotated falls.", ha="center", fontsize=10, color="#4B5563")
fig.tight_layout(rect=[0, 0.045, 1, 0.95])
fig.savefig(OUT / "critic_only_policy_trend.png", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(report, indent=2))
