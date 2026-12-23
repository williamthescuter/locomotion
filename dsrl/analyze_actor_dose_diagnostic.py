"""Analyze the preregistered actor-dose diagnostic without changing raw results."""
import argparse
import json
from pathlib import Path

import numpy as np

MODELS = ("source_0", "actor_50k", "actor_200k")
SEEDS = (2, 3, 4)
SUMMARY_METRICS = (
    "mean_q_score",
    "mean_actual_discounted_return",
    "mean_absolute_q_minus_actual",
    "pooled_pearson_q_vs_actual",
    "mean_spearman_per_state",
    "pairwise_concordance_rate",
    "top1_oracle_accuracy",
    "mean_top1_regret",
)


def mean(values):
    return float(np.mean(values)) if values else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(args.input)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Refusing to reuse analysis directory: {output}")
    output.mkdir(parents=True)

    data = {}
    for seed in SEEDS:
        validation = json.loads((root / f"seed{seed}" / "validation.json").read_text())
        assert validation["passed"] is True
        for model in MODELS:
            path = root / f"seed{seed}" / f"{model}.json"
            d = json.loads(path.read_text())
            assert d["states_completed"] == 32
            data[seed, model] = d

    rows = []
    for seed in SEEDS:
        for model in MODELS:
            row = {"seed": seed, "model": model}
            row.update({key: data[seed, model]["summary"][key] for key in SUMMARY_METRICS})
            rows.append(row)

    aggregate = {}
    for model in MODELS:
        model_rows = [row for row in rows if row["model"] == model]
        aggregate[model] = {
            key: {
                "mean_across_three_seeds": mean([row[key] for row in model_rows]),
                "values_seed_2_3_4": [row[key] for row in model_rows],
            }
            for key in SUMMARY_METRICS
        }

    drift = {}
    for target in ("actor_50k", "actor_200k"):
        target_result = {}
        for seed in SEEDS:
            source_states = data[seed, "source_0"]["states_data"]
            target_states = data[seed, target]["states_data"]
            rms_values = []
            relative_values = []
            for source_row, target_row in zip(source_states, target_states):
                assert source_row["env_seed"] == target_row["env_seed"]
                assert source_row["candidate_policy_seed"] == target_row["candidate_policy_seed"]
                source_actions = np.asarray(source_row["candidate_action_chunks"], dtype=np.float64)
                target_actions = np.asarray(target_row["candidate_action_chunks"], dtype=np.float64)
                assert source_actions.shape == target_actions.shape
                assert source_actions.ndim >= 2 and source_actions.shape[0] == 4
                # Saved candidates may be flattened to (candidate, action_dim) or
                # retain (candidate, chunk_step, action_dim). Reduce every action
                # dimension while preserving one RMS value per candidate.
                source_flat = source_actions.reshape(source_actions.shape[0], -1)
                target_flat = target_actions.reshape(target_actions.shape[0], -1)
                rms = np.sqrt(np.mean((target_flat - source_flat) ** 2, axis=1))
                source_rms = np.sqrt(np.mean(source_flat ** 2, axis=1))
                rms_values.extend(rms.tolist())
                relative_values.extend((rms / np.maximum(source_rms, 1e-12)).tolist())
            target_result[str(seed)] = {
                "paired_action_rms_drift_mean": mean(rms_values),
                "paired_action_rms_drift_median": float(np.median(rms_values)),
                "paired_action_relative_rms_drift_mean": mean(relative_values),
                "paired_candidates": len(rms_values),
            }
        target_result["mean_of_seed_means"] = mean([
            target_result[str(seed)]["paired_action_rms_drift_mean"] for seed in SEEDS
        ])
        drift[f"{target}_minus_source_0"] = target_result

    result = {
        "protocol_id": "actor_dose_diagnostic_v1",
        "scope": "Descriptive three-seed diagnostic; no claim of population-level statistical significance.",
        "seeds": list(SEEDS),
        "states_per_model": 32,
        "candidate_rollouts_per_model": 512,
        "candidate_rollouts_total": 4608,
        "per_seed_metrics": rows,
        "aggregate_metrics": aggregate,
        "paired_action_drift": drift,
        "interpretation_limit": "Initial-state candidate audits do not establish exact full-trajectory Q calibration and do not by themselves prove a unique causal mechanism.",
    }
    (output / "actor_dose_diagnostic_analysis.json").write_text(json.dumps(result, indent=2) + "\n")

    lines = [
        "# Actor-dose diagnostic results",
        "",
        "No new training was performed. Each model used 32 fresh states, four candidates, and four follow-ups (512 candidate rollouts per model; 4,608 overall).",
        "",
        "| Model | Q score | Realized return | Mean absolute Q error | Pearson | Spearman | Pairwise | Top-1 | Mean regret |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model in MODELS:
        a = aggregate[model]
        values = [a[key]["mean_across_three_seeds"] for key in SUMMARY_METRICS]
        lines.append(f"| {model} | " + " | ".join(f"{v:.4f}" for v in values) + " |")
    lines.extend(["", "## Paired action drift from source", ""])
    for comparison, d in drift.items():
        lines.append(f"- {comparison}: mean RMS drift = {d['mean_of_seed_means']:.6f}; per-seed means = " + ", ".join(f"{d[str(s)]['paired_action_rms_drift_mean']:.6f}" for s in SEEDS))
    lines.extend([
        "",
        "These are descriptive diagnostics on shortened-training Walker2D checkpoints. They do not establish exact full-trajectory Q calibration or prove a unique causal mechanism.",
        "",
    ])
    (output / "Actor_Dose_Diagnostic_Results.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"output": str(output), "models": 9, "candidate_rollouts": 4608}, indent=2))


if __name__ == "__main__":
    main()
