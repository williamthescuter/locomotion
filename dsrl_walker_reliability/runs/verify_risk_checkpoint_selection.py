"""Independently verify selection and held-out metrics from all 3000 raw episodes."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "risk_checkpoint_selection_exploratory"
selection = json.loads((ROOT / "selection.json").read_text(encoding="utf-8"))
summary = json.loads((ROOT / "analysis/risk_checkpoint_selection_summary.json").read_text(encoding="utf-8"))
output = {"validation_episodes_verified": 0, "test_episodes_verified": 0, "seeds": {}, "file_sha256": {}}


def metrics(rows):
    returns = np.asarray([r["return"] for r in rows], dtype=float)
    early = np.asarray([r["raw_steps"] < 1000 for r in rows], dtype=float)
    return {
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "early_termination_rate": float(early.mean()),
        "worst_20pct_return_mean": float(np.sort(returns)[:40].mean()),
    }


return_changes = []
early_changes = []
tail_changes = []
for seed in (2, 3, 4):
    models = ["source_0", "online_40k", "online_80k"]
    validation_metrics = {}
    for model in models:
        path = ROOT / f"seed{seed}/validation/{model}_policy.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == selection[str(seed)]["candidates"][model]["checkpoint_sha256"]
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 200
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(103000+i, 104000+i) for i in range(200)]
        calculated = metrics(rows)
        reported = selection[str(seed)]["candidates"][model]
        for key, value in calculated.items():
            assert np.isclose(value, reported[key])
        validation_metrics[model] = calculated
        output["file_sha256"][f"seed{seed}_validation_{model}"] = hashlib.sha256(raw).hexdigest()
        output["validation_episodes_verified"] += 200
    source = validation_metrics["source_0"]
    eligible = []
    for index, model in enumerate(models):
        row = validation_metrics[model]
        if row["early_termination_rate"] <= source["early_termination_rate"] + 0.05 + 1e-12 and row["worst_20pct_return_mean"] >= source["worst_20pct_return_mean"] - 1e-12:
            eligible.append((row["return_mean"], -index, model))
    independently_selected = max(eligible)[2]
    assert independently_selected == selection[str(seed)]["selected_model"]

    test_metrics = {}
    test_rows = {}
    for model in ("source_0", "selected"):
        path = ROOT / f"seed{seed}/test/{model}_policy.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        assert data["training_seed"] == seed
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 200
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(113000+i, 114000+i) for i in range(200)]
        expected_hash = selection[str(seed)]["candidates"]["source_0" if model == "source_0" else independently_selected]["checkpoint_sha256"]
        assert data["checkpoint_sha256"] == expected_hash
        test_metrics[model] = metrics(rows)
        test_rows[model] = rows
        output["file_sha256"][f"seed{seed}_test_{model}"] = hashlib.sha256(raw).hexdigest()
        output["test_episodes_verified"] += 200
    source_rows = test_rows["source_0"]
    selected_rows = test_rows["selected"]
    return_delta = np.asarray([b["return"] - a["return"] for a, b in zip(source_rows, selected_rows)], dtype=float)
    early_delta = np.asarray([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(source_rows, selected_rows)], dtype=float)
    tail_change = test_metrics["selected"]["worst_20pct_return_mean"] - test_metrics["source_0"]["worst_20pct_return_mean"]
    reported_delta = summary["per_seed"][str(seed)]["selected_minus_source"]
    assert np.isclose(return_delta.mean(), reported_delta["return_mean_change"])
    assert np.isclose(early_delta.mean(), reported_delta["early_termination_rate_change"])
    assert np.isclose(tail_change, reported_delta["worst_20pct_return_mean_change"])
    for model in ("source_0", "selected"):
        for key, value in test_metrics[model].items():
            assert np.isclose(value, summary["per_seed"][str(seed)]["test_metrics"][model][key])
    return_changes.append(float(return_delta.mean()))
    early_changes.append(float(early_delta.mean()))
    tail_changes.append(float(tail_change))
    output["seeds"][str(seed)] = {
        "selected_model": independently_selected,
        "return_change": float(return_delta.mean()),
        "early_termination_rate_change": float(early_delta.mean()),
        "worst_20pct_return_change": float(tail_change),
        "useful_rule_recalculated": bool(return_delta.mean() > 0 and early_delta.mean() <= 0.05 + 1e-12 and tail_change >= -100 - 1e-12),
    }
assert output["validation_episodes_verified"] == 1800
assert output["test_episodes_verified"] == 1200
assert np.isclose(np.mean(return_changes), summary["selected_minus_source_return_cross_seed"]["mean"])
assert np.isclose(np.mean(early_changes), summary["selected_minus_source_early_termination_cross_seed"]["mean"])
assert np.isclose(np.mean(tail_changes), summary["selected_minus_source_worst_20pct_cross_seed"]["mean"])
output["cross_seed_recalculated"] = {
    "mean_return_change": float(np.mean(return_changes)),
    "mean_early_termination_rate_change": float(np.mean(early_changes)),
    "mean_worst_20pct_return_change": float(np.mean(tail_changes)),
    "all_selection_choices_and_summary_point_estimates_match": True,
}
path = ROOT / "analysis/independent_recalculation.json"
path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
print(json.dumps(output["cross_seed_recalculated"], indent=2))
print(json.dumps({seed: row for seed, row in output["seeds"].items()}, indent=2))
