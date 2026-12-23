"""Independently recalculate online-continuation results from downloaded episode records."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "online_continuation_confirmation"
summary = json.loads((ROOT / "analysis/online_continuation_confirmation_summary.json").read_text(encoding="utf-8"))
output = {"seeds": {}, "checks": {}}
changes = []
early_changes = []
for seed in (2, 3, 4):
    validation = json.loads((ROOT / f"seed{seed}/validation.json").read_text(encoding="utf-8"))
    assert validation["passed"] is True
    assert validation["training_seed"] == seed
    assert validation["new_environment_transitions"] == 80000
    assert validation["actor_updates_added"] == 200000
    assert validation["noise_critic_updates_added"] == 100000
    records = {}
    for model in ("source_0", "online_80k"):
        path = ROOT / f"seed{seed}/evaluation/{model}_policy.json"
        raw = path.read_bytes()
        data = json.loads(raw)
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == validation["checkpoint_sha256"][model]
        episodes = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(episodes) == 100
        assert [(r["env_seed"], r["policy_seed"]) for r in episodes] == [(93000+i, 94000+i) for i in range(100)]
        records[model] = episodes
        output["checks"][f"seed{seed}_{model}_evaluation_json_sha256"] = hashlib.sha256(raw).hexdigest()
    source = records["source_0"]
    online = records["online_80k"]
    source_returns = np.array([r["return"] for r in source], dtype=float)
    online_returns = np.array([r["return"] for r in online], dtype=float)
    delta = online_returns - source_returns
    early_delta = np.array([(b["raw_steps"] < 1000) - (a["raw_steps"] < 1000) for a, b in zip(source, online)], dtype=float)
    source_early = np.array([r["raw_steps"] < 1000 for r in source], dtype=float)
    online_early = np.array([r["raw_steps"] < 1000 for r in online], dtype=float)
    reported = summary["per_seed"][str(seed)]
    assert np.isclose(delta.mean(), reported["online_minus_source"]["return_mean_change"])
    assert np.isclose(source_returns.mean(), reported["policy_metrics"]["source_0"]["return_mean"])
    assert np.isclose(online_returns.mean(), reported["policy_metrics"]["online_80k"]["return_mean"])
    assert np.isclose(early_delta.mean(), reported["online_minus_source"]["early_termination_rate_change"])
    changes.append(float(delta.mean()))
    early_changes.append(float(early_delta.mean()))
    output["seeds"][str(seed)] = {
        "source_return_mean": float(source_returns.mean()),
        "online_return_mean": float(online_returns.mean()),
        "paired_return_change": float(delta.mean()),
        "source_return_median": float(np.median(source_returns)),
        "online_return_median": float(np.median(online_returns)),
        "paired_median_change": float(np.median(online_returns) - np.median(source_returns)),
        "source_early_termination_rate": float(source_early.mean()),
        "online_early_termination_rate": float(online_early.mean()),
        "early_termination_rate_change": float(early_delta.mean()),
        "source_worst_20pct_return_mean": float(np.sort(source_returns)[:20].mean()),
        "online_worst_20pct_return_mean": float(np.sort(online_returns)[:20].mean()),
        "worst_20pct_return_mean_change": float(np.sort(online_returns)[:20].mean() - np.sort(source_returns)[:20].mean()),
        "improved_paired_episodes": int((delta > 1e-4).sum()),
        "worsened_paired_episodes": int((delta < -1e-4).sum()),
        "largest_paired_return_decrease": float(delta.min()),
        "largest_paired_return_increase": float(delta.max()),
        "episodes_verified": 200,
    }
assert np.isclose(np.mean(changes), summary["online_minus_source_return_cross_seed"]["mean"])
assert np.isclose(np.mean(early_changes), summary["online_minus_source_early_termination_cross_seed"]["mean"])
output["cross_seed_recalculated"] = {
    "mean_return_change": float(np.mean(changes)),
    "mean_early_termination_rate_change": float(np.mean(early_changes)),
    "positive_return_change_seeds": int(sum(x > 0 for x in changes)),
    "total_episodes_verified": 600,
    "all_summary_point_estimates_match": True,
}
path = ROOT / "analysis/independent_recalculation.json"
path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
print(json.dumps(output["cross_seed_recalculated"], indent=2))
print(path)
