"""Select checkpoints using only the preregistered risk-validation split."""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent
ROOT = RUNS.parent
OUT = RUNS / "risk_checkpoint_selection_exploratory"
SEEDS = [2, 3, 4]
MODELS = ["source_0", "online_40k", "online_80k"]
protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_after_prior_online_results_and_before_any_selection_validation_or_test"
assert protocol["selection_validation"]["total_validation_episodes"] == 1800


def online_root(seed):
    return RUNS / ("online_continuation_pilot" if seed == 2 else "online_continuation_confirmation") / f"seed{seed}/training"


def metrics(rows):
    returns = np.asarray([row["return"] for row in rows], dtype=np.float64)
    early = np.asarray([row["raw_steps"] < 1000 for row in rows], dtype=np.float64)
    return {
        "return_mean": float(returns.mean()),
        "return_median": float(np.median(returns)),
        "early_termination_rate": float(early.mean()),
        "worst_20pct_return_mean": float(np.sort(returns)[:40].mean()),
    }


selection = {}
for seed in SEEDS:
    actor = json.loads((RUNS / f"actor_dose_multiseed/seed{seed}/training/actor_dose_manifest.json").read_text(encoding="utf-8"))
    online = json.loads((online_root(seed) / "online_continuation_manifest.json").read_text(encoding="utf-8"))
    expected_hashes = {
        "source_0": actor["source_checkpoint_sha256"],
        "online_40k": online["checkpoints"]["40000"]["sha256"],
        "online_80k": online["checkpoints"]["80000"]["sha256"],
    }
    candidates = {}
    for model in MODELS:
        path = OUT / f"seed{seed}/validation/{model}_policy.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == expected_hashes[model]
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 200
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [
            (103000 + i, 104000 + i) for i in range(200)
        ]
        candidates[model] = {**metrics(rows), "checkpoint_sha256": expected_hashes[model]}
    source = candidates["source_0"]
    eligible = []
    for index, model in enumerate(MODELS):
        candidate = candidates[model]
        early_ok = candidate["early_termination_rate"] <= source["early_termination_rate"] + 0.05 + 1e-12
        tail_ok = candidate["worst_20pct_return_mean"] >= source["worst_20pct_return_mean"] - 1e-12
        candidate["eligible"] = bool(early_ok and tail_ok)
        candidate["early_gate_passed"] = bool(early_ok)
        candidate["tail_gate_passed"] = bool(tail_ok)
        if candidate["eligible"]:
            eligible.append((candidate["return_mean"], -index, model))
    selected = max(eligible)[2]
    selection[str(seed)] = {
        "selected_model": selected,
        "selected_checkpoint_sha256": expected_hashes[selected],
        "candidates": candidates,
        "selection_uses_only": "environment seeds 103000..103199 and policy seeds 104000..104199",
    }

path = OUT / "selection.json"
path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
print(json.dumps({seed: row["selected_model"] for seed, row in selection.items()}, indent=2))
