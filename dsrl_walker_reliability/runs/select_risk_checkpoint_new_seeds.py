"""Apply the frozen risk selector to new-seed validation episodes only."""
import hashlib
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parent
OUT = RUNS / "risk_checkpoint_new_seed_confirmation"
protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
assert protocol["status"] == "fixed_before_any_new_seed_training_or_evaluation"
SEEDS = protocol["new_training_seeds"]
MODELS = protocol["frozen_selector"]["candidates_per_seed"]
assert SEEDS == [5, 6, 7]
assert protocol["frozen_selector"]["total_validation_episodes"] == 1800


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    seed_root = OUT / f"seed{seed}"
    run = Path((seed_root / "run_path.txt").read_text().strip())
    online = json.loads((seed_root / "online/online_continuation_manifest.json").read_text(encoding="utf-8"))
    expected_hashes = {
        "source_0": sha256(run / "checkpoint/final.zip"),
        "online_40k": online["checkpoints"]["40000"]["sha256"],
        "online_80k": online["checkpoints"]["80000"]["sha256"],
    }
    candidates = {}
    for model in MODELS:
        data = json.loads((seed_root / f"validation/{model}_policy.json").read_text(encoding="utf-8"))
        assert data["training_seed"] == seed
        assert data["checkpoint_sha256"] == expected_hashes[model]
        rows = data["method_results"]["stochastic_k1"]["episodes_data"]
        assert len(rows) == 200
        assert [(r["env_seed"], r["policy_seed"]) for r in rows] == [(123000+i, 124000+i) for i in range(200)]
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
        "selection_uses_only": "environment seeds 123000..123199 and policy seeds 124000..124199",
    }

path = OUT / "selection.json"
path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
print(json.dumps({seed: row["selected_model"] for seed, row in selection.items()}, indent=2))
