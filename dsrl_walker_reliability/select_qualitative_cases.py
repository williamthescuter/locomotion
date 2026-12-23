from pathlib import Path
import json

root = Path(r"<workspace>/dsrl_walker_reliability/runs/actor_dose_multiseed")
candidates = []
for seed in (2, 3, 4):
    base = root / f"seed{seed}" / "evaluation"
    source = json.loads((base / "source_0_policy.json").read_text())["method_results"]["stochastic_k1"]["episodes_data"]
    actor = json.loads((base / "actor_200k_policy.json").read_text())["method_results"]["stochastic_k1"]["episodes_data"]
    for s, a in zip(source, actor):
        if s["raw_steps"] == 1000 and a["raw_steps"] < 1000:
            candidates.append((s["return"] - a["return"], seed, s["env_seed"], s["policy_seed"], s["return"], a["return"], a["raw_steps"]))
for row in sorted(candidates, reverse=True)[:12]:
    print(row)
