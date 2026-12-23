import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
old_1 = json.loads((root / "corrected_replay_old_1.json").read_text(encoding="utf-8"))
old_2 = json.loads((root / "corrected_replay_old_2.json").read_text(encoding="utf-8"))
new = json.loads((root / "corrected_replay_new.json").read_text(encoding="utf-8"))

returns = np.array([
    old_1["episodes_data"][0]["return"],
    old_2["episodes_data"][0]["return"],
    new["method_results"]["stochastic_k1"]["episodes_data"][0]["return"],
])
lengths = np.array([
    old_1["episodes_data"][0]["raw_steps"],
    old_2["episodes_data"][0]["raw_steps"],
    new["method_results"]["stochastic_k1"]["episodes_data"][0]["raw_steps"],
])
print("returns=", returns.tolist())
print("raw_steps=", lengths.tolist())
print("return_max_abs_difference=", float(np.max(returns) - np.min(returns)))
assert np.allclose(returns, returns[0], rtol=0, atol=1e-4)
assert np.array_equal(lengths, np.full_like(lengths, lengths[0]))
print("CROSS-SCRIPT FIXED-SEED REPLAY PASSED")
