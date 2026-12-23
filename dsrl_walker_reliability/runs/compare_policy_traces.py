from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
names = ["fixedtrace_cuda_0_1", "fixedtrace_cuda_0_2", "fixedtrace_cpu_1", "fixedtrace_cpu_2"]
traces = {name: np.load(root / f"{name}.npz") for name in names}


def compare(left, right):
    a = traces[left]
    b = traces[right]
    print(f"\n{left} vs {right}")
    for key in ["observations", "actions", "rewards"]:
        x = a[key]
        y = b[key]
        print(
            key,
            "shape=", x.shape,
            "equal=", np.array_equal(x, y),
            "max_abs_diff=", float(np.max(np.abs(x - y))),
        )
    print("first_observation_equal=", np.array_equal(a["observations"][0], b["observations"][0]))
    print("first_observation_max_abs_diff=", float(np.max(np.abs(a["observations"][0] - b["observations"][0]))))
    print("first_action_max_abs_diff=", float(np.max(np.abs(a["actions"][0] - b["actions"][0]))))
    print("per_action_max_abs_diff=", np.max(np.abs(a["actions"] - b["actions"]), axis=1).tolist())


compare("fixedtrace_cuda_0_1", "fixedtrace_cuda_0_2")
compare("fixedtrace_cpu_1", "fixedtrace_cpu_2")
compare("fixedtrace_cuda_0_1", "fixedtrace_cpu_1")
