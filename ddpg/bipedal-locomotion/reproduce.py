"""Audit the DDPG replay experiment offline. Only NumPy is required. Archives are read-only."""

import argparse
import hashlib
import json

import numpy as np

from stage_data import (
    ARMS,
    DATA,
    ROOT,
    STARTS,
    TRAIN_SEEDS,
    mean_batches,
    milestone_counts,
    rows,
    trace_actions,
)

METRICS = [
    "seconds",
    "meters",
    "transfers",
    "six_pct",
    "seven_pct",
    "pass_pct",
    "air_pct",
    "three_pct",
    "four_pct",
    "five_pct",
    "eight_pct",
    "five_seconds_pct",
]
FIELDS = [
    "seed",
    "steps",
    "seconds",
    "distance_m",
    "switches",
    "max_gap_s",
    "passed",
    "air_fraction",
    "max_air_s",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_audit():
    manifest = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in manifest:
        expected, filename = line.split("  ", 1)
        path = ROOT / filename
        require(
            path.is_file()
            and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"Unexpected file content: {filename}",
        )
    return len(manifest)


def episode_table(path, start):
    with path.open() as file:
        require(
            file.readline().strip().split(",") == FIELDS, f"Unexpected header: {path}"
        )
        v = np.loadtxt(file, delimiter=",", ndmin=2)
    require(v.shape == (200, 9) and np.isfinite(v).all(), f"Invalid episodes: {path}")
    np.testing.assert_array_equal(v[:, 0], np.arange(start, start + 200))
    np.testing.assert_allclose(v[:, 2], 0.015 * v[:, 1], rtol=0, atol=1e-10)
    require(
        (
            (v[:, 1] >= 1)
            & (v[:, 1] <= 1000)
            & (v[:, 4] >= 0)
            & (v[:, 7] >= 0)
            & (v[:, 7] <= 1)
        ).all(),
        f"Invalid counts or fractions: {path}",
    )
    require(np.all(v[:, [1, 4]] % 1 == 0), f"Nonintegral counts: {path}")
    # All archived episodes ended early. A new full-length recording needs its termination flag.
    require(
        np.all(v[:, 1] < 1000) and np.all(v[:, 6] == 0),
        f"Unexpected horizon or pass flag: {path}",
    )
    return v


def load(split):
    def read(name):
        return episode_table(DATA / split / (name + ".csv"), STARTS[split])

    return {
        arm: np.stack([read(arm + str(s)) for s in TRAIN_SEEDS]) for arm in ARMS
    } | {"E": read("E")[None]}


def features(v):
    n = v[..., 4]
    return np.stack(
        [
            v[..., 2],
            v[..., 3],
            n,
            100.0 * (n >= 6),
            100.0 * (n >= 7),
            100.0 * v[..., 6],
            100.0 * v[..., 7],
            100.0 * (n >= 3),
            100.0 * (n >= 4),
            100.0 * (n >= 5),
            100.0 * (n >= 8),
            100.0 * (v[..., 2] >= 5),
        ],
        -1,
    )


def paired(diff, indices):
    # The three paired training seeds share the same 200 reset seeds.
    # Average the three differences for each start before resampling starts.
    d = diff.mean(axis=0)
    lo, hi = np.percentile(d[indices].mean(axis=1), [2.5, 97.5])
    return [float(d.mean()), float(lo), float(hi)]


def summarize():
    stats = {}
    indices = np.random.default_rng(719).integers(0, 200, (10000, 200))
    references = rows(DATA / "results.csv")
    intervals = rows(DATA / "differences.csv")
    require(
        (len(references), len(intervals)) == (26, 48), "Incomplete reference tables"
    )
    for split in STARTS:
        table = load(split)
        tag = "tests" if split == "exploratory" else "confirm"
        res = stats[split] = {}
        for arm, raw in table.items():
            val = features(raw)
            means = val.mean((0, 1))
            sub = res[arm] = dict(zip(METRICS, means.tolist()))
            sub.update(
                episodes=int(raw[:, :, 4].size),
                milestones=milestone_counts(raw[:, :, 4].flat),
                six_count=int((raw[:, :, 4] >= 6).sum()),
                max_seconds=float(raw[:, :, 2].max()),
                max_transfers=int(raw[:, :, 4].max()),
            )
            ids = [str(s) for s in TRAIN_SEEDS] if arm != "E" else []
            for i, key in enumerate(ids + ["mean"]):
                (ref,) = [
                    r
                    for r in references
                    if (r["split"], r["group"], r["train_seed"]) == (tag, arm, key)
                ]
                np.testing.assert_allclose(
                    means if key == "mean" else val[i].mean(0),
                    [float(ref[m]) for m in METRICS],
                    rtol=0,
                    atol=5.1e-7,
                )
            if arm not in ("uniform", "E"):
                us = table["uniform"][:, :, 4] >= 6
                them = raw[:, :, 4] >= 6
                sub["six_paired"] = {
                    "both": int((us & them).sum()),
                    "uniform_only": int((us & ~them).sum()),
                    "other_only": int((~us & them).sum()),
                    "neither": int((~us & ~them).sum()),
                }
                delta = val - features(table["uniform"])
                sub["minus_uniform"] = {}
                for k, m in enumerate(METRICS):
                    values = paired(delta[:, :, k], indices)
                    (ref,) = [
                        r
                        for r in intervals
                        if (r["split"], r["group_minus_uniform"], r["metric"])
                        == (tag, arm, m)
                    ]
                    np.testing.assert_allclose(
                        values,
                        [float(ref[t]) for t in ("diff", "low95", "high95")],
                        rtol=0,
                        atol=5.1e-6,
                    )
                    sub["minus_uniform"][m] = values
    return stats


def audit_sampling():
    samples = rows(DATA / "sampling.csv")
    require(len(samples) == 9, "Missing sampling counts")
    result = {}
    for arm in ARMS:
        late = []
        for seed in TRAIN_SEEDS:
            (row,) = [
                r for r in samples if r["group"] == arm and int(r["seed"]) == seed
            ]
            drawn = [int(row["drawn_" + k]) for k in ["0_3", "4_5", "6_plus"]]
            stored = [int(row["stored_" + k]) for k in ["0_3", "4_5", "6_plus"]]
            require(
                sum(drawn) == 128 * 27500 and sum(stored) == 60000,
                "Invalid replay totals",
            )
            last = rows(DATA / "training" / f"{arm}{seed}.csv")[-1]
            require(int(last["step"]) == 60000, "Missing training endpoint")
            if arm != "uniform":
                q = [48, 48, 32] if arm == "stage" else [72, 36, 20]
                require(
                    drawn == [27500 * k for k in q] and int(last["fallbacks"]) == 0,
                    "Quota discrepancy",
                )
                require(
                    drawn == [int(last[f"drawn{i}"]) for i in range(3)],
                    "Training draws",
                )
                require(
                    stored == [int(last[f"stored{i}"]) for i in range(3)],
                    "Replay occupancy",
                )
            late.append(drawn[2] / sum(drawn))
        result[arm] = float(100 * np.mean(late))
    return result


def audit_examples():
    examples = load("confirm")
    for label in (*ARMS, "mild_max"):
        ref = (
            examples["mild"][0, 73] if label == "mild_max" else examples[label][1, 107]
        )
        trace = np.loadtxt(DATA / "traces" / f"{label}.csv", delimiter=",", skiprows=1)
        require(len(trace) == ref[1], f"Incorrect trace length: {label}")
        np.testing.assert_allclose(
            trace[-1, [0, 8, 7]], ref[[2, 3, 4]], rtol=0, atol=1e-8
        )
    actions = trace_actions()
    require(len(actions) == 378, "Incomplete teaching example")
    require(
        [sum(r["stage"] == k for r in actions) for k in range(3)] == [106, 57, 215],
        "Incorrect pre-action grouping",
    )
    require(
        (actions[162]["before"], actions[162]["after"], actions[163]["stage"])
        == (5, 6, 2),
        "The sixth transfer must be assigned to the middle stage",
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--json", action="store_true", help="Write all statistics to stdout as JSON"
    )
    args = ap.parse_args()
    n = file_audit()
    stats = summarize()
    sampling = audit_sampling()
    audit_examples()
    draws = mean_batches()
    for arm, avg in draws.items():
        np.testing.assert_allclose(100 * avg[2] / 128, sampling[arm])
    if args.json:
        print(
            json.dumps(
                {
                    "humanoid": stats,
                    "late_draw_pct": sampling,
                    "mean_draws_per_batch": draws,
                },
                indent=2,
                allow_nan=False,
            )
        )
        return
    print(f"{n} checked files. Humanoid | confirmation set")
    print("Model          n    Time (s)    Net x (m)   Transfers      >=6      Pass")
    for arm, x in stats["confirm"].items():
        print(
            f"{arm:10s} {x['episodes']:5d} {x['seconds']:11.3f} {x['meters']:12.3f} {x['transfers']:11.3f} {x['six_pct']:8.2f}% {x['pass_pct']:7.1f}%"
        )
    for arm in ("stage", "mild"):
        d, l, h = stats["confirm"][arm]["minus_uniform"]["transfers"]
        print(f"{arm} minus uniform, transfers {d:+.3f} (95% CI {l:+.3f} to {h:+.3f})")
    print(
        "Schedule        Mean draws per batch (early / middle / late)    Reached 4 / 6 / 7"
    )
    for arm in ARMS:
        amounts = " / ".join(f"{n:.2f}" for n in draws[arm])
        counts = " / ".join(
            str(n) for n in stats["confirm"][arm]["milestones"].values()
        )
        print(f"{arm:15s} {amounts:47s} {counts}")
    print("Checked 4,000 Humanoid episodes, 9 training runs and 4 foot-load traces.")


if __name__ == "__main__":
    main()
