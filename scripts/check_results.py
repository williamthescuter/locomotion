"""Check the poster's recorded results offline with Python 3.10+.

This reads previously exported data. It never loads a checkpoint, trains a
model, chooses a threshold, or writes into the repository.
"""
import csv
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check(label, observed, expected):
    if observed != expected:
        raise ValueError(f"{label} expected {expected!r}, got {observed!r}")


def ddpg():
    starts = None
    for name, expected in [
        ("uniform", (256, 76, 3.347, 0)),
        ("stage", (217, 29, 3.122, 0)),
        ("mild", (256, 58, 3.336, 0)),
    ]:
        records = []
        for seed in (104, 105, 106):
            group = rows(f"ddpg/bipedal-locomotion/data/confirm/{name}{seed}.csv")
            ids = {float(r["seed"]) for r in group}
            check(name, (len(group), len(ids)), (200, 200))
            if starts is None:
                starts = ids
            check(f"{name} matched starts", ids == starts, True)
            records.extend(group)
        times = [float(r["seconds"]) for r in records]
        counts = [sum(float(r["switches"]) >= k for r in records) for k in (6, 7)]
        result = (*counts, round(mean(times), 3), sum(t >= 15 for t in times))
        check(name, result, expected)
        print(f"DDPG {name:7}  >=6 transfers {counts[0]}/600, >=7 {counts[1]}/600, "
              f"mean {mean(times):.3f} s, reached 15 s {result[-1]}/600")


def walker():
    records = rows("dp-dppo/walker2d/results/episodes.csv")
    table = {(r["pair"], r["policy"]): r for r in records}
    ids = sorted({r["pair"] for r in records})
    check("Walker2d sample", (len(records), len(table), len(ids)), (200, 200, 100))
    changes = []
    for pair in ids:
        before, after = (table[pair, policy] for policy in ("dp", "dppo"))
        check(pair, before["initial_sha256"], after["initial_sha256"])
        changes.append(float(after["displacement_m"]) - float(before["displacement_m"]))
    limits = [sum(table[i, p]["reason"] == "time_limit" for i in ids)
              for p in ("dp", "dppo")]
    result = (round(mean(changes), 3), sum(d > 0 for d in changes),
              sum(d < 0 for d in changes), *limits)
    check("Walker2d", result, (6.513, 96, 4, 42, 98))
    print(f"DPPO  mean change {result[0]:+.3f} m, gains {result[1]}/100, "
          f"losses {result[2]}/100, time limits {limits[0]} -> {limits[1]}")


def warnings():
    for robot, model, expected in [
        ("walker2d", "D", (80, 25, 19, 264, 1.715)),
        ("humanoid", "E", (40, 40, 35, 255, 2.888)),
    ]:
        test = [r for r in rows(f"fall-prediction/{robot}/test_episodes.csv")
                if r["experiment"] == model]
        falls = [r for r in test if r["end"] == "fall"]
        if robot == "walker2d":
            check("Walker2d falls", {r["policy"] for r in falls}, {"dp_pretrained"})
        leads = [float(r["lead_s"]) * 1000 for r in falls if r["result"] == "timely"]
        check(robot + " warning window", all(100-1e-6 <= t <= 500+1e-6 for t in leads), True)
        rate = 60 * sum(int(r["false_alerts"]) for r in test) / sum(
            float(r["background_s"]) for r in test)
        check(robot, (len(test), len(falls), len(leads), round(median(leads)),
                      round(rate, 3)), expected)
        print(f"Warnings {robot}  timely {len(leads)}/{len(falls)}, "
              f"median {median(leads):.0f} ms, false alarms {rate:.3f}/background min")


def dsrl():
    for study, folder, policy, count, expected in [
        ("online_continuation_confirmation", "evaluation", "online_80k", 100,
         (89.26, -198.65, -21.83, -43.74)),
        ("risk_checkpoint_selection_exploratory", "test", "selected", 200,
         (191.77, 0.0, 34.52, 75.43)),
    ]:
        changes = []
        for seed in (2, 3, 4):
            base = ROOT / "dsrl" / "runs" / study / f"seed{seed}" / folder
            values = []
            for name in ("source_0", policy):
                path = base / f"{name}_policy.json"
                obj = json.loads(path.read_text(encoding="utf-8-sig"))
                check(path.name, obj["training_seed"], seed)
                data = obj["method_results"]["stochastic_k1"]["episodes_data"]
                table = {(r["env_seed"], r["policy_seed"]): r["return"] for r in data}
                check(path.name, (len(data), len(table)), (count, count))
                values.append(table)
            before, after = values
            check(study + " matched pairs", before.keys() == after.keys(), True)
            changes.append(mean(after[key] - before[key] for key in before))
        avg = mean(changes)
        check(study, tuple(round(x, 2) for x in [*changes, avg]), expected)
        per_seed = ", ".join(f"{value:+.2f}" for value in changes)
        print(f"DSRL {study}  return changes [{per_seed}], mean {avg:+.2f}")


if __name__ == "__main__":
    ddpg()
    walker()
    warnings()
    dsrl()
    print("All four checks passed for the archived evaluations.")
