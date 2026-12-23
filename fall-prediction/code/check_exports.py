"""Check two Walker2d policy CSVs without extra Python packages."""
import argparse
from trajectory_io import open_csv
from collections import Counter, defaultdict
import csv
import math
from pathlib import Path

from record import HEADER, SIGNALS, ENDS


def check(path, count, first):
    episodes = defaultdict(list)
    with open_csv(path) as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames or not set(HEADER).issubset(reader.fieldnames):
            raise ValueError(str(path) + ": missing CSV columns")
        for row in reader:
            if any(row.get(k) is None for k in HEADER):
                raise ValueError(str(path) + ": incomplete row")
            episodes[row["episode"]].append(row)
    if len(episodes) != count:
        raise ValueError(f"{path}: found {len(episodes)} episodes; expected {count}")
    starts = {}
    policies = set()
    endings = Counter()
    for key, rows in episodes.items():
        if not key or len(rows) < 2:
            raise ValueError("Incomplete episode " + key)
        seed = rows[0]["seed"]
        policy = rows[0]["policy"]
        if seed in starts or not seed or not policy:
            raise ValueError("Missing or repeated seed/policy in " + str(path))
        if rows[-1]["end"] not in ENDS or any(row["end"] for row in rows[:-1]):
            raise ValueError("Missing final tag or premature end tag in " + key)
        times = [float(row["time_s"]) for row in rows]
        if abs(times[0]) > 1e-9 or not all(math.isfinite(t) for t in times):
            raise ValueError("Invalid simulation time in " + key)
        if any(abs((b-a)-0.008) > 1e-7 for a, b in zip(times, times[1:])):
            raise ValueError("Expected 0.008-second scalar steps in " + key)
        for row in rows:
            if row["robot"] != "walker2d" or row["seed"] != seed or row["policy"] != policy:
                raise ValueError("Changed robot/seed/policy within " + key)
            if not all(math.isfinite(float(row[s])) for s in SIGNALS):
                raise ValueError("Non-finite state in " + key)
        starts[seed] = tuple(float(rows[0][s]) for s in SIGNALS)
        policies.add(policy)
        endings[rows[-1]["end"]] += 1
    if len(policies) != 1:
        raise ValueError(str(path) + ": expected one policy label per file")
    if set(starts) != {str(s) for s in range(first, first+count)}:
        raise ValueError(str(path) + ": unexpected reset seeds")
    print(path, "episodes", count, "policy", next(iter(policies)), "endings", dict(endings))
    return starts, next(iter(policies))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pretrained", type=Path)
    parser.add_argument("finetuned", type=Path)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--first-seed", type=int, default=91001)
    args = parser.parse_args()
    a, policy_a = check(args.pretrained, args.episodes, args.first_seed)
    b, policy_b = check(args.finetuned, args.episodes, args.first_seed)
    if policy_a == policy_b:
        raise ValueError("The two policy labels must identify the different checkpoints")
    mismatched = [seed for seed in a if not all(math.isclose(x, y, rel_tol=0, abs_tol=1e-10)
                  for x, y in zip(a[seed], b[seed]))]
    if mismatched:
        raise ValueError("Initial logged signals differ for seeds " + ", ".join(sorted(mismatched)))
    print("PASS:", args.episodes, "paired starts; scalar timing and complete endings verified.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as error:
        raise SystemExit("Check exports: " + str(error))
