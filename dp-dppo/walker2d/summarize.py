"""Check paired Walker2d records and recompute descriptive statistics."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parent / "results"
POLICIES = ("dp", "dppo")


def read_rows(filename):
    with (DATA / filename).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    rows = read_rows("episodes.csv")
    pairs = read_rows("paired.csv")
    by_key = {(r["pair"], r["policy"]): r for r in rows}
    ids = {p["pair"] for p in pairs}
    check(len(ids) == len(pairs) == 100, "Expected 100 unique pair IDs")
    check(len(rows) == len(by_key) == 200, "Expected 200 unique episodes")
    check(set(by_key) == {(i, p) for i in ids for p in POLICIES}, "Unmatched episodes")

    differences = {}
    for p in pairs:
        key = p["pair"]
        dp, dppo = (by_key[key, policy] for policy in POLICIES)
        check(dp["initial_sha256"] == dppo["initial_sha256"] == p["initial_sha256"],
              f"Starting states differ in {key}")
        for row in (dp, dppo):
            policy = row["policy"]
            elapsed = int(row["length"]) * 0.008
            check(isclose(elapsed, float(row["sim_s"])), f"Duration mismatch in {key}")
            check(row["reason"] in {"time_limit", "health_boundary"}, f"Unexpected stop in {key}")
            if row["reason"] == "time_limit":
                check(isclose(elapsed, 8.0), f"Time limit mismatch in {key}")
            check(isclose(float(row["displacement_m"]), float(p[policy + "_m"])),
                  f"Displacement mismatch in {key}")
        delta = float(dppo["displacement_m"]) - float(dp["displacement_m"])
        check(isclose(delta, float(p["delta_m"]), abs_tol=1e-9), f"Difference mismatch in {key}")
        differences[key] = delta

    for policy in POLICIES:
        group = [r for r in rows if r["policy"] == policy]
        completed = sum(r["reason"] == "time_limit" for r in group)
        print(f"{policy.upper()} ({len(group)} trials)")
        print(f"  Mean displacement (m)  {mean(float(r['displacement_m']) for r in group):.3f}")
        print(f"  Mean duration (s)      {mean(float(r['sim_s']) for r in group):.3f}")
        print(f"  Reached 8 seconds      {completed}")
        print(f"  Early stops            {len(group) - completed}")
        print(f"  Mean return            {mean(float(r['episode_return']) for r in group):,.2f}")
    print(f"Mean paired gain (m)     {mean(differences.values()):+.3f}")
    print(f"Pairs with a gain        {sum(d > 0 for d in differences.values())}")
    print("Pairs with a loss       ", ", ".join(sorted(k for k, d in differences.items() if d < 0)))


if __name__ == "__main__":
    main()
