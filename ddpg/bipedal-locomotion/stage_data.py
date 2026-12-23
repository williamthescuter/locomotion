"""Describe replay exposure and stage boundaries from the archived measurements."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ARMS = ("uniform", "stage", "mild")
TRAIN_SEEDS = (104, 105, 106)
STARTS = {"exploratory": 210000, "confirm": 211000}
BOUNDARIES = (4, 6, 7)


def rows(path):
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def mean_batches():
    """Average sample counts per 128-example update, pooled over training runs."""
    counts = rows(DATA / "sampling.csv")
    means = {}
    for arm in ARMS:
        selected = [r for r in counts if r["group"] == arm]
        if sorted(int(r["seed"]) for r in selected) != list(TRAIN_SEEDS):
            raise ValueError(f"Missing or duplicate training seed for {arm}")
        totals = [
            sum(int(r["drawn_" + k]) for r in selected)
            for k in ("0_3", "4_5", "6_plus")
        ]
        batches, remainder = divmod(sum(totals), 128)
        if remainder or not batches:
            raise ValueError("Incomplete replay batches")
        means[arm] = [n / batches for n in totals]
    return means


def trace_actions():
    """Return 1-based actions with the transfer count before and after each action."""
    actions, before = [], 0
    for i, row in enumerate(rows(DATA / "traces/mild_max.csv"), start=1):
        after = int(row["switches"])
        if after - before not in (0, 1):
            raise ValueError(f"Invalid transfer change at action {i}")
        actions.append(
            {
                "action": i,
                "end_s": round(float(row["time_s"]), 3),
                "before": before,
                "after": after,
                "stage": 0 if before < 4 else 1 if before < 6 else 2,
                "left_N": round(float(row["left_force_N"]), 1),
                "right_N": round(float(row["right_force_N"]), 1),
            }
        )
        before = after
    return actions


def milestone_counts(transfers):
    """Count episodes reaching 4, 6 or 7 transfers, retaining the same denominator."""
    values = list(transfers)
    return {str(t): sum(int(n >= t) for n in values) for t in BOUNDARIES}
