"""Bundle recorded values for the offline viewer. No server, fetch or remote dependencies."""

import argparse
import json

from stage_data import (
    ARMS,
    DATA,
    ROOT,
    STARTS,
    TRAIN_SEEDS,
    mean_batches,
    rows,
    trace_actions,
)


def export():
    tables = {}
    for split, start in STARTS.items():
        records = []
        for seed in TRAIN_SEEDS:
            arms = [rows(DATA / split / f"{key}{seed}.csv") for key in ARMS]
            for i, group in enumerate(zip(*arms, strict=True)):
                if any(float(row["seed"]) != start + i for row in group):
                    raise ValueError("Unmatched start")
                records.append(
                    [seed, start + i, *[int(float(row["switches"])) for row in group]]
                )
        if len(records) != 600:
            raise ValueError(split)
        tables[split] = records
    tables["batches"] = mean_batches()
    tables["actions"] = trace_actions()
    return "const records = " + json.dumps(tables, separators=(",", ":")) + ";\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    text = export()
    dest = ROOT / "web/records.js"
    if args.check:
        if dest.read_text() != text:
            raise SystemExit("Data has changed. Run python build_demo.py")
    else:
        dest.write_text(text, encoding="utf-8")
