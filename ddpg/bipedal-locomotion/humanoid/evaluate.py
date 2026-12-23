"""Evaluate a packaged actor or a new continuation from humanoid.train."""

import argparse
import csv
import json
from pathlib import Path

import torch

from .controller import FIELDS, MODELS, Policy, evaluate, load_actor, prior


def local_model(folder, step):
    cfg = json.loads((folder / "config.json").read_text())
    step = cfg["steps"] if step is None else step
    actor = Policy(cfg["scale"], cfg["gain"])
    actor.load_state_dict(
        torch.load(folder / f"actor_{step}.pt", map_location="cpu", weights_only=True)
    )
    return actor.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--model", choices=("baseline", *MODELS))
    group.add_argument(
        "--run",
        type=Path,
        help="Continuation directory containing config.json and actor files",
    )
    parser.add_argument(
        "--step", type=int, help="Checkpoint for --run. Defaults to the last step."
    )
    parser.add_argument("--start", type=int, default=220000)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1 or args.start < 0 or (args.step is not None and not args.run):
        parser.error(
            "Use positive count, nonnegative start, and --step only with --run"
        )
    if args.out.exists():
        parser.error("Output already exists. Choose a new filename.")
    actor = local_model(args.run, args.step) if args.run else load_actor(args.model)
    samples = evaluate(actor, prior(), range(args.start, args.start + args.count))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows(samples)
    print(
        f"n={len(samples)} | mean time {samples[:, 2].mean():.3f} s | distance {samples[:, 3].mean():.3f} m | transfers {samples[:, 4].mean():.3f} | >=6 {(samples[:, 4] >= 6).sum()} | pass {int(samples[:, 6].sum())}"
    )


if __name__ == "__main__":
    main()
