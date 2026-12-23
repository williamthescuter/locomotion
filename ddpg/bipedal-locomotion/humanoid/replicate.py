"""Retrain all three schedules from E and compare every final actor parameter."""

import argparse
from pathlib import Path

import torch

from .controller import WEIGHTS
from .train import train

SCHEDULES = {"uniform": None, "stage": (48, 48, 32), "mild": (72, 36, 20)}


def compare(name):
    new = Path("runs") / name / "actor_60000.pt"
    reference = WEIGHTS / f"{name}.pt"
    if not new.is_file():
        raise FileNotFoundError(f"Missing continuation: {new}")
    actual, expected = [
        torch.load(f, map_location="cpu", weights_only=True) for f in (new, reference)
    ]
    torch.testing.assert_close(
        actual, expected, rtol=0, atol=0, msg=lambda s: f"{name}: {s}"
    )
    print(f"{name} | all {len(actual)} parameter tensors matched exactly", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds", nargs="+", type=int, choices=(104, 105, 106), default=[104, 105, 106]
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Compare existing runs without retraining",
    )
    args = parser.parse_args()
    jobs = [
        (f"{arm}{s}", s, q)
        for s in dict.fromkeys(args.seeds)
        for arm, q in SCHEDULES.items()
    ]
    if not args.check_only:
        for name, _, _ in jobs:
            destination = Path("runs") / name
            if destination.exists():
                parser.error(
                    f"{destination} exists. Use --check-only to inspect existing runs."
                )
        for name, seed, quotas in jobs:
            options = {"uniform": True} if quotas is None else {"quotas": quotas}
            train(name, seed, 60000, **options)
    for name, _, _ in jobs:
        compare(name)


if __name__ == "__main__":
    main()
