"""Replay saved actors headlessly against the archived per-episode values."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .controller import FIELDS, MODELS, ROOT, evaluate, load_actor, prior


def verify(task):
    split, name, n = task
    source = ROOT / "data" / split / (name + ".csv")
    ref = np.loadtxt(source, delimiter=",", skiprows=1, ndmin=2)
    start = 211000 if split == "confirm" else 210000
    np.testing.assert_array_equal(ref[:, 0], np.arange(start, start + 200))
    ref = ref[:n]
    samples = evaluate(load_actor(name), prior(), ref[:, 0])
    for k, field in enumerate(FIELDS):
        np.testing.assert_allclose(
            samples[:, k],
            ref[:, k],
            rtol=0,
            atol=1e-7,
            err_msg=f"{split}/{name} {field}",
        )
    return f"{split:12s} {name:11s} {len(ref):3d} starts  mean transfers {samples[:, 4].mean():.3f}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--split", choices=["confirm", "exploratory", "both"], default="confirm"
    )
    p.add_argument("--model", choices=MODELS)
    p.add_argument(
        "--count",
        type=int,
        default=1,
        help="Number of initial states per model and split (1 to 200)",
    )
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if not 1 <= args.count <= 200 or args.workers < 1:
        p.error("Invalid count or workers")
    splits = ["exploratory", "confirm"] if args.split == "both" else [args.split]
    names = [args.model] if args.model else MODELS
    tasks = [(s, m, args.count) for s in splits for m in names]
    if args.workers == 1:
        for task in tasks:
            print(verify(task), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            for msg in pool.map(verify, tasks):
                print(msg, flush=True)
    print(f"Verified {len(tasks) * args.count} episodes.")


if __name__ == "__main__":
    main()
