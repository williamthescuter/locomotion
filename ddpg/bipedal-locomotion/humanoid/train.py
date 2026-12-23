"""Resume the E checkpoint with uniform or stage-stratified replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .controller import (
    WEIGHTS,
    Agent,
    evaluate,
    features,
    ground,
    make,
    prior,
    score,
    summary,
)
from .core import Replay, motor_command
from .replay import StageReplay


def init():
    ck = torch.load(WEIGHTS / "E.pt", weights_only=True, map_location="cpu")
    c = argparse.Namespace(**ck["config"])
    a = Agent(c)
    for k in (
        "actor",
        "critic",
        "target_actor",
        "target_critic",
        "actor_opt",
        "critic_opt",
    ):
        getattr(a, k).load_state_dict(ck[k])
    return c, a


def reward(env, x, y, info, done, c):
    v = np.clip(info["x_velocity"], -1.5, 1.1)
    return 0.1 * (
        1.0
        + 0.85 * v
        + c.bonus * (y[45] != x[45] and x[45] != 0)
        - c.air * (not ground(env))
        - 0.3 * abs(info["y_velocity"])
        - c.tilt * (1 - env.unwrapped.data.xmat[1, 8])
        - 6 * done
    )


def train(name, seed, steps, uniform=False, quotas=(48, 48, 32)):
    if (
        any(q < 0 for q in quotas)
        or Path(name).name != name
        or name in ("", ".", "..")
        or steps < 1
        or sum(quotas) != 128
    ):
        raise ValueError(
            "Expected a new folder name, positive step count and quotas summing to 128"
        )
    out = Path("runs") / name
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    c, agent = init()
    c.seed, c.steps, c.out = seed, steps, name
    c.sampler = "uniform" if uniform else "staged"
    c.quotas = None if uniform else list(quotas)
    (out / "config.json").write_text(json.dumps(vars(c), indent=2))
    env = make()
    base = prior()
    rb = Replay(c.buffer, 64, 17) if uniform else StageReplay(c.buffer, 64, 17, quotas)
    obs, _ = env.reset(seed=seed)
    x = features(obs, env, base)
    with (out / "progress.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "seconds",
                "distance_m",
                "switches",
                "pass_rate",
                "air_fraction",
                "mean_max_air_s",
                "score",
                "stored0",
                "stored1",
                "stored2",
                "drawn0",
                "drawn1",
                "drawn2",
                "batches",
                "fallbacks",
            ]
        )
        for t in range(steps + 1):
            if t % 10000 == 0 or t == steps:
                rows = evaluate(agent.actor, base, range(180000, 180012))
                m = summary(rows)
                counters = (
                    [*rb.sizes, *rb.drawn, rb.batches, rb.fallbacks]
                    if not uniform
                    else [""] * 8
                )
                w.writerow([t, *m, score(rows), *counters])
                f.flush()
                print(name, t, m.round(4), counters, flush=True)
                torch.save(agent.actor.state_dict(), out / f"actor_{t}.pt")
                torch.save(
                    {
                        "step": t,
                        "config": vars(c),
                        **{
                            k: getattr(agent, k).state_dict()
                            for k in [
                                "actor",
                                "critic",
                                "target_actor",
                                "target_critic",
                                "actor_opt",
                                "critic_opt",
                            ]
                        },
                        "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(),
                    },
                    out / f"ck_{t}.pt",
                )
            if t == steps:
                break
            # Count before env.step. This keeps the action producing transfer 6 in group 4–5.
            completed = env.landings
            a = np.clip(agent.action(x) + rng.normal(0, c.noise, 17), -1, 1).astype(
                np.float32
            )
            obs, _, done, limit, info = env.step(motor_command(env, a))
            y = features(obs, env, base)
            r = reward(env, x, y, info, done, c)
            if uniform:
                rb.add(x, a, r, y, done)
            else:
                rb.add(x, a, r, y, done, transfers=completed)
            x = y
            if done or limit:
                obs, _ = env.reset()
                x = features(obs, env, base)
            if t >= 5000 and t % c.freq == 0:
                agent.update(
                    rb.sample(rng, 128),
                    gamma=c.gamma,
                    tau=0.005,
                    update_actor=t >= c.warm,
                )
    env.close()
    n = min(rb.count, rb.capacity)
    arrays = {
        k: v[:n]
        for k, v in zip(["state", "action", "reward", "next_state", "end"], rb.arrays)
    }
    if not uniform:
        arrays.update(
            transfers=rb.transfers[:n],
            stage=rb.stage[:n],
            sizes=rb.sizes,
            bins=rb.bins[:, : max(rb.sizes)],
            drawn=rb.drawn,
        )
    np.savez_compressed(out / "final_replay.npz", count=rb.count, **arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=104)
    p.add_argument("--steps", type=int, default=60000)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--uniform", action="store_true")
    group.add_argument("--quotas", nargs=3, type=int, default=[48, 48, 32])
    train(**vars(p.parse_args()))
