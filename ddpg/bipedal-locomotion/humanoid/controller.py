"""DDPG only. Frozen DDPG backbone plus a trainable, bounded action correction."""

import copy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn

from .core import DDPG, Actor, AlternatingLanding, motor_command

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "checkpoints"


def make(h=1000):
    return AlternatingLanding(
        gym.make("Humanoid-v5", forward_reward_weight=2.5, max_episode_steps=h), 0
    )


def prior():
    a = Actor(348, 17)
    a.load_state_dict(
        torch.load(WEIGHTS / "base490.pt", map_location="cpu", weights_only=True)
    )
    return a.eval().requires_grad_(False)


def features(obs, env, base):
    x = obs[:45].astype(np.float32)
    x[0] = (x[0] - 1.23) * 4
    x[22:] = np.arcsinh(0.2 * x[22:])
    u = base(torch.as_tensor(obs, dtype=torch.float32)).numpy()
    side = 0 if env.support is None else 1 - 2 * env.support
    return np.asarray([*x, side, float(env.lifted), *u], dtype=np.float32)


def net(n, m, width=128):
    return nn.Sequential(
        nn.Linear(n, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, m),
    )


class Policy(nn.Module):
    def __init__(self, scale=0.18, gain=1.0):
        super().__init__()
        self.scale = scale
        # Per-joint scaling is part of the deterministic policy, in motor order.
        self.gain = torch.as_tensor(gain, dtype=torch.float32)
        self.delta = net(64, 17)
        nn.init.zeros_(self.delta[-1].bias)
        nn.init.zeros_(self.delta[-1].weight)

    def forward(self, x):
        return (self.gain * x[..., -17:] + self.scale * self.delta(x).tanh()).clamp(
            -1.0, 1.0
        )


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = net(81, 1)

    def forward(self, x, a):
        return self.net(torch.cat([x, 4 * (a - x[..., -17:])], dim=-1))


class Agent(DDPG):
    # Reuse the original single-critic Bellman target, actor gradient and target updates.
    def __init__(self, cfg):
        self.actor = Policy(cfg.scale, cfg.gain)
        self.critic = QNet()
        self.target_actor = copy.deepcopy(self.actor)
        self.target_critic = copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.qlr)


@torch.no_grad()
def policy_step(actor, base, env, obs):
    if actor is None:
        return motor_command(
            env, base(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        )
    x = features(obs, env, base)
    return motor_command(env, actor(torch.from_numpy(x)).numpy())


def ground(env):
    return any(
        (c.geom1 == env.floor and c.geom2 in env.feet)
        or (c.geom2 == env.floor and c.geom1 in env.feet)
        for c in env.unwrapped.data.contact
    )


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


def evaluate(actor, base, seeds, h=1000):
    env = make(h)
    dt = env.unwrapped.dt
    rows = []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        dist = 0.0
        last = gap = events = air = surface = streak = maxair = 0
        for i in range(1, h + 1):
            obs, _, end, timeout, info = env.step(policy_step(actor, base, env, obs))
            dist += float(info["x_velocity"]) * dt
            foot = ground(env)
            if foot or surface:
                surface += 1
                air += int(not foot)
                streak = 0 if foot else streak + 1
                maxair = max(streak, maxair)
            if env.landings > events:
                events = env.landings
                gap = max(gap, i - last)
                last = i
            if end or timeout:
                break
        sec = i * dt
        gap = max(gap, i - last) * dt
        frac = air / max(1, surface)
        ok = (
            i == h
            and not end
            and dist >= 0.5 * sec
            and events >= sec
            and gap <= 2
            and frac <= 0.05
            and maxair <= 3
        )
        rows.append([seed, i, sec, dist, events, gap, int(ok), frac, maxair * dt])
    env.close()
    return np.array(rows)


def summary(rows):
    return rows[:, [2, 3, 4, 6, 7, 8]].mean(axis=0)


def score(rows):
    # Rank on development data only. Prefer sustained alternation with low flight.
    sec, d, n, rate, air, _ = summary(rows)
    return rate * 100 + min(n, sec * 2.6) + 0.65 * sec + min(d, sec * 1.1) - 12 * air


def load_actor(name):
    """Load a frozen residual actor using the scale recorded at training time."""
    import json

    if name == "baseline":
        return None
    if name not in MODELS:
        raise ValueError(f"Unknown checkpoint {name}")
    cfg = json.loads((WEIGHTS / f"{name}.json").read_text())
    model = Policy(cfg["scale"], cfg["gain"])
    weights = torch.load(WEIGHTS / f"{name}.pt", weights_only=True, map_location="cpu")
    model.load_state_dict(weights["actor"] if name == "E" else weights)
    return model.eval()


MODELS = ("E",) + tuple(
    f"{a}{s}" for a in ("uniform", "stage", "mild") for s in (104, 105, 106)
)
