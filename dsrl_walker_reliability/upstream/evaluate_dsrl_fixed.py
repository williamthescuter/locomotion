"""Fixed-seed closed-loop evaluation for a saved official DSRL-NA checkpoint.

This script performs no optimization and writes one record per completed episode.
Run from the independent DSRL repository directory.
"""

import argparse
import datetime
import hashlib
import json
import math
import random
import time
from pathlib import Path

import d4rl  # noqa: F401 — registers the D4RL Gym environments
import d4rl.gym_mujoco  # noqa: F401
import gym
import hydra
import numpy as np
import torch

# Evaluation-only numerical reproducibility controls.
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False

from omegaconf import OmegaConf

from env_utils import ActionChunkWrapper
from eval_env_utils import FixedSeedObservationWrapperGym
from stable_baselines3 import DSRL
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver(
    "now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True
)


class LoadableDSRL(DSRL):
    """Supply the diffusion action shape during SB3's parameter-free reconstruction."""

    def __init__(self, *args, diffusion_act_dim=(4, 6), **kwargs):
        super().__init__(*args, diffusion_act_dim=diffusion_act_dim, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--env-seed-start", type=int, default=10000)
    parser.add_argument("--policy-seed-start", type=int, default=20000)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    args = parse_args()
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")

    started = time.perf_counter()
    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    base_policy = load_base_policy(cfg)

    def make_env(env_seed):
        def factory():
            raw_env = gym.make(cfg.env_name)
            normalized_env = FixedSeedObservationWrapperGym(
                raw_env, cfg.normalization_path, fixed_seed=env_seed
            )
            return ActionChunkWrapper(
                normalized_env,
                cfg,
                max_episode_steps=cfg.env.max_episode_steps,
            )

        return factory

    # Loading through this subclass preserves the official checkpoint and parameters.
    # A tiny replay buffer is sufficient because this process never trains.
    model_env = make_vec_env(make_env(args.env_seed_start), n_envs=1, vec_env_cls=DummyVecEnv)
    model = LoadableDSRL.load(
        args.checkpoint,
        env=model_env,
        device=cfg.device,
        custom_objects={"diffusion_policy": base_policy},
        diffusion_policy=base_policy,
        # The checkpoint already stores the unpacked chunk length and action width.
        # Passing diffusion_act_dim again here would overwrite that width with a tuple.
        buffer_size=1000,
    )
    model.policy.set_training_mode(False)
    model.critic_noise.set_training_mode(False)
    model_env.close()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "scope": "fixed-seed closed-loop evaluation of the final checkpoint; no training",
        "algorithm": cfg.algorithm,
        "environment": cfg.env_name,
        "training_seed": cfg.seed,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "episodes_requested": args.episodes,
        "episodes_completed": 0,
        "actor_deterministic": False,
        "diffusion_ddim_deterministic": True,
        "action_chunk_steps": cfg.act_steps,
        "max_episode_raw_steps": cfg.env.max_episode_steps,
        "episodes_data": [],
    }

    for episode_index in range(args.episodes):
        env_seed = args.env_seed_start + episode_index
        policy_seed = args.policy_seed_start + episode_index
        eval_env = make_vec_env(make_env(env_seed), n_envs=1, vec_env_cls=DummyVecEnv)
        obs = eval_env.reset()
        # Fix policy sampling separately from the simulator's initial-state seed.
        random.seed(policy_seed)
        np.random.seed(policy_seed)
        torch.manual_seed(policy_seed)

        episode_return = 0.0
        action_blocks = 0
        max_blocks = math.ceil(cfg.env.max_episode_steps / cfg.act_steps)
        with torch.no_grad():
            for _ in range(max_blocks):
                action, _ = model.predict_diffused(obs, deterministic=False)
                obs, reward, done, info = eval_env.step(action)
                episode_return += float(reward[0])
                action_blocks += 1
                if bool(done[0]):
                    break
        eval_env.close()

        raw_steps = action_blocks * cfg.act_steps
        record = {
            "episode_index": episode_index,
            "env_seed": env_seed,
            "policy_seed": policy_seed,
            "return": episode_return,
            "action_blocks": action_blocks,
            "raw_steps": raw_steps,
            "reached_max_episode_steps": raw_steps >= cfg.env.max_episode_steps,
        }
        result["episodes_data"].append(record)
        result["episodes_completed"] = len(result["episodes_data"])
        result["elapsed_seconds_so_far"] = time.perf_counter() - started
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"episode={episode_index + 1:02d}/{args.episodes} "
            f"env_seed={env_seed} policy_seed={policy_seed} "
            f"return={episode_return:.6f} raw_steps={raw_steps}",
            flush=True,
        )

    returns = np.array([row["return"] for row in result["episodes_data"]], dtype=np.float64)
    lengths = np.array([row["raw_steps"] for row in result["episodes_data"]], dtype=np.int64)
    standard_deviation = float(returns.std(ddof=1)) if len(returns) > 1 else 0.0
    standard_error = standard_deviation / math.sqrt(len(returns))
    # Student-t critical value for df=19; used only for the requested 20-episode run.
    t_critical = 2.093024054 if len(returns) == 20 else float("nan")
    result["summary"] = {
        "return_mean": float(returns.mean()),
        "return_std_sample": standard_deviation,
        "return_standard_error": standard_error,
        "return_median": float(np.median(returns)),
        "return_min": float(returns.min()),
        "return_max": float(returns.max()),
        "return_mean_95ci_half_width_student_t": standard_error * t_critical,
        "raw_length_mean": float(lengths.mean()),
        "raw_length_min": int(lengths.min()),
        "raw_length_max": int(lengths.max()),
        "full_length_episode_rate": float((lengths >= cfg.env.max_episode_steps).mean()),
    }
    result["elapsed_seconds"] = time.perf_counter() - started
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"elapsed_seconds={result['elapsed_seconds']:.3f}", flush=True)
    print(f"saved={output_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
