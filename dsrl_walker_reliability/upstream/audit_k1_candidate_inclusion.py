"""Check whether same-seed K=4 sampling contains the K=1 action chunk.

This is an inference-only numerical diagnostic. It does not train or modify a
checkpoint and does not step the robot environment.
"""
import argparse
import datetime
import json
import random
from pathlib import Path

import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401
import gym
import numpy as np
import torch

torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False

from omegaconf import OmegaConf
from env_utils import ActionChunkWrapper
from eval_env_utils import FixedSeedObservationWrapperGym
from evaluate_dsrl_fixed import LoadableDSRL, sha256
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--env-seed-start", type=int, default=16000)
    parser.add_argument("--policy-seed-start", type=int, default=27000)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    base_policy = load_base_policy(cfg)

    def make_env(env_seed):
        def factory():
            raw_env = gym.make(cfg.env_name)
            normalized = FixedSeedObservationWrapperGym(raw_env, cfg.normalization_path, fixed_seed=env_seed)
            return ActionChunkWrapper(normalized, cfg, max_episode_steps=cfg.env.max_episode_steps)
        return factory

    model_env = make_vec_env(make_env(args.env_seed_start), n_envs=1, vec_env_cls=DummyVecEnv)
    model = LoadableDSRL.load(
        args.checkpoint,
        env=model_env,
        device=cfg.device,
        custom_objects={"diffusion_policy": base_policy},
        diffusion_policy=base_policy,
        buffer_size=1000,
    )
    model.policy.set_training_mode(False)
    model.critic_noise.set_training_mode(False)
    model_env.close()

    records = []
    for index in range(args.states):
        env_seed = args.env_seed_start + index
        policy_seed = args.policy_seed_start + index
        env = make_vec_env(make_env(env_seed), n_envs=1, vec_env_cls=DummyVecEnv)
        obs = env.reset()
        with torch.no_grad():
            random.seed(policy_seed)
            np.random.seed(policy_seed)
            torch.manual_seed(policy_seed)
            baseline, _ = model.predict_diffused(obs, deterministic=False)
            random.seed(policy_seed)
            np.random.seed(policy_seed)
            torch.manual_seed(policy_seed)
            candidates, _ = model.predict_diffused(np.repeat(obs, 4, axis=0), deterministic=False)
        env.close()
        differences = candidates - baseline
        rms = np.sqrt(np.mean(differences ** 2, axis=1))
        max_abs = np.max(np.abs(differences), axis=1)
        records.append({
            "state_index": index,
            "env_seed": env_seed,
            "policy_seed": policy_seed,
            "rms_difference_to_k1_per_candidate": rms.tolist(),
            "max_abs_difference_to_k1_per_candidate": max_abs.tolist(),
            "candidate0_matches_k1_at_1e-5": bool(max_abs[0] <= 1e-5),
            "any_candidate_matches_k1_at_1e-5": bool(np.any(max_abs <= 1e-5)),
        })

    result = {
        "scope": "Same-seed K1 versus K4 candidate-inclusion diagnostic; no environment stepping or training",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "training_seed": cfg.seed,
        "states": args.states,
        "candidate_k": 4,
        "records": records,
        "summary": {
            "candidate0_match_rate": float(np.mean([r["candidate0_matches_k1_at_1e-5"] for r in records])),
            "any_candidate_match_rate": float(np.mean([r["any_candidate_matches_k1_at_1e-5"] for r in records])),
            "candidate0_max_abs_difference": float(max(r["max_abs_difference_to_k1_per_candidate"][0] for r in records)),
        },
        "interpretation": "A candidate0 match supports interpreting K4 as the same-seed K1 sample plus three additional samples. It does not establish that critic selection improves performance.",
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
