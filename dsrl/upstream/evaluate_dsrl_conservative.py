"""Paired fixed-seed evaluation of deterministic and critic-selected DSRL policies.

No training or checkpoint modification is performed. For stochastic K>1 methods,
K actor samples are diffused into action chunks and ranked by the minimum of the
official twin action critics. Only the selected action chunk reaches the simulator.
"""

import argparse
import datetime
import json
import math
import random
import time
from pathlib import Path

import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401
import gym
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
from evaluate_dsrl_fixed import LoadableDSRL, sha256
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver(
    "now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True
)

METHOD_SPECS = {
    "stochastic_k1": {"candidate_k": 1, "actor_deterministic": False, "critic_selection": False},
    "deterministic_k1": {"candidate_k": 1, "actor_deterministic": True, "critic_selection": False},
    "stochastic_k4": {"candidate_k": 4, "actor_deterministic": False, "critic_selection": True},
    "stochastic_k4_conservative_0p5": {
        "candidate_k": 4,
        "actor_deterministic": False,
        "critic_selection": True,
        "twin_disagreement_penalty": 0.5,
    },
    "stochastic_k8": {"candidate_k": 8, "actor_deterministic": False, "critic_selection": True},
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--methods", default=",".join(METHOD_SPECS))
    parser.add_argument("--env-seed-start", type=int, default=10000)
    parser.add_argument("--policy-seed-start", type=int, default=20000)
    return parser.parse_args()


def synchronize_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summarize_episodes(rows, elapsed_seconds):
    returns = np.array([row["return"] for row in rows], dtype=np.float64)
    lengths = np.array([row["raw_steps"] for row in rows], dtype=np.int64)
    sorted_returns = np.sort(returns)
    worst_count = max(1, math.ceil(len(returns) * 0.2))
    inference_times = [row["mean_action_selection_ms"] for row in rows]
    return {
        "episodes": len(rows),
        "return_mean": float(returns.mean()),
        "return_std_sample": float(returns.std(ddof=1)) if len(returns) > 1 else 0.0,
        "return_median": float(np.median(returns)),
        "return_min": float(returns.min()),
        "return_max": float(returns.max()),
        "worst_20pct_return_mean_cvar": float(sorted_returns[:worst_count].mean()),
        "worst_20pct_count": worst_count,
        "raw_length_mean": float(lengths.mean()),
        "full_length_episodes": int((lengths == 1000).sum()),
        "full_length_episode_rate": float((lengths == 1000).mean()),
        "early_termination_episodes": int((lengths < 1000).sum()),
        "early_termination_rate": float((lengths < 1000).mean()),
        "mean_action_selection_ms": float(np.mean(inference_times)),
        "elapsed_seconds": elapsed_seconds,
    }


def main():
    args = parse_args()
    methods = [name.strip() for name in args.methods.split(",") if name.strip()]
    unknown = [name for name in methods if name not in METHOD_SPECS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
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

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "scope": "paired fixed-seed inference-time intervention; no training",
        "algorithm": cfg.algorithm,
        "environment": cfg.env_name,
        "training_seed": cfg.seed,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "action_chunk_steps": cfg.act_steps,
        "max_episode_raw_steps": cfg.env.max_episode_steps,
        "episodes_per_method": args.episodes,
        "selection_rule": "argmax over candidates of min(Q1, Q2) from the official action critic",
        "method_results": {},
    }

    for method_name in methods:
        spec = METHOD_SPECS[method_name]
        method_started = time.perf_counter()
        method_result = {
            **spec,
            "episodes_data": [],
            "summary": None,
        }
        result["method_results"][method_name] = method_result

        for episode_index in range(args.episodes):
            env_seed = args.env_seed_start + episode_index
            policy_seed = args.policy_seed_start + episode_index
            eval_env = make_vec_env(make_env(env_seed), n_envs=1, vec_env_cls=DummyVecEnv)
            obs = eval_env.reset()
            random.seed(policy_seed)
            np.random.seed(policy_seed)
            torch.manual_seed(policy_seed)

            episode_return = 0.0
            action_blocks = 0
            selection_ms = []
            selected_score_margins = []
            selected_critic_disagreements = []
            selected_candidate_indices = []
            max_blocks = math.ceil(cfg.env.max_episode_steps / cfg.act_steps)

            with torch.no_grad():
                for _ in range(max_blocks):
                    synchronize_cuda()
                    action_started = time.perf_counter()
                    if not spec["critic_selection"]:
                        action, _ = model.predict_diffused(
                            obs,
                            deterministic=spec["actor_deterministic"],
                        )
                    else:
                        k = spec["candidate_k"]
                        repeated_obs = np.repeat(obs, k, axis=0)
                        candidates, _ = model.predict_diffused(repeated_obs, deterministic=False)
                        obs_tensor = torch.as_tensor(repeated_obs, device=model.device, dtype=torch.float32)
                        action_tensor = torch.as_tensor(candidates, device=model.device, dtype=torch.float32)
                        q_values = torch.cat(model.critic(obs_tensor, action_tensor), dim=1)
                        scores = q_values.min(dim=1).values
                        disagreement_penalty = spec.get("twin_disagreement_penalty", 0.0)
                        if disagreement_penalty:
                            scores = scores - disagreement_penalty * torch.abs(q_values[:, 0] - q_values[:, 1])
                        selected_index = int(scores.argmax().item())
                        action = candidates[selected_index:selected_index + 1]
                        selected_candidate_indices.append(selected_index)
                        selected_score_margins.append(float((scores.max() - scores.min()).item()))
                        selected_critic_disagreements.append(
                            float(torch.abs(q_values[:, 0] - q_values[:, 1]).mean().item())
                        )
                    synchronize_cuda()
                    selection_ms.append((time.perf_counter() - action_started) * 1000.0)

                    obs, reward, done, info = eval_env.step(action)
                    episode_return += float(reward[0])
                    action_blocks += 1
                    if bool(done[0]):
                        break
            eval_env.close()

            raw_steps = action_blocks * cfg.act_steps
            row = {
                "episode_index": episode_index,
                "env_seed": env_seed,
                "policy_seed": policy_seed,
                "return": episode_return,
                "action_blocks": action_blocks,
                "raw_steps": raw_steps,
                "reached_max_episode_steps": raw_steps >= cfg.env.max_episode_steps,
                "mean_action_selection_ms": float(np.mean(selection_ms)),
                "total_action_selection_seconds": float(np.sum(selection_ms) / 1000.0),
                "mean_candidate_score_margin": float(np.mean(selected_score_margins)) if selected_score_margins else None,
                "mean_twin_critic_disagreement": float(np.mean(selected_critic_disagreements)) if selected_critic_disagreements else None,
                "selected_candidate_index_counts": np.bincount(
                    selected_candidate_indices,
                    minlength=spec["candidate_k"],
                ).tolist() if selected_candidate_indices else None,
            }
            method_result["episodes_data"].append(row)
            method_result["summary"] = summarize_episodes(
                method_result["episodes_data"],
                time.perf_counter() - method_started,
            )
            result["elapsed_seconds_so_far"] = time.perf_counter() - started
            output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
            print(
                f"seed={cfg.seed} method={method_name} episode={episode_index + 1:02d}/{args.episodes} "
                f"return={episode_return:.6f} raw_steps={raw_steps} "
                f"selection_ms={row['mean_action_selection_ms']:.3f}",
                flush=True,
            )

        print(
            f"SUMMARY seed={cfg.seed} method={method_name} "
            + json.dumps(method_result["summary"]),
            flush=True,
        )

    result["elapsed_seconds"] = time.perf_counter() - started
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"saved={output_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
