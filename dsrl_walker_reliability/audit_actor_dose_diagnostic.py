"""Audit action-critic ranking against paired realized chunk-level returns.

At each fresh initial state, sample K action chunks and score them with the
checkpoint's twin action critics. Execute every candidate from the same initial
state. Subsequent actions use the same follow-up policy seeds for every candidate.
No training or checkpoint modification is performed.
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--states", type=int, default=16)
    parser.add_argument("--candidates", type=int, default=4)
    parser.add_argument("--followups", type=int, default=2)
    parser.add_argument("--env-seed-start", type=int, default=12000)
    parser.add_argument("--candidate-policy-seed-start", type=int, default=22000)
    parser.add_argument("--followup-policy-seed-start", type=int, default=23000)
    parser.add_argument(
        "--save-candidates",
        action="store_true",
        help="Also save generated action chunks for candidate-diversity diagnostics",
    )
    return parser.parse_args()


def set_policy_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rankdata(values):
    """Average ranks for ties, without requiring scipy."""
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0 + 1.0
        start = end
    return ranks


def spearman(left, right):
    left_ranks = rankdata(left)
    right_ranks = rankdata(right)
    if np.std(left_ranks) == 0 or np.std(right_ranks) == 0:
        return None
    return float(np.corrcoef(left_ranks, right_ranks)[0, 1])


def pairwise_concordance(scores, actual):
    correct = 0
    total = 0
    for i in range(len(scores)):
        for j in range(i + 1, len(scores)):
            predicted = scores[i] - scores[j]
            observed = actual[i] - actual[j]
            if predicted == 0 or observed == 0:
                continue
            correct += int(np.sign(predicted) == np.sign(observed))
            total += 1
    return correct, total


def main():
    args = parse_args()
    if args.states < 1 or args.candidates < 2 or args.followups < 1:
        raise ValueError("states>=1, candidates>=2 and followups>=1 are required")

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
        "scope": "fresh-state action-critic ranking audit with paired realized returns; no training",
        "algorithm": cfg.algorithm,
        "environment": cfg.env_name,
        "training_seed": cfg.seed,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "discount_per_action_chunk": float(cfg.train.discount),
        "action_chunk_steps": cfg.act_steps,
        "max_episode_raw_steps": cfg.env.max_episode_steps,
        "states_requested": args.states,
        "candidate_k": args.candidates,
        "followups_per_candidate": args.followups,
        "candidate_seed_rule": f"candidate policy seed={args.candidate_policy_seed_start}+state index",
        "followup_seed_rule": f"{args.followups} shared follow-up policy seeds per candidate; start={args.followup_policy_seed_start}",
        "value_ground_truth_note": "Realized discounted chunk-level Monte Carlo returns under the current stochastic policy; not a hand-labelled Q target.",
        "states_data": [],
    }

    max_blocks = math.ceil(cfg.env.max_episode_steps / cfg.act_steps)
    for state_index in range(args.states):
        env_seed = args.env_seed_start + state_index
        candidate_seed = args.candidate_policy_seed_start + state_index
        followup_seeds = [
            args.followup_policy_seed_start + state_index * args.followups + j
            for j in range(args.followups)
        ]
        eval_env = make_vec_env(make_env(env_seed), n_envs=1, vec_env_cls=DummyVecEnv)
        initial_obs = eval_env.reset()

        set_policy_seed(candidate_seed)
        repeated_obs = np.repeat(initial_obs, args.candidates, axis=0)
        with torch.no_grad():
            candidates, _ = model.predict_diffused(repeated_obs, deterministic=False)
            obs_tensor = torch.as_tensor(repeated_obs, device=model.device, dtype=torch.float32)
            action_tensor = torch.as_tensor(candidates, device=model.device, dtype=torch.float32)
            q_values = torch.cat(model.critic(obs_tensor, action_tensor), dim=1).cpu().numpy()
        scores = q_values.min(axis=1)
        selected_index = int(scores.argmax())

        realized = np.zeros((args.followups, args.candidates), dtype=np.float64)
        raw_lengths = np.zeros_like(realized)
        with torch.no_grad():
            for followup_index, followup_seed in enumerate(followup_seeds):
                for candidate_index in range(args.candidates):
                    obs = eval_env.reset()
                    if not np.array_equal(obs, initial_obs):
                        raise RuntimeError("Initial observation changed between candidate rollouts")
                    action = candidates[candidate_index:candidate_index + 1]
                    obs, reward, done, info = eval_env.step(action)
                    discounted_return = float(reward[0])
                    action_blocks = 1
                    set_policy_seed(followup_seed)
                    while not bool(done[0]) and action_blocks < max_blocks:
                        action, _ = model.predict_diffused(obs, deterministic=False)
                        obs, reward, done, info = eval_env.step(action)
                        discounted_return += (float(cfg.train.discount) ** action_blocks) * float(reward[0])
                        action_blocks += 1
                    realized[followup_index, candidate_index] = discounted_return
                    raw_lengths[followup_index, candidate_index] = action_blocks * cfg.act_steps
        eval_env.close()

        actual_mean = realized.mean(axis=0)
        oracle_index = int(actual_mean.argmax())
        concordant, pair_count = pairwise_concordance(scores, actual_mean)
        state_record = {
            "state_index": state_index,
            "env_seed": env_seed,
            "candidate_policy_seed": candidate_seed,
            "followup_policy_seeds": followup_seeds,
            "q1": q_values[:, 0].tolist(),
            "q2": q_values[:, 1].tolist(),
            "scores_min_q": scores.tolist(),
            "twin_disagreement_abs": np.abs(q_values[:, 0] - q_values[:, 1]).tolist(),
            "realized_discounted_returns": realized.tolist(),
            "realized_raw_lengths": raw_lengths.tolist(),
            "actual_mean_returns": actual_mean.tolist(),
            "selected_index": selected_index,
            "oracle_index": oracle_index,
            "selected_actual_return": float(actual_mean[selected_index]),
            "oracle_actual_return": float(actual_mean[oracle_index]),
            "candidate_pool_mean_return": float(actual_mean.mean()),
            "top1_regret_selected_minus_oracle": float(actual_mean[selected_index] - actual_mean[oracle_index]),
            "selection_lift_over_candidate_pool_mean": float(actual_mean[selected_index] - actual_mean.mean()),
            "selected_is_actual_best": selected_index == oracle_index,
            "spearman_q_vs_actual": spearman(scores, actual_mean),
            "pairwise_concordant": concordant,
            "pairwise_total": pair_count,
        }
        if args.save_candidates:
            state_record["candidate_action_chunks"] = candidates.tolist()
        result["states_data"].append(state_record)
        result["states_completed"] = len(result["states_data"])
        result["elapsed_seconds_so_far"] = time.perf_counter() - started
        output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            f"seed={cfg.seed} state={state_index + 1:02d}/{args.states} "
            f"selected={selected_index} oracle={oracle_index} "
            f"regret={state_record['top1_regret_selected_minus_oracle']:.4f} "
            f"spearman={state_record['spearman_q_vs_actual']}",
            flush=True,
        )

    all_scores = np.array([score for row in result["states_data"] for score in row["scores_min_q"]])
    all_actual = np.array([value for row in result["states_data"] for value in row["actual_mean_returns"]])
    spearman_values = np.array([
        row["spearman_q_vs_actual"] for row in result["states_data"]
        if row["spearman_q_vs_actual"] is not None
    ])
    result["summary"] = {
        "states": len(result["states_data"]),
        "candidate_rollouts": len(result["states_data"]) * args.candidates * args.followups,
        "mean_spearman_per_state": float(spearman_values.mean()),
        "median_spearman_per_state": float(np.median(spearman_values)),
        "pairwise_concordance_rate": float(sum(row["pairwise_concordant"] for row in result["states_data"]) / sum(row["pairwise_total"] for row in result["states_data"])),
        "top1_oracle_accuracy": float(np.mean([row["selected_is_actual_best"] for row in result["states_data"]])),
        "mean_top1_regret": float(np.mean([row["top1_regret_selected_minus_oracle"] for row in result["states_data"]])),
        "mean_selection_lift_over_candidate_pool": float(np.mean([row["selection_lift_over_candidate_pool_mean"] for row in result["states_data"]])),
        "mean_candidate_pool_return": float(np.mean([row["candidate_pool_mean_return"] for row in result["states_data"]])),
        "mean_oracle_return": float(np.mean([row["oracle_actual_return"] for row in result["states_data"]])),
        "pooled_pearson_q_vs_actual": float(np.corrcoef(all_scores, all_actual)[0, 1]),
        "mean_absolute_q_minus_actual": float(np.mean(np.abs(all_scores - all_actual))),
        "mean_q_score": float(all_scores.mean()),
        "mean_actual_discounted_return": float(all_actual.mean()),
    }
    result["elapsed_seconds"] = time.perf_counter() - started
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2), flush=True)
    print(f"saved={output_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
