"""Fixed-critic, fixed-replay DSRL-NA noise-actor dose ablation.

Only the official actor loss and actor optimizer are updated. No environment
rollouts, critic updates, target updates, entropy updates, or replay additions
occur. Checkpoints are saved at every prespecified actor-update dose.
"""
import argparse
import datetime
import json
import random
import shutil
import time
import zipfile
from pathlib import Path

import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401
import gym
import numpy as np
import torch
from omegaconf import OmegaConf

from env_utils import ActionChunkWrapper, ObservationWrapperGym
from evaluate_dsrl_fixed import LoadableDSRL
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from train_dsrl_critic_continuation import (
    module_digest,
    optimizer_digest,
    replay_digest,
    scalar_digest,
    sha256,
)
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver(
    "now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--initial-replay", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--doses", type=int, nargs="+", required=True)
    parser.add_argument("--replay-buffer-size", type=int, default=200000)
    parser.add_argument("--log-every", type=int, default=10000)
    return parser.parse_args()


def state_digests(model):
    return {
        "actor": module_digest(model.actor),
        "action_critic": module_digest(model.critic),
        "action_critic_target": module_digest(model.critic_target),
        "noise_critic": module_digest(model.critic_noise),
        "entropy_coefficient": scalar_digest(model.log_ent_coef),
        "actor_optimizer": optimizer_digest(model.actor.optimizer),
        "action_critic_optimizer": optimizer_digest(model.critic.optimizer),
        "noise_critic_optimizer": optimizer_digest(model.critic_noise.optimizer),
        "entropy_optimizer": optimizer_digest(model.ent_coef_optimizer),
    }


def main():
    args = parse_args()
    doses = sorted(args.doses)
    if not doses or doses[0] < 1 or len(set(doses)) != len(doses):
        raise ValueError("Doses must be unique positive actor-update counts")
    if args.log_every < 1 or args.replay_buffer_size < 1:
        raise ValueError("Logging and replay-buffer sizes must be positive")

    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    checkpoint_path = Path(args.checkpoint).resolve()
    replay_path = Path(args.initial_replay).resolve()
    source_sha256 = sha256(checkpoint_path)
    replay_file_sha256 = sha256(replay_path)
    shutil.copy2(args.config, output_dir / "source_config.yaml")
    started = time.perf_counter()

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False

    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    cfg.seed = args.seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    base_policy = load_base_policy(cfg)

    def make_env():
        env = gym.make(cfg.env_name)
        env = ObservationWrapperGym(env, cfg.normalization_path)
        return ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)

    # The environment supplies spaces for checkpoint reconstruction only. It is
    # never reset or stepped, and therefore adds no training data.
    model_env = make_vec_env(make_env, n_envs=cfg.env.n_envs, vec_env_cls=DummyVecEnv)
    model = LoadableDSRL.load(
        str(checkpoint_path),
        env=model_env,
        device=cfg.device,
        custom_objects={"diffusion_policy": base_policy},
        diffusion_policy=base_policy,
        buffer_size=args.replay_buffer_size,
        tensorboard_log=str(output_dir),
        verbose=1,
    )

    replay_fields = (
        "observations",
        "actions",
        "next_observations",
        "rewards",
        "dones",
        "timeouts",
    )
    data = np.load(replay_path)
    pos = int(data["pos"])
    if pos < 1 or pos > args.replay_buffer_size:
        raise ValueError(f"Invalid replay position: {pos}")
    for name in replay_fields:
        target = getattr(model.replay_buffer, name)
        source = data[name]
        assert source.shape == target[:pos].shape, (name, source.shape, target[:pos].shape)
        target[:pos] = source
    model.replay_buffer.pos = pos
    model.replay_buffer.full = False
    model.replay_buffer.offline_steps = int(data["offline_steps"])

    before = state_digests(model)
    replay_before = replay_digest(model.replay_buffer)
    source_n_updates = int(model._n_updates)
    optimization_seed = args.seed + 7000
    random.seed(optimization_seed)
    np.random.seed(optimization_seed)
    torch.manual_seed(optimization_seed)

    model.policy.set_training_mode(True)
    model.critic_noise.set_training_mode(False)
    noise_requires_grad = [parameter.requires_grad for parameter in model.critic_noise.parameters()]
    for parameter in model.critic_noise.parameters():
        parameter.requires_grad_(False)
    # The official configuration uses a constant learning-rate schedule. Set it
    # directly because this offline ablation does not create SB3's training logger.
    for parameter_group in model.actor.optimizer.param_groups:
        parameter_group["lr"] = float(model.lr_schedule(1.0))

    if model.ent_coef_optimizer is not None and model.log_ent_coef is not None:
        ent_coef = torch.exp(model.log_ent_coef.detach())
    else:
        ent_coef = model.ent_coef_tensor.detach()

    checkpoints = {}
    recent_losses = []
    recent_log_probs = []
    recent_values = []
    updates_completed = 0
    try:
        for target_dose in doses:
            while updates_completed < target_dose:
                replay_data = model.replay_buffer.sample(
                    cfg.train.batch_size, env=model._vec_normalize_env
                )
                if model.use_sde:
                    model.actor.reset_noise()
                actions_pi, log_prob = model.actor.action_log_prob(replay_data.observations)
                log_prob = log_prob.reshape(-1, 1)
                q_values_pi = torch.cat(
                    model.critic_noise(replay_data.observations, actions_pi), dim=1
                )
                if model.critic_backup_combine_type == "min":
                    selected_q_pi, _ = torch.min(q_values_pi, dim=1, keepdim=True)
                elif model.critic_backup_combine_type == "mean":
                    selected_q_pi = torch.mean(q_values_pi, dim=1, keepdim=True)
                else:
                    raise ValueError(model.critic_backup_combine_type)
                actor_loss = (ent_coef * log_prob - selected_q_pi).mean()
                if not torch.isfinite(actor_loss):
                    raise FloatingPointError(f"Non-finite actor loss at update {updates_completed + 1}")
                model.actor.optimizer.zero_grad()
                actor_loss.backward()
                model.actor.optimizer.step()

                updates_completed += 1
                recent_losses.append(float(actor_loss.detach().cpu()))
                recent_log_probs.append(float(log_prob.detach().mean().cpu()))
                recent_values.append(float(selected_q_pi.detach().mean().cpu()))
                if updates_completed % args.log_every == 0:
                    print(json.dumps({
                        "seed": args.seed,
                        "actor_updates": updates_completed,
                        "next_dose": target_dose,
                        "recent_actor_loss": float(np.mean(recent_losses)),
                        "recent_log_prob": float(np.mean(recent_log_probs)),
                        "recent_noise_critic_value": float(np.mean(recent_values)),
                        "elapsed_seconds": time.perf_counter() - started,
                    }), flush=True)
                    recent_losses, recent_log_probs, recent_values = [], [], []

            checkpoint_stem = output_dir / f"actor_{target_dose}"
            model.save(str(checkpoint_stem))
            checkpoint_file = checkpoint_stem.with_suffix(".zip")
            with zipfile.ZipFile(checkpoint_file) as archive:
                corrupt_member = archive.testzip()
            if corrupt_member is not None:
                raise zipfile.BadZipFile(corrupt_member)
            checkpoints[str(target_dose)] = {
                "path": str(checkpoint_file),
                "sha256": sha256(checkpoint_file),
                "zip_corrupt_member": corrupt_member,
                "actor_digest": module_digest(model.actor),
            }
            print(json.dumps({
                "seed": args.seed,
                "saved_dose": target_dose,
                "checkpoint": checkpoints[str(target_dose)]["path"],
                "sha256": checkpoints[str(target_dose)]["sha256"],
            }), flush=True)
    finally:
        for parameter, required in zip(model.critic_noise.parameters(), noise_requires_grad):
            parameter.requires_grad_(required)

    after = state_digests(model)
    replay_after = replay_digest(model.replay_buffer)
    unchanged = {key: before[key] == after[key] for key in before}
    frozen = (
        "action_critic",
        "action_critic_target",
        "noise_critic",
        "entropy_coefficient",
        "action_critic_optimizer",
        "noise_critic_optimizer",
        "entropy_optimizer",
    )
    for key in frozen:
        assert unchanged[key], f"Actor-only optimization changed frozen state: {key}"
    assert not unchanged["actor"], "Actor did not change"
    assert not unchanged["actor_optimizer"], "Actor optimizer did not change"
    assert replay_before == replay_after, "Fixed replay buffer changed"
    assert int(model._n_updates) == source_n_updates, "Official critic update counter changed"
    assert sha256(checkpoint_path) == source_sha256, "Source checkpoint was modified"
    assert sha256(replay_path) == replay_file_sha256, "Source replay file was modified"

    result = {
        "scope": "Fixed-critic fixed-replay noise-actor gradient-dose ablation; no environment interaction",
        "mode": "actor_only_fixed_data",
        "seed": args.seed,
        "optimization_seed": optimization_seed,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": source_sha256,
        "source_cumulative_official_gradient_updates": source_n_updates,
        "final_cumulative_official_gradient_updates": int(model._n_updates),
        "official_critic_updates_added": int(model._n_updates) - source_n_updates,
        "actor_doses": [0] + doses,
        "actor_updates_completed": updates_completed,
        "batch_size": int(cfg.train.batch_size),
        "actor_learning_rate": float(cfg.train.actor_lr),
        "critic_backup_combine_type": model.critic_backup_combine_type,
        "entropy_coefficient": float(ent_coef.cpu()),
        "initial_replay_file": str(replay_path),
        "initial_replay_file_sha256": replay_file_sha256,
        "initial_buffer_size": int(model.replay_buffer.size()),
        "initial_replay_digest_before": replay_before,
        "initial_replay_digest_after": replay_after,
        "replay_unchanged": replay_before == replay_after,
        "new_environment_interactions": 0,
        "checkpoints": checkpoints,
        "module_and_optimizer_digests_before": before,
        "module_and_optimizer_digests_after": after,
        "unchanged": unchanged,
        "frozen": list(frozen) + ["replay_buffer"],
        "updated": ["actor", "actor_optimizer"],
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "actor_dose_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    model_env.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
