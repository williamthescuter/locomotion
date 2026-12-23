"""Fixed-replay official joint DSRL-NA gradient-dose continuation.

The unmodified official DSRL.train path updates actor, action critic, target
critic, noise critic and entropy state. No environment reset, rollout or replay
addition occurs. Checkpoints are saved at prespecified actor-update doses.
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
from train_dsrl_actor_dose import state_digests
from train_dsrl_critic_continuation import replay_digest, sha256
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
    parser.add_argument("--log-every", type=int, default=1000)
    return parser.parse_args()


def main():
    args = parse_args()
    main_steps = 20
    noise_critic_steps = 10
    doses = sorted(args.doses)
    if (
        not doses
        or doses[0] < 1
        or len(set(doses)) != len(doses)
        or any(dose % main_steps != 0 for dose in doses)
    ):
        raise ValueError(f"Doses must be unique positive multiples of {main_steps}")
    if args.log_every < main_steps or args.log_every % main_steps != 0:
        raise ValueError(f"--log-every must be a positive multiple of {main_steps}")
    if args.replay_buffer_size < 1:
        raise ValueError("Replay-buffer size must be positive")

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
    # Official DSRL.train records losses and learning rates through SB3's logger.
    # Offline checkpoint loading does not create one automatically.
    from stable_baselines3.common.logger import configure
    model.set_logger(configure(folder=str(output_dir), format_strings=[]))
    if model.gradient_steps != main_steps:
        raise ValueError(f"Expected official gradient_steps={main_steps}, got {model.gradient_steps}")
    if model.noise_critic_grad_steps != noise_critic_steps:
        raise ValueError(
            f"Expected noise_critic_grad_steps={noise_critic_steps}, got {model.noise_critic_grad_steps}"
        )
    if model.actor_gradient_steps >= 0:
        raise ValueError("This dose mapping requires one actor update per main gradient step")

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
    # The actor-only ablation used the constant schedule value at progress 1.0.
    # Keep the same convention in this matched fixed-replay joint control.
    model._current_progress_remaining = 1.0

    checkpoints = {}
    updates_completed = 0
    for target_dose in doses:
        while updates_completed < target_dose:
            # Official implementation: 20 main actor/action-critic updates,
            # target updates, entropy updates, then 10 noise-critic updates.
            model.train(gradient_steps=main_steps, batch_size=cfg.train.batch_size)
            updates_completed += main_steps
            expected_total = source_n_updates + updates_completed
            assert int(model._n_updates) == expected_total
            if updates_completed % args.log_every == 0 or updates_completed == target_dose:
                values = model.logger.name_to_value
                print(json.dumps({
                    "seed": args.seed,
                    "joint_actor_updates": updates_completed,
                    "next_dose": target_dose,
                    "official_critic_updates_added": int(model._n_updates) - source_n_updates,
                    "recent_actor_loss": values.get("train/actor_loss"),
                    "recent_action_critic_loss": values.get("train/critic_loss"),
                    "recent_noise_critic_loss": values.get("train/noise_critic_loss"),
                    "recent_entropy_coefficient": values.get("train/ent_coef"),
                    "elapsed_seconds": time.perf_counter() - started,
                }), flush=True)

        checkpoint_stem = output_dir / f"joint_{target_dose}"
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
            "actor_digest": state_digests(model)["actor"],
            "action_critic_digest": state_digests(model)["action_critic"],
            "noise_critic_digest": state_digests(model)["noise_critic"],
        }
        print(json.dumps({
            "seed": args.seed,
            "saved_dose": target_dose,
            "checkpoint": checkpoints[str(target_dose)]["path"],
            "sha256": checkpoints[str(target_dose)]["sha256"],
        }), flush=True)

    after = state_digests(model)
    replay_after = replay_digest(model.replay_buffer)
    unchanged = {key: before[key] == after[key] for key in before}
    expected_updated = (
        "actor",
        "action_critic",
        "action_critic_target",
        "noise_critic",
        "entropy_coefficient",
        "actor_optimizer",
        "action_critic_optimizer",
        "noise_critic_optimizer",
        "entropy_optimizer",
    )
    for key in expected_updated:
        assert not unchanged[key], f"Joint optimization did not change: {key}"
    assert replay_before == replay_after, "Fixed replay buffer changed"
    assert int(model._n_updates) == source_n_updates + updates_completed
    assert sha256(checkpoint_path) == source_sha256, "Source checkpoint was modified"
    assert sha256(replay_path) == replay_file_sha256, "Source replay file was modified"

    result = {
        "scope": "Official joint DSRL gradient-dose ablation on fixed replay; no environment interaction",
        "mode": "joint_official_fixed_data",
        "seed": args.seed,
        "optimization_seed": optimization_seed,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": source_sha256,
        "source_cumulative_official_gradient_updates": source_n_updates,
        "final_cumulative_official_gradient_updates": int(model._n_updates),
        "official_action_critic_updates_added": updates_completed,
        "actor_updates_completed": updates_completed,
        "noise_critic_updates_added": (updates_completed // main_steps) * noise_critic_steps,
        "main_gradient_steps_per_train_call": main_steps,
        "noise_critic_gradient_steps_per_train_call": noise_critic_steps,
        "actor_doses": [0] + doses,
        "batch_size": int(cfg.train.batch_size),
        "critic_backup_combine_type": model.critic_backup_combine_type,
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
        "updated": list(expected_updated),
        "frozen": ["replay_buffer"],
        "training_path": "Unmodified official DSRL.train loss, optimizers and target updates",
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "joint_dose_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    model_env.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
