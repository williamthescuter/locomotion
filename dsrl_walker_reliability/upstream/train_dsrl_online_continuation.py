"""Official online DSRL continuation with fresh rollouts and matched update doses."""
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
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure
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
    parser.add_argument("--total-new-steps", type=int, required=True)
    parser.add_argument("--checkpoint-new-steps", type=int, nargs="+", required=True)
    parser.add_argument("--replay-buffer-size", type=int, default=200000)
    parser.add_argument("--log-every", type=int, default=4000)
    return parser.parse_args()


def main():
    args = parse_args()
    main_steps = 20
    noise_critic_steps = 10
    doses = sorted(args.checkpoint_new_steps)
    if args.total_new_steps < 1 or not doses or doses[-1] != args.total_new_steps:
        raise ValueError("Checkpoint doses must end at --total-new-steps")
    if len(set(doses)) != len(doses) or any(dose < 1 for dose in doses):
        raise ValueError("Checkpoint doses must be unique positive integers")
    if args.log_every < 1:
        raise ValueError("--log-every must be positive")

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

    model_env = make_vec_env(make_env, n_envs=cfg.env.n_envs, vec_env_cls=DummyVecEnv)
    online_environment_seed = args.seed + 20000
    model_env.seed(online_environment_seed)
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
    model.set_logger(configure(folder=str(output_dir), format_strings=["stdout"]))
    if model.gradient_steps != main_steps or model.noise_critic_grad_steps != noise_critic_steps:
        raise ValueError("Official update ratio changed")
    if model.train_freq.frequency != cfg.train.train_freq:
        raise ValueError("Official train frequency changed")

    replay_fields = ("observations", "actions", "next_observations", "rewards", "dones", "timeouts")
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
    initial_replay_digest = replay_digest(model.replay_buffer)
    initial_replay_size = model.replay_buffer.size()
    initial_num_timesteps = int(model.num_timesteps)
    source_n_updates = int(model._n_updates)
    optimization_seed = args.seed + 7000
    random.seed(optimization_seed)
    np.random.seed(optimization_seed)
    torch.manual_seed(optimization_seed)

    class OnlineDoseCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.saved = set()

        def _on_step(self):
            new_steps = int(self.model.num_timesteps) - initial_num_timesteps
            if new_steps % args.log_every == 0:
                print(json.dumps({
                    "seed": args.seed,
                    "new_transitions": new_steps,
                    "target_new_transitions": args.total_new_steps,
                    "actor_updates_added": int(self.model._n_updates) - source_n_updates,
                    "replay_size": self.model.replay_buffer.size(),
                    "elapsed_seconds": time.perf_counter() - started,
                }), flush=True)
            for dose in doses[:-1]:
                if new_steps >= dose and dose not in self.saved:
                    self.model.save(str(output_dir / f"online_{dose}"))
                    self.saved.add(dose)
                    print(json.dumps({"saved_new_transitions": dose}), flush=True)
            return True

    model.learn(
        total_timesteps=args.total_new_steps,
        log_interval=1,
        callback=OnlineDoseCallback(),
        reset_num_timesteps=False,
    )
    model.save(str(output_dir / f"online_{args.total_new_steps}"))

    actual_new_steps = int(model.num_timesteps) - initial_num_timesteps
    # This replay stores one vector entry per vec-env step. With n_envs=4,
    # each added entry contains four raw environment transitions.
    actual_new_vector_entries = model.replay_buffer.size() - initial_replay_size
    actual_new_replay = actual_new_vector_entries * cfg.env.n_envs
    updates_added = int(model._n_updates) - source_n_updates
    expected_updates = (args.total_new_steps // (cfg.train.train_freq * cfg.env.n_envs)) * main_steps
    assert actual_new_steps == args.total_new_steps, (actual_new_steps, args.total_new_steps)
    assert actual_new_replay == args.total_new_steps, (actual_new_replay, args.total_new_steps)
    # Continuing from a saved timestep can shift the first train call by one
    # schedule interval. The official path may therefore differ by one 20-step call.
    assert abs(updates_added - expected_updates) <= main_steps, (updates_added, expected_updates)
    assert sha256(checkpoint_path) == source_sha256
    assert sha256(replay_path) == replay_file_sha256

    checkpoints = {}
    for dose in doses:
        checkpoint_file = output_dir / f"online_{dose}.zip"
        assert checkpoint_file.is_file(), checkpoint_file
        with zipfile.ZipFile(checkpoint_file) as archive:
            corrupt_member = archive.testzip()
        assert corrupt_member is None
        checkpoints[str(dose)] = {
            "path": str(checkpoint_file),
            "sha256": sha256(checkpoint_file),
            "expected_actor_updates_added": (dose // (cfg.train.train_freq * cfg.env.n_envs)) * main_steps,
            "zip_corrupt_member": corrupt_member,
        }

    replay_output = output_dir / "online_replay.npz"
    replay_payload = {
        name: getattr(model.replay_buffer, name)[:model.replay_buffer.size()].copy()
        for name in replay_fields
    }
    replay_payload["pos"] = np.asarray(model.replay_buffer.pos)
    replay_payload["offline_steps"] = np.asarray(model.replay_buffer.offline_steps)
    np.savez(replay_output, **replay_payload)
    after = state_digests(model)
    unchanged = {key: before[key] == after[key] for key in before}
    result = {
        "scope": "Official online DSRL continuation with fresh environment transitions",
        "mode": "joint_official_online_fresh_data",
        "seed": args.seed,
        "optimization_seed": optimization_seed,
        "online_environment_seed": online_environment_seed,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": source_sha256,
        "initial_replay_file": str(replay_path),
        "initial_replay_file_sha256": replay_file_sha256,
        "initial_replay_digest": initial_replay_digest,
        "initial_replay_size": initial_replay_size,
        "initial_num_timesteps": initial_num_timesteps,
        "final_num_timesteps": int(model.num_timesteps),
        "new_environment_transitions": actual_new_steps,
        "new_replay_transitions": actual_new_replay,
        "final_replay_size": model.replay_buffer.size(),
        "final_replay_digest": replay_digest(model.replay_buffer),
        "online_replay_file": str(replay_output),
        "online_replay_file_sha256": sha256(replay_output),
        "source_cumulative_official_gradient_updates": source_n_updates,
        "actor_updates_added": updates_added,
        "expected_actor_updates_added": expected_updates,
        "noise_critic_updates_added": (updates_added // main_steps) * noise_critic_steps,
        "main_gradient_steps_per_train_call": main_steps,
        "noise_critic_gradient_steps_per_train_call": noise_critic_steps,
        "checkpoints": checkpoints,
        "module_and_optimizer_digests_before": before,
        "module_and_optimizer_digests_after": after,
        "unchanged": unchanged,
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "online_continuation_manifest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    model_env.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
