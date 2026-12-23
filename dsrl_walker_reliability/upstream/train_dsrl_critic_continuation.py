"""Continue a saved DSRL-NA checkpoint with joint or action-critic-only updates.

The critic-only path preserves the official DSRL.train implementation and random
number consumption. Only actor, entropy, and noise-critic optimizer step calls
are replaced by no-ops; action-critic and target-critic updates are unchanged.
"""
import argparse
import contextlib
import copy
import datetime
import hashlib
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

from env_utils import ActionChunkWrapper, DiffusionPolicyEnvWrapper, ObservationWrapperGym
from evaluate_dsrl_fixed import LoadableDSRL
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from utils import LoggingCallback, collect_rollouts, load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def update_digest(digest, value):
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            digest.update(str(key).encode())
            update_digest(digest, value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            update_digest(digest, item)
    else:
        digest.update(repr(value).encode())


def module_digest(module):
    digest = hashlib.sha256()
    update_digest(digest, module.state_dict())
    return digest.hexdigest()


def optimizer_digest(optimizer):
    if optimizer is None:
        return None
    digest = hashlib.sha256()
    update_digest(digest, optimizer.state_dict())
    return digest.hexdigest()


def scalar_digest(tensor):
    digest = hashlib.sha256()
    update_digest(digest, tensor)
    return digest.hexdigest()


def replay_digest(buffer):
    digest = hashlib.sha256()
    size = buffer.size()
    digest.update(str(size).encode())
    for name in ("observations", "actions", "next_observations", "rewards", "dones", "timeouts"):
        if not hasattr(buffer, name):
            continue
        array = getattr(buffer, name)[:size]
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(str(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


@contextlib.contextmanager
def disabled_optimizer_steps(optimizers):
    originals = [(optimizer, optimizer.step) for optimizer in optimizers if optimizer is not None]

    def no_op_step(*args, **kwargs):
        return None

    try:
        for optimizer, _ in originals:
            optimizer.step = no_op_step
        yield
    finally:
        for optimizer, original_step in originals:
            optimizer.step = original_step


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["critic_only", "joint"], required=True)
    parser.add_argument("--extra-timesteps", type=int, default=20000)
    parser.add_argument("--init-rollout-steps", type=int, default=2001)
    parser.add_argument("--initial-replay-in", default=None)
    parser.add_argument("--initial-replay-out", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--save-freq", type=int, default=1250)
    parser.add_argument("--replay-buffer-size", type=int, default=200000)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.extra_timesteps < 1 or args.init_rollout_steps < 1:
        raise ValueError("Training and initial rollout steps must be positive")
    output_dir = Path(args.output_dir).resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {output_dir}")
    output_dir.mkdir(parents=True)
    checkpoint_path = Path(args.checkpoint).resolve()
    source_sha256 = sha256(checkpoint_path)
    shutil.copy2(args.config, output_dir / "source_config.yaml")
    started = time.perf_counter()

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

    env = make_vec_env(make_env, n_envs=cfg.env.n_envs, vec_env_cls=SubprocVecEnv)
    if cfg.algorithm == "dsrl_sac":
        env = DiffusionPolicyEnvWrapper(env, cfg, base_policy)
    env.seed(args.seed + 1)
    model = LoadableDSRL.load(
        str(checkpoint_path),
        env=env,
        device=cfg.device,
        custom_objects={"diffusion_policy": base_policy},
        diffusion_policy=base_policy,
        buffer_size=args.replay_buffer_size,
        tensorboard_log=str(output_dir),
        verbose=1,
    )

    frozen_optimizers = [model.actor.optimizer, model.critic_noise.optimizer]
    if model.ent_coef_optimizer is not None:
        frozen_optimizers.append(model.ent_coef_optimizer)
    source_n_updates = int(model._n_updates)
    before = {
        "actor": module_digest(model.actor),
        "action_critic": module_digest(model.critic),
        "action_critic_target": module_digest(model.critic_target),
        "noise_critic": module_digest(model.critic_noise),
        "entropy_coefficient": scalar_digest(model.log_ent_coef),
        "actor_optimizer": optimizer_digest(model.actor.optimizer),
        "noise_critic_optimizer": optimizer_digest(model.critic_noise.optimizer),
        "entropy_optimizer": optimizer_digest(model.ent_coef_optimizer),
    }

    # Use one shared initial replay for both arms; independent GPU/parallel
    # collections are not guaranteed to be bit-exact.
    replay_fields = ("observations", "actions", "next_observations", "rewards", "dones", "timeouts")
    if args.initial_replay_in:
        replay_path = Path(args.initial_replay_in).resolve()
        data = np.load(replay_path)
        pos = int(data["pos"])
        assert pos == args.init_rollout_steps
        for name in replay_fields:
            target = getattr(model.replay_buffer, name)
            source = data[name]
            assert source.shape == target[:pos].shape, (name, source.shape, target[:pos].shape)
            target[:pos] = source
        model.replay_buffer.pos = pos
        model.replay_buffer.full = False
        model.replay_buffer.offline_steps = int(data["offline_steps"])
        initial_replay_origin = str(replay_path)
    else:
        random.seed(args.seed + 1000)
        np.random.seed(args.seed + 1000)
        torch.manual_seed(args.seed + 1000)
        collect_rollouts(model, env, args.init_rollout_steps, base_policy, cfg)
        initial_replay_origin = "fresh_collection"
        if args.initial_replay_out:
            replay_path = Path(args.initial_replay_out).resolve()
            pos = model.replay_buffer.size()
            np.savez_compressed(
                replay_path,
                **{name: getattr(model.replay_buffer, name)[:pos] for name in replay_fields},
                pos=np.int64(pos),
                offline_steps=np.int64(model.replay_buffer.offline_steps),
            )
            initial_replay_origin = str(replay_path)
    initial_buffer_size = model.replay_buffer.size()
    initial_replay_sha256 = replay_digest(model.replay_buffer)

    # Match RNG and environment reset state after the shared replay is loaded.
    random.seed(args.seed + 2000)
    np.random.seed(args.seed + 2000)
    torch.manual_seed(args.seed + 2000)
    env.seed(args.seed + 2001)

    checkpoint_callback = CheckpointCallback(
        save_freq=args.save_freq,
        save_path=str(output_dir / "checkpoint"),
        name_prefix="continuation",
        save_replay_buffer=False,
        save_vecnormalize=False,
    )
    logging_callback = LoggingCallback(
        action_chunk=cfg.act_steps,
        eval_episodes=0,
        eval_freq=max(args.extra_timesteps + 1, 1000000),
        log_freq=int(cfg.env.max_episode_steps / cfg.act_steps),
        use_wandb=False,
        num_train_env=cfg.env.n_envs,
        algorithm=cfg.algorithm,
        max_steps=int(cfg.env.max_episode_steps / cfg.act_steps),
        deterministic_eval=False,
    )
    context = disabled_optimizer_steps(frozen_optimizers) if args.mode == "critic_only" else contextlib.nullcontext()
    with context:
        model.learn(
            total_timesteps=args.extra_timesteps,
            log_interval=1,
            callback=[checkpoint_callback, logging_callback],
            reset_num_timesteps=True,
        )
    model.logger.dump(step=model.num_timesteps)

    final_path = output_dir / "checkpoint" / "final.zip"
    model.save(str(final_path.with_suffix("")))
    with zipfile.ZipFile(final_path) as archive:
        corrupt_member = archive.testzip()
    after = {
        "actor": module_digest(model.actor),
        "action_critic": module_digest(model.critic),
        "action_critic_target": module_digest(model.critic_target),
        "noise_critic": module_digest(model.critic_noise),
        "entropy_coefficient": scalar_digest(model.log_ent_coef),
        "actor_optimizer": optimizer_digest(model.actor.optimizer),
        "noise_critic_optimizer": optimizer_digest(model.critic_noise.optimizer),
        "entropy_optimizer": optimizer_digest(model.ent_coef_optimizer),
    }
    unchanged = {key: before[key] == after[key] for key in before}
    if args.mode == "critic_only":
        for key in ("actor", "noise_critic", "entropy_coefficient", "actor_optimizer", "noise_critic_optimizer", "entropy_optimizer"):
            assert unchanged[key], f"Critic-only mode changed frozen state: {key}"
        assert not unchanged["action_critic"], "Action critic did not change"
        assert not unchanged["action_critic_target"], "Action critic target did not change"
    else:
        assert not unchanged["actor"], "Joint mode did not change actor"
        assert not unchanged["action_critic"], "Joint mode did not change action critic"
        assert not unchanged["noise_critic"], "Joint mode did not change noise critic"
    assert sha256(checkpoint_path) == source_sha256, "Source checkpoint was modified"

    result = {
        "scope": "Matched continuation from one saved 400k DSRL checkpoint",
        "mode": args.mode,
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": source_sha256,
        "final_checkpoint": str(final_path),
        "final_checkpoint_sha256": sha256(final_path),
        "final_zip_corrupt_member": corrupt_member,
        "seed": args.seed,
        "parallel_environments": cfg.env.n_envs,
        "action_chunk_steps": cfg.act_steps,
        "initial_rollout_vector_calls": args.init_rollout_steps,
        "initial_buffer_size": initial_buffer_size,
        "initial_replay_sha256": initial_replay_sha256,
        "initial_replay_origin": initial_replay_origin,
        "requested_extra_summed_transitions": args.extra_timesteps,
        "actual_extra_summed_transitions": int(model.num_timesteps),
        "actual_extra_raw_environment_steps": int(model.num_timesteps * cfg.act_steps),
        "initial_raw_environment_steps": int(args.init_rollout_steps * cfg.env.n_envs * cfg.act_steps),
        "source_cumulative_gradient_updates": source_n_updates,
        "extra_critic_gradient_updates": int(model._n_updates - source_n_updates),
        "final_cumulative_gradient_updates": int(model._n_updates),
        "train_freq": int(model.train_freq.value) if hasattr(model.train_freq, "value") else str(model.train_freq),
        "gradient_steps_per_training_call": int(model.gradient_steps),
        "noise_critic_grad_steps_computed": int(model.noise_critic_grad_steps),
        "replay_buffer_size": args.replay_buffer_size,
        "module_and_optimizer_digests_before": before,
        "module_and_optimizer_digests_after": after,
        "unchanged": unchanged,
        "frozen_by_no_op_optimizer_step_in_critic_only": [
            "actor", "noise_critic", "entropy_coefficient",
            "actor_optimizer", "noise_critic_optimizer", "entropy_optimizer",
        ],
        "action_critic_training_path": "Unmodified official DSRL.train loss, optimizer and polyak target update",
        "elapsed_seconds": time.perf_counter() - started,
    }
    (output_dir / "continuation_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    env.close()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
