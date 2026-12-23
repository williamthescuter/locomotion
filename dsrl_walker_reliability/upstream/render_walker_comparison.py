"""Render a paired Walker2d qualitative comparison without changing checkpoints."""

import argparse
import datetime
import json
import random
from pathlib import Path

import cv2
import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401
import gym
import numpy as np
import torch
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
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--actor-checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--env-seed", type=int, required=True)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--fps", type=int, default=25)
    return parser.parse_args()


def fit_panel(frame, size=480):
    frame = np.asarray(frame)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Unexpected RGB frame shape: {frame.shape}")
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    h, w = frame.shape[:2]
    scale = min(size / w, size / h)
    resized = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y = (size - resized.shape[0]) // 2
    x = (size - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    OmegaConf.resolve(cfg)
    base_policy = load_base_policy(cfg)

    def make_env():
        def factory():
            raw_env = gym.make(cfg.env_name)
            normalized_env = FixedSeedObservationWrapperGym(
                raw_env, cfg.normalization_path, fixed_seed=args.env_seed
            )
            return ActionChunkWrapper(
                normalized_env,
                cfg,
                max_episode_steps=cfg.env.max_episode_steps,
            )
        return factory

    def load_model(path):
        model_env = make_vec_env(make_env(), n_envs=1, vec_env_cls=DummyVecEnv)
        model = LoadableDSRL.load(
            path,
            env=model_env,
            device=cfg.device,
            custom_objects={"diffusion_policy": base_policy},
            diffusion_policy=base_policy,
            buffer_size=1000,
        )
        model.policy.set_training_mode(False)
        model.critic_noise.set_training_mode(False)
        model_env.close()
        return model

    def rollout(model):
        env = make_vec_env(make_env(), n_envs=1, vec_env_cls=DummyVecEnv)
        obs = env.reset()
        random.seed(args.policy_seed)
        np.random.seed(args.policy_seed)
        torch.manual_seed(args.policy_seed)
        history = []
        episode_return = 0.0
        raw_steps = 0
        terminated = False
        with torch.no_grad():
            frame = env.envs[0].env.env.env.render(mode="rgb_array")
            history.append({"frame": fit_panel(frame), "return": 0.0, "steps": 0, "done": False})
            max_blocks = int(np.ceil(cfg.env.max_episode_steps / cfg.act_steps))
            for _ in range(max_blocks):
                action, _ = model.predict_diffused(obs, deterministic=False)
                obs, reward, done, _ = env.step(action)
                episode_return += float(reward[0])
                raw_steps += int(cfg.act_steps)
                terminated = bool(done[0])
                frame = env.envs[0].env.env.env.render(mode="rgb_array")
                history.append({
                    "frame": fit_panel(frame),
                    "return": episode_return,
                    "steps": raw_steps,
                    "done": terminated and raw_steps < cfg.env.max_episode_steps,
                })
                if terminated:
                    break
        env.close()
        return history

    source = rollout(load_model(args.source_checkpoint))
    actor = rollout(load_model(args.actor_checkpoint))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (960, 550)
    )
    if not writer.isOpened():
        raise RuntimeError("Could not open MP4 writer")

    last_combined = None
    for index in range(max(len(source), len(actor))):
        records = []
        for history, label in ((source, "SOURCE  |  K=1"), (actor, "ACTOR 200k  |  K=1")):
            record = history[min(index, len(history) - 1)]
            records.append((record, label, index >= len(history)))
        combined = np.zeros((550, 960, 3), dtype=np.uint8)
        combined[:70] = (28, 32, 31)
        for panel_index, (record, label, frozen) in enumerate(records):
            x = panel_index * 480
            combined[70:, x:x + 480] = record["frame"]
            status = "EARLY TERMINATION" if record["done"] else ("COMPLETE" if record["steps"] >= cfg.env.max_episode_steps else "RUNNING")
            text = f"{label}   R={record['return']:.0f}   steps={record['steps']}"
            cv2.putText(combined, text, (x + 12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 245, 240), 1, cv2.LINE_AA)
            color = (90, 170, 235) if record["done"] else (150, 210, 170)
            cv2.putText(combined, status, (x + 12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 1, cv2.LINE_AA)
            if frozen:
                cv2.putText(combined, "Final state held for comparison", (x + 12, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (80, 80, 220), 1, cv2.LINE_AA)
        writer.write(cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
        last_combined = combined
    writer.release()

    poster = output.with_name(output.stem + "_poster.png")
    cv2.imwrite(str(poster), cv2.cvtColor(last_combined, cv2.COLOR_RGB2BGR))
    metadata = {
        "environment": cfg.env_name,
        "training_seed": cfg.seed,
        "env_seed": args.env_seed,
        "policy_seed": args.policy_seed,
        "selection": "Illustrative case selected after the confirmatory metrics were fixed; never used for quantitative estimates.",
        "source": {
            "checkpoint_sha256": sha256(args.source_checkpoint),
            "return": source[-1]["return"],
            "raw_steps": source[-1]["steps"],
            "early_termination": source[-1]["done"],
        },
        "actor_200k": {
            "checkpoint_sha256": sha256(args.actor_checkpoint),
            "return": actor[-1]["return"],
            "raw_steps": actor[-1]["steps"],
            "early_termination": actor[-1]["done"],
        },
        "fps": args.fps,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    print(f"saved={output}")
    print(f"poster={poster}")


if __name__ == "__main__":
    main()
