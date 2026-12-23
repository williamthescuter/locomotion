"""Save a short deterministic policy trace to localize replay differences."""

import argparse
import datetime
import random

import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401
import gym
import numpy as np
import torch
from omegaconf import OmegaConf

from env_utils import ActionChunkWrapper
from eval_env_utils import FixedSeedObservationWrapperGym
from evaluate_dsrl_fixed import LoadableDSRL
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv
from utils import load_base_policy

OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("now", lambda pattern: datetime.datetime.now().strftime(pattern), replace=True)

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--device", default="cuda:0")
parser.add_argument("--steps", type=int, default=5)
args = parser.parse_args()

cfg = OmegaConf.load(args.config)
cfg.device = args.device
OmegaConf.resolve(cfg)
base_policy = load_base_policy(cfg)


def make_env():
    raw_env = gym.make(cfg.env_name)
    normalized = FixedSeedObservationWrapperGym(raw_env, cfg.normalization_path, fixed_seed=10000)
    return ActionChunkWrapper(normalized, cfg, max_episode_steps=cfg.env.max_episode_steps)


env = make_vec_env(make_env, n_envs=1, vec_env_cls=DummyVecEnv)
model = LoadableDSRL.load(
    args.checkpoint,
    env=env,
    device=cfg.device,
    custom_objects={"diffusion_policy": base_policy},
    diffusion_policy=base_policy,
    buffer_size=1000,
)
model.policy.set_training_mode(False)
model.critic_noise.set_training_mode(False)

obs = env.reset()
random.seed(20000)
np.random.seed(20000)
torch.manual_seed(20000)
observations = [obs.copy()]
actions = []
rewards = []
with torch.no_grad():
    for _ in range(args.steps):
        action, _ = model.predict_diffused(obs, deterministic=True)
        obs, reward, done, info = env.step(action)
        actions.append(action.copy())
        observations.append(obs.copy())
        rewards.append(reward.copy())
        if bool(done[0]):
            break
env.close()
np.savez(
    args.output,
    observations=np.concatenate(observations, axis=0),
    actions=np.concatenate(actions, axis=0),
    rewards=np.concatenate(rewards, axis=0),
)
print("first_observation=", observations[0].tolist())
print("first_action=", actions[0].tolist())
print("saved=", args.output)
