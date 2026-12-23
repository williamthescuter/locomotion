"""Verify that evaluation seeds reach Walker2d's own Gym random generator."""

import d4rl  # noqa: F401
import d4rl.gym_mujoco  # noqa: F401
import gym
import numpy as np

from eval_env_utils import FixedSeedObservationWrapperGym

NORMALIZATION = "./dppo/log/gym/walker2d-medium-v2/normalization.npz"


def initial_observation(seed):
    raw_env = gym.make("walker2d-medium-v2")
    env = FixedSeedObservationWrapperGym(raw_env, NORMALIZATION, fixed_seed=seed)
    observation = env.reset()
    raw_env.close()
    return observation


first = initial_observation(10000)
repeat = initial_observation(10000)
different = initial_observation(10001)
print("same_seed_max_abs_difference=", float(np.max(np.abs(first - repeat))))
print("different_seed_max_abs_difference=", float(np.max(np.abs(first - different))))
assert np.array_equal(first, repeat), "Same seed did not reproduce the initial state"
assert not np.array_equal(first, different), "Different seeds produced identical initial states"
print("EVALUATION SEED PROPAGATION PASSED")
