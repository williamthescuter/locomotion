"""Evaluation-only environment wrappers with verified Gym seed propagation."""

from env_utils import ObservationWrapperGym


class FixedSeedObservationWrapperGym(ObservationWrapperGym):
    """Honor Gym 0.22's per-environment RNG instead of only seeding global NumPy.

    The official DSRL observation wrapper's seed() method calls np.random.seed(),
    while Walker2d samples its initial state from raw_env.np_random. This subclass
    passes the seed directly to raw_env.reset(seed=...). It changes evaluation
    reproducibility only and does not alter observations, actions, or training.
    """

    def __init__(self, env, normalization_path, fixed_seed):
        super().__init__(env, normalization_path)
        self.fixed_seed = int(fixed_seed)

    def reset(self, seed=None, **kwargs):
        # SB3's make_vec_env(seed=None) generates a random seed and passes it here.
        # This evaluation wrapper deliberately keeps the episode's assigned seed.
        del kwargs
        del seed
        raw_obs = self.env.reset(seed=self.fixed_seed)
        return self.normalize_obs(raw_obs)
