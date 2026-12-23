"""Stage-stratified sampling from a single circular DDPG replay buffer."""

import numpy as np
import torch

from .core import Replay


class StageReplay(Replay):
    """Before-action counts 0..3, 4..5, >=6. The landing transition stays in its source bin."""

    def __init__(self, capacity, obs_dim, act_dim, quotas=(48, 48, 32)):
        if (
            capacity <= 0
            or len(quotas) != 3
            or any(int(q) != q or q < 0 for q in quotas)
            or sum(quotas) == 0
        ):
            raise ValueError(
                "Need positive capacity and three nonnegative quotas with positive sum"
            )
        super().__init__(capacity, obs_dim, act_dim)
        self.quotas = np.array(quotas, dtype=np.int64)
        self.stage = np.full(capacity, -1, dtype=np.int8)
        self.transfers = np.zeros(capacity, dtype=np.int32)
        # Dense per-stage index sets with reverse positions for constant-time removal.
        self.bins = np.full((3, capacity), -1, dtype=np.int64)
        self.pos = np.empty(capacity, dtype=np.int64)
        self.sizes = np.zeros(3, dtype=np.int64)
        self.drawn = np.zeros(3, dtype=np.int64)
        self.batches = self.fallbacks = 0

    def add(self, state, action, reward, next_state, terminated, *, transfers):
        if transfers < 0 or int(transfers) != transfers:
            raise ValueError("transfers must be a nonnegative count")
        slot = self.count % self.capacity
        old = self.stage[slot]
        if old >= 0:
            self.sizes[old] -= 1
            moved = self.bins[old, self.sizes[old]]
            self.bins[old, self.pos[slot]] = moved
            self.pos[moved] = self.pos[slot]
        new = 0 if transfers < 4 else 1 if transfers < 6 else 2
        self.transfers[slot] = transfers
        self.stage[slot] = new
        self.bins[new, self.sizes[new]] = slot
        self.pos[slot] = self.sizes[new]
        self.sizes[new] += 1
        super().add(state, action, reward, next_state, terminated)

    def indices(self, rng):
        if self.count == 0:
            raise ValueError("Cannot draw from empty replay")
        # Keep sampling with replacement, just as in the uniform control.
        # For sparse bins cap draws at occupancy, redirect deficit to largest bin.
        q = np.minimum(self.sizes, self.quotas)
        missing = int(self.quotas.sum() - q.sum())
        if missing:
            self.fallbacks += 1
            q[np.argmax(self.sizes)] += missing
        idx = np.concatenate(
            [
                self.bins[k, rng.integers(self.sizes[k], size=n)]
                for k, n in enumerate(q)
                if n
            ]
        )
        self.drawn += np.bincount(self.stage[idx], minlength=3)
        self.batches += 1
        return idx

    def sample(self, rng, size=128):
        if size != self.quotas.sum():
            raise ValueError("Batch size must match sum of stage quotas")
        idx = self.indices(rng)
        return [torch.from_numpy(array[idx]) for array in self.arrays]
