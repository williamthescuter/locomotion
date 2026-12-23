"""DDPG networks, replay storage and a contact-aware Humanoid-v5 wrapper."""

import copy

import gymnasium as gym
import mujoco
import numpy as np
import torch
from torch import nn

ENV_ID = "Humanoid-v5"


class AlternatingLanding(gym.Wrapper):
    def __init__(self, env, bonus):
        super().__init__(env)
        self.bonus = bonus
        model = self.unwrapped.model
        self.floor = model.geom("floor").id
        self.feet = [model.geom(name).id for name in ("left_foot", "right_foot")]
        self.min_load = 0.25 * model.body_mass.sum() * abs(model.opt.gravity[2])

    def reset(self, **kwargs):
        self.support = None
        self.lifted = False
        self.landings = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, end, timeout, info = self.env.step(action)
        model, data = self.unwrapped.model, self.unwrapped.data
        loads = [0.0, 0.0]
        force = np.zeros(6)
        for i, contact in enumerate(data.contact):
            if contact.geom1 != self.floor and contact.geom2 != self.floor:
                continue
            foot = contact.geom2 if contact.geom1 == self.floor else contact.geom1
            if foot in self.feet:
                mujoco.mj_contactForce(model, data, i, force)
                vertical = contact.frame.reshape(3, 3)[:, 2] @ force[:3]
                loads[self.feet.index(foot)] += (
                    vertical if contact.geom1 == self.floor else -vertical
                )
        earned = 0.0
        if self.support is None:
            if max(loads) >= self.min_load:
                self.support = int(np.argmax(loads))
        else:
            side = 1 - self.support
            foot = self.feet[side]
            gap = data.geom_xpos[foot, 2] - model.geom_size[foot, 0]
            if gap > 0.02:
                self.lifted = True
            elif loads[side] >= self.min_load and self.lifted:
                lead = (
                    data.geom_xpos[foot, 0] - data.geom_xpos[self.feet[self.support], 0]
                )
                if lead >= 0.05 and not end:
                    self.support = side
                    self.landings += 1
                    earned = self.bonus
                self.lifted = False
        info["alternating_landings"] = self.landings
        info["reward_landing"] = earned
        return obs, reward + earned, end, timeout, info


class Actor(nn.Module):
    """Return normalized motor commands in [-1, 1]."""

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, act_dim),
            nn.Tanh(),
        )

    def forward(self, state):
        return self.net(state)


class Critic(nn.Module):
    """Estimate one discounted return for each (state, normalized action)."""

    def __init__(self, obs_dim, act_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state, action):
        return self.net(torch.cat((state, action), dim=-1))


class Replay:
    def __init__(self, capacity, obs_dim, act_dim):
        self.capacity = capacity
        self.count = 0
        self.arrays = [
            np.empty((capacity, dim), dtype=np.float32)
            for dim in (obs_dim, act_dim, 1, obs_dim, 1)
        ]

    def add(self, state, action, reward, next_state, terminated):
        for array, value in zip(
            self.arrays, (state, action, reward, next_state, terminated)
        ):
            array[self.count % self.capacity] = value
        self.count += 1

    def sample(self, rng, size):
        indices = rng.integers(min(self.count, self.capacity), size=size)
        return [torch.from_numpy(array[indices]) for array in self.arrays]


class DDPG:
    def __init__(self, obs_dim, act_dim, actor_lr=1e-5):
        self.actor = Actor(obs_dim, act_dim)
        self.critic = Critic(obs_dim, act_dim)
        self.target_actor = copy.deepcopy(self.actor)
        self.target_critic = copy.deepcopy(self.critic)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=1e-3)

    @torch.no_grad()
    def action(self, obs):
        return self.actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()

    def update(self, batch, gamma=0.99, tau=0.005, update_actor=True):
        state, action, reward, next_state, terminated = batch
        # A time limit ends the rollout but still permits a bootstrap estimate.
        with torch.no_grad():
            future = self.target_critic(next_state, self.target_actor(next_state))
            target = reward + gamma * (1 - terminated) * future
        prediction = self.critic(state, action)
        critic_loss = nn.functional.mse_loss(prediction, target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        self.critic.requires_grad_(False)
        actor_loss = -self.critic(state, self.actor(state)).mean()
        if update_actor:
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()
        self.critic.requires_grad_(True)

        with torch.no_grad():
            for slow, online in [
                (self.target_actor, self.actor),
                (self.target_critic, self.critic),
            ]:
                for destination, source in zip(slow.parameters(), online.parameters()):
                    destination.lerp_(source, tau)
        return (
            prediction[0].item(),
            target[0].item(),
            critic_loss.item(),
            actor_loss.item(),
        )


def motor_command(env, action):
    low, high = env.action_space.low, env.action_space.high
    return low + (np.clip(action, -1, 1) + 1) * (high - low) / 2
