import gymnasium as gym
import numpy as np


class PushTGroundTruthWrapper(gym.Wrapper):
    """
    Expose PushT ground-truth geometry and state through
    LeRobot-compatible info['metrics'].

    No modification to installed LeRobot or gym_pusht source.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        base = self.unwrapped

        block_x, block_y = base.block.position
        agent_x, agent_y = base.agent.position

        goal_x, goal_y, goal_angle = base.goal_pose

        metrics = {
            "coverage": float(base._get_coverage()),

            "block_x": float(block_x),
            "block_y": float(block_y),
            "block_angle": float(base.block.angle),

            "agent_x": float(agent_x),
            "agent_y": float(agent_y),
            "agent_vx": float(base.agent.velocity.x),
            "agent_vy": float(base.agent.velocity.y),

            "goal_x": float(goal_x),
            "goal_y": float(goal_y),
            "goal_angle": float(goal_angle),

            "n_contacts": float(info.get("n_contacts", 0)),
        }

        # Preserve original info and add LeRobot-compatible metrics.
        info = dict(info)
        info["metrics"] = metrics

        return obs, reward, terminated, truncated, info
