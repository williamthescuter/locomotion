import unittest

import numpy as np
import torch

from humanoid.controller import evaluate, load_actor, prior
from humanoid.train import init
from humanoid.verify import verify


class Simulation(unittest.TestCase):
    def test_twelve_transfers(self):
        a = evaluate(load_actor("mild104"), prior(), [211073])[0]
        np.testing.assert_allclose(
            a[[1, 2, 3, 4, 6]], [378, 5.67, 4.25680486, 12, 0], atol=1e-6
        )

    def test_shared_checkpoint(self):
        cfg, agent = init()
        self.assertEqual(cfg.scale, 0.048)
        for x, y in zip(agent.actor.parameters(), load_actor("E").parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_each_arm(self):
        for name in ["uniform105", "mild105", "stage105"]:
            verify(("confirm", name, 2))
