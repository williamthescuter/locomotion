import unittest

import numpy as np

from reproduce import (
    audit_examples,
    audit_sampling,
    file_audit,
    load,
    summarize,
)
from stage_data import mean_batches, trace_actions


class RecordedData(unittest.TestCase):
    def test_paired_disagreements(self):
        a = load("confirm")
        u = a["uniform"][:, :, 4] >= 6
        q = a["mild"][:, :, 4] >= 6
        self.assertEqual(
            [int(mask.sum()) for mask in [u & q, u & ~q, ~u & q, ~u & ~q]],
            [148, 108, 108, 236],
        )

    def test_estimates(self):
        data = summarize()
        self.assertEqual(data["confirm"]["stage"]["six_count"], 217)
        self.assertAlmostEqual(data["exploratory"]["mild"]["six_pct"], 43.5)
        np.testing.assert_allclose(
            data["confirm"]["mild"]["minus_uniform"]["transfers"],
            [0.02666667, -0.11666667, 0.17],
            atol=1e-7,
        )

    def test_replay_exposure(self):
        means = mean_batches()
        np.testing.assert_allclose(
            means["uniform"], [78.06523636, 37.59298182, 12.34178182], atol=1e-7
        )
        self.assertEqual(means["stage"], [48, 48, 32])
        self.assertEqual(means["mild"], [72, 36, 20])

    def test_milestones(self):
        data = summarize()["confirm"]
        for arm, target in [
            ("uniform", [492, 256, 76]),
            ("stage", [438, 217, 29]),
            ("mild", [512, 256, 58]),
        ]:
            self.assertEqual(list(data[arm]["milestones"].values()), target)

    def test_boundary_example(self):
        trace = trace_actions()
        for i, a, b, k in [
            (106, 3, 4, 0),
            (107, 4, 4, 1),
            (163, 5, 6, 1),
            (164, 6, 6, 2),
        ]:
            r = trace[i - 1]
            self.assertEqual(
                [r["action"], r["before"], r["after"], r["stage"]], [i, a, b, k]
            )

    def test_archive(self):
        self.assertGreater(file_audit(), 0)
        audit_examples()
        self.assertAlmostEqual(audit_sampling()["stage"], 25)
