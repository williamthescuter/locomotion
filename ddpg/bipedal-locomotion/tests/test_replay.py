import unittest

import numpy as np

from humanoid.replay import StageReplay
from stage_data import trace_actions


class ReplayTests(unittest.TestCase):
    def test_trace_matches_training_labels(self):
        trace = trace_actions()
        rb = StageReplay(len(trace), 1, 1)
        for r in trace:
            rb.add([r["before"]], [0], 0.0, [r["after"]], False, transfers=r["before"])
        self.assertEqual(rb.stage.tolist(), [r["stage"] for r in trace])
        self.assertEqual(rb.sizes.tolist(), [106, 57, 215])

    def test_stage_replay(self):
        rng = np.random.default_rng(123)
        rb = StageReplay(512, 1, 1)
        try:
            rb.indices(rng)
        except ValueError:
            pass
        else:
            raise AssertionError("empty")
        for i in range(2000):
            k = i % 10
            rb.add([k], [i], float(i), [k + 1], k == 9, transfers=k)
            if i == 0 or i == 5:
                assert len(rb.indices(rng)) == 128 and rb.drawn[2] == 0
            if i == 100:
                assert np.bincount(rb.stage[rb.indices(rng)]).tolist() == [76, 20, 32]
            if i >= 300 and i % 31 == 0:
                idx = rb.indices(rng)
                assert np.bincount(rb.stage[idx]).tolist() == [48, 48, 32]
                assert (rb.arrays[1][idx] >= i - 511).all()
                assert np.array_equal(
                    rb.stage[idx], np.digitize(rb.arrays[0][idx, 0], [4, 6])
                )
        ids = np.concatenate([rb.bins[k, :n] for k, n in enumerate(rb.sizes)])
        assert np.array_equal(np.sort(ids), np.arange(512))
        for k in range(3):
            assert np.all(rb.stage[rb.bins[k, : rb.sizes[k]]] == k)
        state, action, reward, nxt, done = rb.sample(rng)
        assert (state[:, 0] == action[:, 0] % 10).all() and (reward == action).all()
        assert (nxt == state + 1).all() and (done == (state == 9)).all()
        assert np.bincount(np.digitize(state.numpy().ravel(), [4, 6])).tolist() == [
            48,
            48,
            32,
        ]
        mild = StageReplay(512, 1, 1, (72, 36, 20))
        for j in range(600):
            mild.add([j], [0], 0.0, [j + 1], False, transfers=j % 9)
        assert np.bincount(mild.stage[mild.indices(rng)]).tolist() == [72, 36, 20]
