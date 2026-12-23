"""Causal signals, alert logic and portable online scoring. Standard library only."""
from collections import deque
import json
import math
from pathlib import Path
from record import SIGNALS

HISTORY = 0.20
HORIZON = 0.50
MIN_LEAD = 0.10
REARM = 0.25
EPS = 1e-8
NAMES = SIGNALS + tuple("change_" + name for name in SIGNALS)


class History:
    """Five current signals plus their changes since the nearest sample at/before t-0.20."""
    def __init__(self):
        self.buf = deque()

    def add(self, t, signals):
        if self.buf and t <= self.buf[-1][0]:
            raise ValueError("Use increasing episode times. Reset the monitor between episodes.")
        if len(signals) != len(SIGNALS) or not all(map(math.isfinite, signals)):
            raise ValueError("Expected five finite body signals.")
        self.buf.append((t, tuple(signals)))
        while len(self.buf) > 1 and self.buf[1][0] <= t - HISTORY + EPS:
            self.buf.popleft()
        if self.buf[0][0] > t - HISTORY + EPS:
            return None
        return tuple(signals) + tuple(a-b for a, b in zip(signals, self.buf[0][1]))


class Alarm:
    """Raise once on crossing. Rearm only after a quiet period."""
    def __init__(self, threshold):
        self.threshold = threshold
        self.last_high = None

    def update(self, t, score):
        if score < self.threshold:
            return False
        fire = self.last_high is None or t - self.last_high >= REARM - EPS
        self.last_high = t
        return fire


class Monitor:
    """Use the JSON file produced by fall.py train. The score is not a calibrated probability."""
    def __init__(self, model_file, robot):
        self.model = json.loads(Path(model_file).read_text(encoding="utf-8"))
        m = self.model
        if (m["robot"] != robot or tuple(m["features"]) != NAMES
                or m["history"] != HISTORY or m["rearm"] != REARM):
            raise ValueError("Robot or feature schema does not match this model.")
        self.reset()

    def reset(self):
        self.history = History()
        self.alarm = Alarm(self.model["threshold"])

    def update(self, time_s, signals):
        x = self.history.add(time_s, signals)
        if x is None:
            return None, False
        m = self.model
        z = m["bias"] + sum(w * ((v - a) / s) for v, w, a, s in
                           zip(x, m["weights"], m["mean"], m["scale"]))
        score = 1.0 / (1.0 + math.exp(-max(-700., min(700., z))))
        return score, self.alarm.update(time_s, score)
