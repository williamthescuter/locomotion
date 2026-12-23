"""Single-environment MuJoCo evaluation logger. Standard library only."""
import csv
import math
from pathlib import Path
from uuid import uuid4

SIGNALS = ("height_m", "tilt_rad", "forward_mps", "vertical_mps", "tilt_rate_rad_s")
HEADER = ("robot", "policy", "episode", "seed", "time_s") + SIGNALS + ("end",)
ROBOTS = ("humanoid", "walker2d")
ENDS = ("fall", "timeout", "other")


def state(env, robot):
    """Return simulation clock and five root signals. Use the unmodified stock models."""
    raw = env.unwrapped
    data = getattr(raw, "data", None)
    if data is None:
        data = raw.sim.data
    q, v = data.qpos, data.qvel
    if robot == "walker2d":
        if (len(q), len(v)) != (9, 9):
            raise ValueError("Expected stock Walker2d qpos/qvel sizes 9/9.")
        vals = (q[1], abs(q[2]), v[0], v[1], abs(v[2]))
    elif robot == "humanoid":
        if (len(q), len(v)) != (24, 23):
            raise ValueError("Expected stock Humanoid qpos/qvel sizes 24/23.")
        w, x, y, z = map(float, q[3:7])
        n2 = w*w + x*x + y*y + z*z
        if not math.isfinite(n2) or n2 < 1e-12:
            raise ValueError("Invalid root quaternion.")
        # Projection of the torso's up axis on world vertical, independent of yaw.
        zz = 1.0 - 2.0*(x*x + y*y)/n2
        tilt = math.acos(max(-1.0, min(1.0, zz)))
        vals = (q[2], tilt, v[0], v[2], math.hypot(v[3], v[4]))
    else:
        raise ValueError("Use humanoid or walker2d.")
    t = float(data.time)
    vals = tuple(map(float, vals))
    if not all(map(math.isfinite, (t,) + vals)):
        raise ValueError("Non-finite state. Inspect simulator, then rerun this episode.")
    return t, vals


def end_reason(env, robot, result, signals):
    """Stock tasks only. Supply an explicit end for custom stopping conditions."""
    if len(result) == 5:
        _, _, terminal, truncated, _ = result
    elif len(result) == 4:
        _, _, done, info = result
        truncated = done and bool(info.get("TimeLimit.truncated", False))
        terminal = done and not truncated
    else:
        raise ValueError("Expected the result of a single env.step(action).")
    if terminal:
        height, tilt = signals[:2]
        if robot == "walker2d":
            return "fall" if (height <= 0.8 or tilt >= 1.0) else "other"
        low, _ = getattr(env.unwrapped, "_healthy_z_range", (1., 2.))
        return "fall" if height <= low else "other"
    if truncated:
        return "timeout"
    return ""


class EpisodeLog:
    """One instance per rollout. Only complete episodes are appended. One file per writer."""
    def __init__(self, path, robot, policy, seed, episode=None):
        if robot not in ROBOTS or not str(policy).strip() or seed is None or not str(seed).strip():
            raise ValueError("Supply a valid robot, policy and independent starting-state seed.")
        self.path = Path(path)
        self.robot = robot
        self.key = (robot, str(policy), str(episode or uuid4().hex), str(seed))
        self.rows = []
        self.start = None
        self.finished = False

    def reset(self, env):
        """Call once, immediately AFTER env.reset()."""
        if self.start is not None:
            raise ValueError("Create a fresh EpisodeLog for each rollout.")
        self.start, vals = state(env, self.robot)
        self.rows.append(self.key + (0.,) + vals + ("",))
        return 0., vals

    def step(self, env, result, end=None):
        """Call after each base step, before any reset. Returns (time_s, signals, end)."""
        if self.finished or self.start is None:
            raise ValueError("Call reset first. Start a new log after a completed episode.")
        clock, vals = state(env, self.robot)
        t = round(clock - self.start, 9)
        if t <= self.rows[-1][4]:
            raise ValueError("Clock did not advance. Check auto-reset or repeated logging.")
        if end is None:
            end = end_reason(env, self.robot, result, vals)
        if end not in ENDS + ("",):
            raise ValueError("end must be fall, timeout, other, or empty.")
        self.rows.append(self.key + (t,) + vals + (end,))
        if end:
            self._write()
        return t, vals, end

    def finish(self, end="other"):
        """Use on externally stopped rollouts when the last step was already logged."""
        if self.finished or len(self.rows) < 2 or end not in ENDS:
            raise ValueError("Expected one unfinished rollout with at least one step.")
        self.rows[-1] = self.rows[-1][:-1] + (end,)
        self._write()

    def _write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists() or self.path.stat().st_size == 0
        if not new:
            with self.path.open(newline="", encoding="utf-8-sig") as f:
                if tuple(next(csv.reader(f))) != HEADER:
                    raise ValueError("Existing CSV has a different header. Use a fresh path.")
        with self.path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(HEADER)
            writer.writerows(self.rows)
        self.finished = True
