"""Generate artificial trajectories for checking installation. No MuJoCo or policy required."""
import argparse
import csv
from pathlib import Path
import math
import random
from record import HEADER, ROBOTS


def make(path, robot):
    rng = random.Random(2718)
    humanoid = robot == "humanoid"
    dt = .015 if humanoid else .008
    with Path(path).open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        for seed in range(120):
            fall = rng.random() < .52
            duration = rng.uniform(2., 7.) if fall else 8.
            n = int(duration/dt)
            omega = rng.uniform(11., 17.)
            phase = rng.uniform(0., 6.)
            warning = rng.uniform(.28, .68)
            stumble = rng.uniform(1., duration - .8)
            amp = rng.uniform(.02, .49)
            key = (robot, "DEMO_artificial", "demo_" + str(seed), str(seed))
            for j in range(n+1):
                t = round(j*dt, 6)
                left = (n-j)*dt
                a = omega*t + phase
                drop = max(0., 1.-left/.14)**2 if fall else 0.
                lean = max(0., 1.-left/warning)**1.5 if fall else 0.
                trip = amp * math.exp(-((t-stumble)/.13)**2)
                z = (1.36 if humanoid else 1.25) + .04*math.sin(a) - .53*drop - .1*trip
                tilt = abs(.13 + .06*math.sin(a+.7) + .8*lean + trip + rng.gauss(0,.015))
                vx = 1.2 + .18*math.cos(a) - .4*lean + rng.gauss(0,.03)
                vz = .04*omega*math.cos(a) - 7.57*math.sqrt(drop) + rng.gauss(0,.04)
                speed = abs(.06*omega*math.cos(a+.7) + 2.8*lean + 2*trip + rng.gauss(0,.1))
                end = ("fall" if fall else "timeout") if j == n else ""
                writer.writerow(key + (t, z, tilt, vx, vz, speed, end))
    print("Wrote artificial data to", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--robot", choices=ROBOTS, default="humanoid")
    p.add_argument("--file", default="demo.csv")
    args = p.parse_args()
    make(args.file, args.robot)
