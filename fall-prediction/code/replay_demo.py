"""Replay one recorded episode through a saved warning model. No simulator needed."""
import argparse
from trajectory_io import open_csv
import csv
from pathlib import Path

from monitor import Monitor
from record import SIGNALS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--seed", required=True)
    args = parser.parse_args()
    with open_csv(args.csv) as file:
        rows = [r for r in csv.DictReader(file) if r["seed"] == str(args.seed)]
    if not rows or len({r["episode"] for r in rows}) != 1 or not rows[-1]["end"]:
        raise SystemExit("Expected one complete recorded episode for the requested seed.")
    monitor = Monitor(args.model,rows[0]["robot"])
    terminal = float(rows[-1]["time_s"])
    print("Recorded policy",rows[0]["policy"],"seed",args.seed)
    events = 0
    for row in rows[:-1]:
        t = float(row["time_s"])
        _, alert = monitor.update(t,[float(row[s]) for s in SIGNALS])
        if alert:
            lead = terminal-t
            if rows[-1]["end"] != "fall":
                outcome = "false alarm" if lead >= .5-1e-8 else "unscored censored follow-up"
            elif lead > .5+1e-8:
                outcome = "early false alarm"
            elif lead >= .1-1e-8:
                outcome = "timely warning"
            else:
                outcome = "late warning"
            print(f"Alarm at {t:.3f} s, {outcome}; {lead*1000:.0f} ms before recorded ending")
            events += 1
    if not events:
        print("No alarms in the recorded episode.")
    print("Recorded ending",rows[-1]["end"],f"at {terminal:.3f} s")


if __name__ == "__main__":
    main()
