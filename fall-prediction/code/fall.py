"""Train and assess a 0.5 s fall warning for one robot at a time."""
import argparse
from trajectory_io import open_csv
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from record import HEADER, SIGNALS, ROBOTS, ENDS
from monitor import History, EPS, HORIZON, MIN_LEAD, HISTORY, NAMES, REARM

@dataclass
class Rollout:
    episode: str
    seed: str
    policy: str
    end: str
    duration: float
    t: np.ndarray
    features: np.ndarray
    y: np.ndarray
    exposure: float


def build(rows):
    last = rows[-1]
    episode = last["episode"]
    fail = lambda why: ValueError("Episode " + episode + ": " + why)
    if len(rows) < 2 or last["end"] not in ENDS:
        raise fail("need reset, steps and a final fall, timeout or other tag")
    if not all(last[k].strip() for k in ("seed", "policy", "episode")):
        raise fail("missing seed, policy or episode ID")
    times = np.array([float(r["time_s"]) for r in rows])
    dt = np.diff(times)
    if not np.isfinite(times).all() or abs(times[0]) > EPS or np.any(dt <= 0):
        raise fail("time_s must start at 0 and increase strictly in seconds")
    if dt.max() > 0.05 + EPS or dt.max() > 1.6 * np.median(dt) + EPS:
        raise fail("sparse timestamps or gaps. Use a regular simulation log, one row per step")
    for r in rows[:-1]:
        if r["end"] or r["policy"] != last["policy"] or r["seed"] != last["seed"]:
            raise fail("multiple episodes under one ID, early end tag or changed seed/policy")
    signals = np.array([[float(r[k]) for k in SIGNALS] for r in rows])
    if not np.isfinite(signals).all():
        raise fail("non-finite body data")
    history = History()
    sample_t, features, labels = [], [], []
    exposure = 0.
    # Never present the terminal state itself. Censor incomplete future windows.
    for i, t in enumerate(times[:-1]):
        x = history.add(t, signals[i])
        if x is None:
            continue
        remaining = times[-1] - t
        if last["end"] != "fall" and remaining < HORIZON - EPS:
            continue
        positive = last["end"] == "fall" and remaining <= HORIZON + EPS
        sample_t.append(t)
        features.append(x)
        labels.append(int(positive))
        if not positive:
            exposure += dt[i]
    return Rollout(episode, last["seed"], last["policy"], last["end"], float(times[-1]),
                   np.array(sample_t), np.array(features).reshape(-1, len(NAMES)),
                   np.array(labels, dtype=int), float(exposure))


def load(paths, robot):
    episodes = defaultdict(list)
    for path in paths:
        with open_csv(Path(path)) as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not set(HEADER).issubset(reader.fieldnames):
                raise ValueError(f"{path} needs columns {','.join(HEADER)}")
            for num, row in enumerate(reader, 2):
                if any(row[k] is None for k in HEADER) or row["robot"] not in ROBOTS:
                    raise ValueError(f"{path} line {num}: missing value or unknown robot")
                if row["robot"] == robot:
                    episodes[row["episode"]].append(row)
    if not episodes:
        raise ValueError(f"No {robot} episodes in the selected data.")
    data = [build(rows) for rows in episodes.values()]
    synthetic = {e.policy.startswith("DEMO_") for e in data}
    if len(synthetic) > 1:
        raise ValueError("Do not mix demo and real data.")
    return data


def counts(data):
    tags = Counter(e.end for e in data)
    return dict(episodes=len(data), seeds=len(set(e.seed for e in data)),
                falls=tags["fall"], timeouts=tags["timeout"], other=tags["other"],
                too_short_for_timely_warning=sum(e.end == "fall" and
                   not np.any(e.t <= e.duration - MIN_LEAD + EPS) for e in data),
                positive_windows=sum(int(e.y.sum()) for e in data),
                negative_windows=sum(int(len(e.y)-e.y.sum()) for e in data))


def split(data, seed):
    # Keep all attempts from one starting-state seed together, even across policies.
    groups = sorted(set(e.seed for e in data))
    n = len(groups)
    if n < 5 or len({e.seed for e in data if e.end == "fall" and len(e.y)}) < 3:
        raise ValueError("Need at least five independent seeds and usable falls from three or more seeds. Collect more episodes.")
    rng = np.random.default_rng(seed)
    flags = {e.episode: (bool(e.y.any()), bool((e.y == 0).any())) for e in data}
    m = max(1, round(.2*n))
    for _ in range(500):
        order = rng.permutation(groups)
        buckets = [set(order[2*m:]), set(order[m:2*m]), set(order[:m])]
        parts = [[e for e in data if e.seed in b] for b in buckets]
        if all(all(any(flags[e.episode][i] for e in part) for i in (0, 1)) for part in parts):
            return parts
    raise ValueError("Cannot form three independent splits with falls and background time. Collect more varied starts and longer episodes.")


def alerts(t, scores, threshold):
    # Equivalent to monitor.Alarm: rearm after REARM seconds without a high sample.
    high = np.flatnonzero(scores >= threshold)
    if len(high) < 2:
        return high
    return high[np.r_[True, np.diff(t[high]) >= REARM-EPS]]


def evaluate(data, scores, threshold, detailed=False):
    hits, late_only, false, total = 0, 0, 0, 0
    minutes, leads, rows = 0., [], []
    for e, sc in zip(data, scores):
        idx = alerts(e.t, sc, threshold)
        lead = e.duration - e.t[idx]
        bad = int((e.y[idx] == 0).sum())
        false += bad
        minutes += e.exposure / 60
        best = None
        status = "no_fall_observed"
        if e.end == "fall":
            total += 1
            valid = lead[(lead <= HORIZON+EPS) & (lead >= MIN_LEAD-EPS)]
            if len(valid):
                hits += 1
                best = float(valid[0])
                leads.append(best)
                status = "timely"
            elif (lead < MIN_LEAD-EPS).any():
                late_only += 1
                status = "late_only"
            else:
                status = "missed"
        if detailed:
            rows.append(dict(episode=e.episode, policy=e.policy, seed=e.seed,
                             end=e.end, duration_s=e.duration, result=status,
                             lead_s=best, false_alerts=bad, background_s=e.exposure))
    info = dict(timely=hits, falls=total, timely_recall=hits/total if total else None,
                late_only=late_only, missed=total-hits-late_only,
                median_timely_lead_s=float(np.median(leads)) if leads else None,
                false_alerts=false, background_minutes=minutes,
                false_alerts_per_min=false/minutes if minutes else None)
    if detailed:
        y = np.concatenate([e.y for e in data])
        info["average_precision"] = float(average_precision_score(y, np.concatenate(scores)))
        info["positive_fraction"] = float(y.mean())
    return info, rows


def choose(data, scores, budget):
    flat = np.concatenate(scores)
    # Include a no-alarm setting, so the budget is always feasible.
    thresholds = np.unique(np.r_[np.quantile(flat, np.linspace(0,1,151)),
                                flat.max()+1e-7])
    best = None
    for th in thresholds:
        info, _ = evaluate(data, scores, float(th))
        if info["false_alerts_per_min"] <= budget + EPS:
            rank = (info["timely"], -info["false_alerts"],
                    info["median_timely_lead_s"] or 0., th)
            if best is None or rank > best[0]:
                best = (rank, float(th), info)
    return best[1:]


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def train(data, args, demo):
    train_set, val, test = split(data, args.seed)
    parts = dict(train=train_set, validation=val, test=test)
    summary = dict(robot=args.robot, synthetic=demo, split_seed=args.seed,
                   history_s=HISTORY, horizon_s=HORIZON, min_lead_s=MIN_LEAD,
                   validation_budget_per_min=args.budget, splits={k:counts(v) for k,v in parts.items()})
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Output directory is not empty. Pick a new --out to preserve previous runs.")
    x = np.vstack([e.features for e in train_set])
    y = np.concatenate([e.y for e in train_set])
    norm = StandardScaler().fit(x)
    clf = LogisticRegression(max_iter=1500).fit(norm.transform(x), y)

    def score(e):
        if len(e.t) == 0:
            return np.empty(0)
        return clf.predict_proba(norm.transform(e.features))[:, 1]

    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"splits.csv", [dict(episode=e.episode, seed=e.seed, policy=e.policy,
              split=k, end=e.end) for k,p in parts.items() for e in p])
    for name, rule in [("height", lambda e: -e.features[:, 0]), ("motion", score)]:
        th, valid = choose(val, [rule(e) for e in val], args.budget)
        scores = [rule(e) for e in test]
        stats, rows = evaluate(test, scores, th, True)
        summary[name] = dict(threshold=th, validation=valid, test=stats)
        write_csv(out/(name + "_episodes.csv"), rows)
        print(f"{name:7} TEST | timely {stats['timely']}/{stats['falls']} | "
              f"false alerts {stats['false_alerts']}/{stats['background_minutes']:.2f} background min "
              f"| AP {stats['average_precision']:.3f}")
        if not valid["timely"]:
            print("  No timely detections within the validation budget. Treat this as an unproven alarm.")
    th = summary["motion"]["threshold"]
    dump(out/"model.json", dict(robot=args.robot, synthetic=demo, history=HISTORY,
          horizon=HORIZON, rearm=REARM, features=NAMES, threshold=th, mean=norm.mean_.tolist(),
          scale=norm.scale_.tolist(), weights=clf.coef_[0].tolist(), bias=float(clf.intercept_[0])))
    dump(out/"metrics.json", summary)
    with (out/"test_scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "policy", "seed", "time_s", "risk_score", "alert", "fall_next_0_5s"])
        for e, sc in zip(test, scores):
            raised = set(alerts(e.t, sc, th))
            for j, t in enumerate(e.t):
                writer.writerow([e.episode, e.policy, e.seed, t, sc[j], int(j in raised), e.y[j]])
    if summary["motion"]["test"]["falls"] < 10 or summary["motion"]["test"]["background_minutes"] < 1:
        print("Small test set. Treat these numbers as a pilot; report counts and exposure.")
    if all(e.end == "fall" for e in data):
        print("No non-fall episodes. The false-alert estimate covers only pre-fall background time.")
    example = next(i for i,e in enumerate(test) if e.end == "fall" and len(e.t))
    plot(out, test[example], scores[example], th, demo, args.robot)
    print("Saved", out.resolve())


def plot(out, e, scores, threshold, demo, robot):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    color = "#163552"
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=140)
    fig.subplots_adjust(left=.09, right=.965, bottom=.24, top=.72)
    fig.text(.09,.905, "Fall warning  /  " + robot.capitalize(), fontsize=18,
             weight="bold", color=color)
    subtitle = "First eligible fall in test file order"
    if demo:
        subtitle = "SYNTHETIC DEMO   •   No robot measurements"
    fig.text(.09,.84, subtitle + "   /   seed " + str(e.seed)[:25], fontsize=11, color="#9f412b" if demo else color)
    t = e.t-e.duration
    ax.axvspan(-HORIZON, -MIN_LEAD, color="#d8f2e7", label="Timely window")
    ax.axvspan(-MIN_LEAD, 0, color="#fbe5cb", label="Late window")
    ax.axhline(threshold, color="#627784", ls="--", lw=1.4, label="Threshold")
    ax.plot(t, scores, color=color, lw=2, label="Risk score")
    raised = alerts(e.t, scores, threshold)
    ax.scatter(t[raised], scores[raised], color="#cf513b", edgecolor="white",
               s=66, zorder=8, label="Alert")
    ax.set_xlim(min(-.8, t.min()), .005)
    ax.set_ylim(-.02, 1.035)
    ax.set_xlabel("Seconds relative to fall   (0 = episode ends)", color=color)
    ax.set_ylabel("Risk score", color=color)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for side in ["top","right","left"]:
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.tick_params(length=0, colors=color, pad=7)
    ax.legend(loc="lower left", ncol=5, bbox_to_anchor=(-.012,1.0),
              frameon=False, fontsize=9, columnspacing=1.6)
    fig.text(.09,.046, "First 0.20 s reserved for signal history. The terminal observation is excluded.",
             fontsize=9, color="#486479")
    fig.savefig(out/"example.png")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["check","train"]:
        s = sub.add_parser(name)
        s.add_argument("files", nargs="+", help="one or more logged CSV files")
        s.add_argument("--robot", required=True, choices=ROBOTS)
        if name == "train":
            s.add_argument("--out", required=True, help="empty or new output directory")
            s.add_argument("--budget", type=float, default=2., help="validation false alerts per background minute")
            s.add_argument("--seed", type=int, default=42, help="group split seed, fixed before inspecting results")
    args = p.parse_args()
    data = load(args.files, args.robot)
    demo = data[0].policy.startswith("DEMO_")
    if demo:
        print("SYNTHETIC DEMO ONLY. No physical or simulated robot results.")
    print("Policies:", dict(Counter(e.policy for e in data)))
    print(json.dumps(counts(data), indent=2))
    if args.cmd == "train":
        if not np.isfinite(args.budget) or args.budget < 0:
            raise ValueError("Choose a finite nonnegative false-alert budget.")
        train(data, args, demo)

if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit("Check input: " + str(exc))
