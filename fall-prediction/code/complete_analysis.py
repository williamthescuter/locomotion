"""Audit complete inputs and summarize saved models by robot and policy.

Run ablation.py first. This script uses the saved weights and thresholds.
"""
import argparse
from trajectory_io import open_csv, source_info
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from fall import load, evaluate, alerts, write_csv, dump, counts
from monitor import Monitor
from record import SIGNALS


def read_csv(path):
    with open_csv(Path(path)) as file:
        return list(csv.DictReader(file))


def score(model, ep):
    z = model["bias"] + ((ep.features - np.array(model["mean"])) / np.array(model["scale"])) @ np.array(model["weights"])
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


def summarize(robot, policy, key, part, model):
    stat, _ = evaluate(part, [score(model, e) for e in part], model["threshold"])
    return dict(robot=robot, policy=policy, experiment=key, episodes=len(part),
                falls=stat["falls"], timeouts=sum(e.end == "timeout" for e in part),
                timely=stat["timely"], timely_percent=None if not stat["falls"] else 100*stat["timely_recall"],
                median_timely_lead_ms=None if stat["median_timely_lead_s"] is None else 1000*stat["median_timely_lead_s"],
                late_only=stat["late_only"], missed=stat["missed"], false_alerts=stat["false_alerts"],
                background_s=60*stat["background_minutes"], false_alarms_per_min=stat["false_alerts_per_min"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--humanoid", type=Path, required=True)
    parser.add_argument("--walker2d", type=Path, nargs=2, required=True)
    args = parser.parse_args()
    root = args.results
    (root / "figures").mkdir(exist_ok=True)
    summary, policy_rows, split_rows, audit, selected, verify = [], [], [], {}, {}, {}
    cached = {}
    for robot, paths in [("humanoid", [args.humanoid]), ("walker2d", args.walker2d)]:
        raw = defaultdict(list)
        sources = []
        for path in paths:
            sources.append(source_info(path))
            for row in read_csv(path):
                raw[row["episode"]].append(row)
        data = load(paths, robot)
        splits = read_csv(root / robot / "splits.csv")
        mapping = {row["episode"]:row["split"] for row in splits}
        assert set(mapping) == set(raw)
        seed_splits = defaultdict(set)
        for e in data:
            seed_splits[e.seed].add(mapping[e.episode])
        assert all(len(s) == 1 for s in seed_splits.values())
        test = [e for e in data if mapping[e.episode] == "test"]
        policies = sorted({e.policy for e in data})
        if robot == "walker2d":
            initial = defaultdict(dict)
            for e in data:
                assert all(abs(float(b["time_s"])-float(a["time_s"])-.008) < 1e-7
                           for a,b in zip(raw[e.episode], raw[e.episode][1:]))
                initial[e.seed][e.policy] = np.array([float(raw[e.episode][0][s]) for s in SIGNALS])
                last = raw[e.episode][-1]
                height, tilt = float(last["height_m"]), float(last["tilt_rad"])
                if last["end"] == "fall":
                    assert height <= .8 or tilt >= 1
                elif last["end"] == "timeout":
                    assert .8 < height < 2 and tilt < 1 and abs(e.duration-8) < 1e-9
                assert all(.8 < float(row["height_m"]) < 2 and float(row["tilt_rad"]) < 1 for row in raw[e.episode][:-1])
            assert len(initial) == 200 and all(len(v) == 2 for v in initial.values())
            for starts in initial.values():
                a,b = starts.values()
                np.testing.assert_allclose(a,b,atol=1e-10,rtol=0)
        audit[robot] = dict(sources=sources, counts=counts(data), rows=sum(map(len, raw.values())),
                            policies={p:dict(episodes=sum(e.policy == p for e in data),
                                             endings=dict(Counter(e.end for e in data if e.policy == p))) for p in policies},
                            all_seed_groups_stay_in_one_split=True,
                            sampling_interval_s=.008 if robot == "walker2d" else .015)
        for part in ("train", "validation", "test"):
            for policy in policies:
                group = [e for e in data if mapping[e.episode] == part and e.policy == policy]
                split_rows.append(dict(robot=robot, policy=policy, split=part, **counts(group)))
        valid = read_csv(root / robot / "validation.csv")
        def rank(row):
            return (int(row["timely"]), -int(row["false_alerts"]),
                    float(row["median_timely_lead_ms"] or 0), -int(row["inputs"]))
        chosen = max(valid, key=rank)
        selected[robot] = dict(model=chosen["experiment"], rule="Most timely validation detections, then fewer false alarms, longer median lead and fewer inputs",
                                validation=chosen, purpose="Example and demonstration only; all A-E test results remain reported")
        comparisons = checked_scores = 0
        models = {}
        for key in "ABCDE":
            model_path = root / robot / "models" / (key+".json")
            model = json.loads(model_path.read_text())
            models[key] = model
            summary.append(summarize(robot, "all", key, test, model))
            for policy in policies:
                policy_rows.append(summarize(robot, policy, key, [e for e in test if e.policy == policy], model))
            monitor = Monitor(model_path, robot)
            for e in test:
                monitor.reset()
                values, raised = [], []
                for row in raw[e.episode][:-1]:
                    t = float(row["time_s"])
                    value, alarm = monitor.update(t, [float(row[s]) for s in SIGNALS])
                    if value is not None:
                        values.append(value)
                    if alarm:
                        raised.append(t)
                expected = score(model,e)
                # Timeout follow-up is censored in the offline dataset.
                np.testing.assert_allclose(values[:len(e.t)], expected, rtol=1e-11, atol=1e-12)
                np.testing.assert_allclose([t for t in raised if t <= e.t[-1]+1e-9], e.t[alerts(e.t,expected,model["threshold"])], rtol=0, atol=1e-9)
                comparisons += 1
                checked_scores += len(e.t)
        verify[robot] = dict(model_episode_checks=comparisons, eligible_score_checks=checked_scores, online_and_offline_alerts_match=True)
        cached[robot] = (raw, data, test, models)
    write_csv(root / "test_summary.csv", summary)
    write_csv(root / "policy_metrics.csv", policy_rows)
    write_csv(root / "policy_split_counts.csv", split_rows)
    dump(root / "input_audit.json", audit)
    dump(root / "validation_selection.json", selected)
    dump(root / "verification.json", verify)
    plot_case(root, cached["walker2d"], selected["walker2d"]["model"])
    print(json.dumps(dict(selected={r:s["model"] for r,s in selected.items()}, policies=policy_rows, verification=verify),indent=2))


def plot_case(root, cached, key):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    raw, data, test, models = cached
    pairs = defaultdict(dict)
    for e in test:
        pairs[e.seed][e.policy] = e
    # Choose the first eligible held-out pair by seed, before inspecting alerts.
    seed = sorted(s for s,p in pairs.items() if p["dp_pretrained"].end == "fall" and p["dppo_finetuned"].end == "timeout")[0]
    dp, dppo = pairs[seed]["dp_pretrained"], pairs[seed]["dppo_finetuned"]
    model = models[key]
    fig, ax = plt.subplots(3,1,figsize=(9,7),sharex=True,layout="constrained")
    colors = {"dp_pretrained":"#AC4823", "dppo_finetuned":"#05776C"}
    names = {"dp_pretrained":"Pretrained DP", "dppo_finetuned":"Fine-tuned DPPO"}
    for e in (dp,dppo):
        rows = raw[e.episode]
        t = [float(r["time_s"]) for r in rows]
        color = colors[e.policy]
        for axis,col in zip(ax[:2],("height_m","tilt_rad")):
            axis.plot(t,[float(r[col]) for r in rows],color=color,label=names[e.policy],lw=1.5)
        values = score(model,e)
        ax[2].plot(e.t,values,color=color,label=names[e.policy],lw=1.5)
        fired = alerts(e.t,values,model["threshold"])
        ax[2].scatter(e.t[fired],values[fired],color=color,s=30,zorder=5)
    for axis in ax:
        axis.axvspan(dp.duration-.5,dp.duration-.1,color="#BBDDD0",alpha=.55)
        axis.axvline(dp.duration,color=colors[dp.policy],lw=1,ls=":")
        axis.grid(alpha=.18)
        axis.spines[["top","right"]].set_visible(False)
    ax[0].axhline(.8,color="#60747B",ls="--",lw=.9)
    ax[1].axhline(1.,color="#60747B",ls="--",lw=.9)
    ax[2].axhline(model["threshold"],color="#60747B",ls="--",lw=.9,label="Alarm threshold")
    ax[0].set_ylabel("Torso height (m)")
    ax[1].set_ylabel("Absolute tilt (rad)")
    ax[2].set_ylabel("Model score")
    ax[2].set_xlabel("Simulation time (s)")
    ax[0].legend(loc="upper right",frameon=False,ncol=2)
    ax[2].legend(loc="upper right",frameon=False)
    ax[2].set_ylim(-.03,1.03)
    fig.suptitle(f"Held-out paired example, seed {seed}  |  Validation-selected model {key}",fontsize=12,fontweight="bold")
    fig.savefig(root / "figures" / "paired_warning_example.png",dpi=200)
    fig.savefig(root / "figures" / "paired_warning_example.pdf")
    plt.close(fig)
    dump(root / "case_selection.json", dict(seed=seed, model=key, selection="First sorted test seed with pretrained fall and fine-tuned timeout, without inspecting alarms",
         pretrained_end_s=dp.duration, finetuned_end_s=dppo.duration,
         score_plot="Timeout final incomplete horizon is omitted from score evaluation. Raw state plots include terminal states for context only."))


if __name__ == "__main__":
    main()
