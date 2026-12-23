"""Compare five nested fall predictors. Run python ablation.py --demo to practice."""
import argparse
from pathlib import Path
from statistics import median
import sys
import warnings

import numpy as np
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import demo
from fall import load, split, counts, choose, evaluate, write_csv, dump, alerts
from monitor import NAMES, HISTORY, MIN_LEAD, HORIZON, REARM

# Only these input columns change. History.add() in monitor.py computes all ten.
A = ("height_m",)
B = A + ("tilt_rad",)
C = B + ("forward_mps", "vertical_mps")
D = C + ("tilt_rate_rad_s",)
E = D + tuple("change_" + k for k in D)
EXPERIMENTS = {"A": A, "B": B, "C": C, "D": D, "E": E}
LABELS = ["Torso height", "Add torso tilt", "Add forward and vertical speed",
          "Add angular speed", "Add five changes over time"]
if set(E) != set(NAMES):
    raise ValueError("Use the monitor.py and record.py included with this kit.")

# scikit-learn 1.10 introduced alpha = 1/C. Preserve the unit regularization
# strength on both APIs, and record the actual argument sent to the solver.
REGRESSION = dict(solver="lbfgs", max_iter=1500)
REGRESSION["alpha" if "alpha" in LogisticRegression().get_params() else "C"] = 1.0


def fit(train_x, train_y, names):
    """Fit both scaling and regression only on training rows, using the selected inputs."""
    index = [NAMES.index(name) for name in names]
    x = train_x[:, index]
    scaler = StandardScaler().fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LogisticRegression(**REGRESSION)
        model.fit(scaler.transform(x), train_y)

    def score(ep):
        if len(ep.t) == 0:
            return np.empty(0)
        return model.predict_proba(scaler.transform(ep.features[:, index]))[:, 1]

    # Use the original monitor format. Omitted inputs have zero weight.
    mean, scale, w = np.zeros(len(NAMES)), np.ones(len(NAMES)), np.zeros(len(NAMES))
    mean[index], scale[index], w[index] = scaler.mean_, scaler.scale_, model.coef_[0]
    params = dict(features=NAMES, active_features=names, mean=mean.tolist(),
                  scale=scale.tolist(), weights=w.tolist(), bias=float(model.intercept_[0]))
    return score, params


def ms(x):
    return None if x is None else round(1000*x, 3)


def row_for(key, names, threshold, summary):
    return dict(experiment=key, inputs=len(names), features=" + ".join(names),
                score_threshold=threshold, timely=summary["timely"], falls=summary["falls"],
                timely_percent=round(100*summary["timely_recall"], 3),
                median_timely_lead_ms=ms(summary["median_timely_lead_s"]),
                late_only=summary["late_only"], missed=summary["missed"],
                false_alerts=summary["false_alerts"],
                background_minutes=round(summary["background_minutes"], 6),
                false_alarms_per_min=round(summary["false_alerts_per_min"], 6),
                average_precision=round(summary["average_precision"], 6))


def paired(results):
    """Only compare warning times when both models caught the same fall in time."""
    changes = []
    for prev, new in (("A","B"), ("B","C"), ("C","D"), ("D","E"), ("A","E")):
        before, after = results[prev], results[new]
        gained, lost, diffs = 0, 0, []
        for old, current in zip(before, after):
            if old["episode"] != current["episode"]:
                raise ValueError("Cannot pair episodes across feature sets.")
            if old["end"] != "fall":
                continue
            a, b = old["lead_s"], current["lead_s"]
            if a is not None and b is not None:
                diffs.append(b-a)
            elif b is not None:
                gained += 1
            elif a is not None:
                lost += 1
        delta = sum(b["false_alerts"] - a["false_alerts"] for a,b in zip(before,after))
        changes.append(dict(before=prev, after=new, gained_timely=gained, lost_timely=lost,
                            both_timely=len(diffs), median_paired_lead_change_ms=ms(median(diffs)) if diffs else None,
                            false_alert_count_change=delta))
    return changes


def run_one(files, robot, out, args):
    data = load(files, robot)
    synthetic = data[0].policy.startswith("DEMO_")
    if not args.demo and synthetic:
        print("  Artificial data detected. This run is only a demonstration.")
    print(f"  {len(data)} episodes, {counts(data)['falls']} fall tags, {counts(data)['seeds']} start groups")
    if len({ep.policy for ep in data}) > 1:
        print("  Several policies present. Results describe the pooled sample.")
    train, valid, test = split(data, args.seed)
    parts = {"train": train, "validation": valid, "test": test}
    cfg = dict(robot=robot, synthetic=synthetic, split_seed=args.seed,
               files=[Path(f).name for f in files], policies=sorted({ep.policy for ep in data}),
               numbers={k: counts(v) for k,v in parts.items()},
               history_s=HISTORY, horizon_s=HORIZON, minimum_lead_s=MIN_LEAD, rearm_s=REARM,
               validation_false_alarms_per_min=args.budget, features=EXPERIMENTS,
               regression=REGRESSION,
               sklearn=sklearn.__version__, numpy=np.__version__)
    x = np.vstack([ep.features for ep in train])
    y = np.concatenate([ep.y for ep in train])

    # Lock every threshold before scoring the test set. All runs use identical episodes.
    candidates = {}
    validation = []
    for key, names in EXPERIMENTS.items():
        predictor, params = fit(x, y, names)
        scores = [predictor(ep) for ep in valid]
        th, _ = choose(valid, scores, args.budget)
        stat, _ = evaluate(valid, scores, th, detailed=True)
        validation.append(row_for(key, names, th, stat))
        params.update(robot=robot, experiment=key, threshold=th, synthetic=synthetic,
                      history=HISTORY, horizon=HORIZON, rearm=REARM)
        candidates[key] = (predictor, params)

    rows, results = [], {}
    print(f"  Single split: {len(train)} train / {len(valid)} validation / {len(test)} test episodes")
    print(f"  Background observed on test: {sum(ep.exposure for ep in test):.3f} seconds")
    print("  Model   Timely     Median lead     False alerts   False alarms/min")
    for key, (predictor, params) in candidates.items():
        stats, results[key] = evaluate(test, [predictor(ep) for ep in test],
                                       params["threshold"], detailed=True)
        row = row_for(key, EXPERIMENTS[key], params["threshold"], stats)
        rows.append(row)
        n = f"{row['timely']}/{row['falls']}"
        lead = row["median_timely_lead_ms"]
        timing = "n/a" if lead is None else f"{lead:g} ms"
        print(f"    {key}     {n:<10} {timing:<15} {row['false_alerts']:<14} {row['false_alarms_per_min']:.3f}")
    notes = []
    if synthetic:
        notes.append("SYNTHETIC PRACTICE ONLY. The inputs come from demo.py.")
    if rows[0]["falls"] < 10 or rows[0]["background_minutes"] < 1:
        notes.append("Small test sample. Use the numbers to check the workflow before collecting more cases.")
    if all(ep.end=="fall" for ep in data):
        notes.append("All runs end in falls. False alarm rates cover only earlier parts of failed attempts.")
    if any(ep.end=="other" for ep in data):
        notes.append("Review 'other' tags. They are treated as censored endings.")
    if cfg["numbers"]["test"]["too_short_for_timely_warning"]:
        notes.append("Some falls occurred too soon for a timely warning. They are included in the denominator.")
    inactive = [r["experiment"] for r in validation if r["timely"]==0]
    if inactive:
        notes.append("No timely validation detections within the alarm budget for " + ", ".join(inactive) +
                     ". A threshold can suppress all alarms.")
    above = [r["experiment"] for r in rows if r["false_alarms_per_min"]>args.budget+1e-6]
    if above:
        notes.append("Test false alarms exceeded the validation target for " + ", ".join(above) + ".")
    for note in notes:
        print("  " + note)
    cfg["notes"] = notes
    out.mkdir(parents=True, exist_ok=False)
    (out/"models").mkdir()
    for key, (_,params) in candidates.items():
        dump(out/"models"/(key+".json"), params)
    dump(out/"settings.json", cfg)
    write_csv(out/"splits.csv", [dict(episode=e.episode, seed=e.seed, policy=e.policy,
              split=k, end=e.end) for k,part in parts.items() for e in part])
    write_csv(out/"validation.csv",validation)
    write_csv(out/"comparison.csv",rows)
    write_csv(out/"paired_changes.csv",paired(results))
    write_csv(out/"test_episodes.csv", [dict(experiment=key, **r) for key,v in results.items() for r in v])
    chart(rows,cfg,out/"comparison.png")
    print("  Open",out.resolve()/"comparison.png")
    if getattr(args, "rotate_pairs", False):
        rotate_pilot(data, out/"sensitivity", args, parts, results)


def rotate_pilot(data, folder, args, original_parts, original_results):
    """Rotate the same 10 pilot starts through five disjoint test pairs.

    Each fold gets a new fit and a new validation threshold. The original
    two test episodes appear in fold one only. No extra data are assumed.
    """
    groups = sorted({e.seed for e in data})
    if len(data) != 10 or len(groups) != 10 or not all(e.end == "fall" for e in data):
        print("  Skipped rotations. This extra check needs ten different starts, all tagged fall.")
        return
    if any(not e.y.any() or not (e.y == 0).any() for e in data):
        print("  Skipped rotations. Each pilot run must have both fall and background samples.")
        return
    pairs = np.random.default_rng(args.seed).permutation(groups).reshape(5, 2).tolist()
    folds, details, summaries = [], [], []
    for i in range(5):
        test_ids, val_ids = pairs[i], pairs[(i + 1) % 5]
        test = [e for e in data if e.seed in test_ids]
        val = [e for e in data if e.seed in val_ids]
        train = [e for e in data if e.seed not in test_ids + val_ids]
        parts = {"train": train, "validation": val, "test": test}
        if i == 0 and any([e.seed for e in part] != [e.seed for e in original_parts[k]]
                          for k, part in parts.items()):
            raise ValueError("First rotation does not match the single split.")
        folds.append(dict(fold=i+1, **{k: " ".join(e.seed for e in v) for k,v in parts.items()}))
        x = np.vstack([e.features for e in train])
        y = np.concatenate([e.y for e in train])
        for key, names in EXPERIMENTS.items():
            score, _ = fit(x, y, names)
            th, valid = choose(val, [score(e) for e in val], args.budget)
            scores = [score(e) for e in test]
            _, rows = evaluate(test, scores, th, detailed=True)
            if i == 0 and rows != original_results[key]:
                raise ValueError("First rotation and single-split alert outcomes differ.")
            for e, values, row in zip(test, scores, rows):
                times = e.t[alerts(e.t, values, th)]
                leads = [round((e.duration - t) * 1000) for t in times]
                details.append(dict(fold=i+1, model=key, seed=e.seed, threshold=th,
                                    validation_timely=valid["timely"], test_end_s=e.duration,
                                    alert_times_s=" ".join(f"{t:.3f}" for t in times),
                                    alert_leads_ms=" ".join(map(str, leads)), result=row["result"],
                                    timely_lead_ms=ms(row["lead_s"]), false_alerts=row["false_alerts"],
                                    background_s=round(row["background_s"], 6)))
    print("\n  Exploratory rotations: each of the same 10 starts tested once")
    print("  Model   Timely     Median lead     False alerts   False alarms/min")
    for key in EXPERIMENTS:
        cases = [row for row in details if row["model"] == key]
        if len(cases) != 10 or len({row["seed"] for row in cases}) != 10:
            raise ValueError("A test start is missing or duplicated.")
        leads = [r["timely_lead_ms"] for r in cases if r["result"] == "timely"]
        false = sum(r["false_alerts"] for r in cases)
        seconds = sum(r["background_s"] for r in cases)
        lead = median(leads) if leads else None
        rate = false * 60 / seconds
        summaries.append(dict(model=key, fall_tags=len(cases), timely=len(leads),
                              late_only=sum(r["result"] == "late_only" for r in cases),
                              missed=sum(r["result"] == "missed" for r in cases),
                              median_timely_ms=lead, false_alerts=false, background_s=round(seconds, 4),
                              false_per_background_min=round(rate, 4)))
        count = f"{len(leads)}/{len(cases)}"
        timing = "n/a" if lead is None else f"{lead:g} ms"
        print(f"    {key}     {count:<10} {timing:<15} {false:<14} {rate:.3f}")
    folder.mkdir()
    write_csv(folder/"folds.csv", folds)
    write_csv(folder/"predictions.csv", details)
    write_csv(folder/"summary.csv", summaries)
    print("  Includes the first pair. Do not add these counts to the single split.")
    print("  Open", folder.resolve()/"summary.csv")


def chart(rows, cfg, path):
    """Write a single-page visual comparison with explicit event counts and common scales."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    navy, teal, orange, grey = "#153444", "#057568", "#ac491e", "#486372"
    title = "Humanoid" if cfg["robot"]=="humanoid" else "Walker2d"
    fig=plt.figure(figsize=(12.5,6.8), dpi=155, facecolor="white")
    ax=fig.add_axes([0,0,1,1]); ax.set(xlim=(0,1),ylim=(0,1));ax.axis("off")
    def text(x,y,s,sz=11,c=navy,bold=False,align="left"):
        ax.text(x,y,s,va="center",ha=align,color=c,fontsize=sz,
                fontweight="bold" if bold else "normal")
    def box(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,fc=c,ec="none"))
    tag="SYNTHETIC PRACTICE   /   NO ROBOT MEASUREMENTS" if cfg["synthetic"] else "HELD-OUT EPISODES   /   "+("PILOT" if rows[0]["falls"]<10 or rows[0]["background_minutes"]<1 else "EVALUATION")
    box(0,.983,1,.017,teal)
    text(.04,.925,tag,10,orange if cfg["synthetic"] else teal,True)
    text(.04,.85,title+" fall warnings by feature set",22,navy,True)
    n=cfg["numbers"]["test"]
    text(.04,.781,f"{n['episodes']} test episodes   /   {n['falls']} falls   /   {rows[0]['background_minutes']:.2f} background minutes   /   Same starts for all five models",11,grey)
    box(.035,.678,.93,.063,"#e9f2f0")
    for x,s in ((.048,"INPUTS"),(.380,"TIMELY / FALLS"),(.673,"MEDIAN LEAD"),(.84,"FALSE / MIN")):
        text(x,.71,s,10,teal,True)
    for i,r in enumerate(rows):
        y=.627-.089*i
        if i%2: box(.035,y-.043,.93,.086,"#f6f8f9")
        text(.05,y,r["experiment"],13,teal,True)
        text(.089,y,LABELS[i],11)
        box(.38,y-.011,.138,.022,"#e0e9e9")
        box(.38,y-.011,.138*r["timely"]/r["falls"],.022,teal)
        text(.537,y,f"{r['timely']} / {r['falls']}",11,navy,True)
        lead=r["median_timely_lead_ms"]
        text(.673,y,"—" if lead is None else f"{lead:g} ms",12,navy,True)
        rate=r["false_alarms_per_min"]
        text(.84,y,f"{rate:.2f}",12,orange if rate>cfg["validation_false_alarms_per_min"] else navy,True)
    box(.035,.214,.93,.0015,"#d5e4e5")
    text(.043,.172,"Each row keeps all preceding inputs. E adds the changes in all five signals over about 0.20 s.",11,navy,True)
    text(.043,.125,"The median includes timely alerts only (100–500 ms before a fall). A dash means no timely alerts.",10.5,grey)
    text(.043,.079,f"Thresholds were chosen on validation runs with a target of at most {cfg['validation_false_alarms_per_min']:g} false alarms per background minute.",10.5,grey)
    fig.savefig(path)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo",action="store_true",help="create both artificial datasets and run A to E")
    p.add_argument("--rotate-pairs",action="store_true",
                   help="also run the exploratory five rotations for the 10-fall Humanoid pilot")
    p.add_argument("--humanoid",nargs="+",metavar="CSV",help="K's Humanoid CSV file(s)")
    p.add_argument("--walker2d",nargs="+",metavar="CSV",help="Walker2d CSV file(s)")
    p.add_argument("--seed",type=int,default=42,help="group split seed, fixed before analysis")
    p.add_argument("--budget",type=float,default=2.,help="validation false alarms per background minute")
    p.add_argument("--out",type=Path,help="new output folder, default practice or results")
    args=p.parse_args()
    jobs={k:getattr(args,k) for k in ("humanoid","walker2d") if getattr(args,k)}
    if args.rotate_pairs and (args.demo or set(jobs) != {"humanoid"}):
        p.error("Use --rotate-pairs only with --humanoid and the 10-fall pilot CSV.")
    if args.demo and jobs:
        p.error("Run --demo separately from logged CSVs.")
    if not args.demo and not jobs:
        p.error("Use --demo or specify --humanoid humanoid_ddpg.csv and/or --walker2d walker.csv.")
    if args.seed<0 or not np.isfinite(args.budget) or args.budget<0:
        p.error("Choose a nonnegative seed and a finite nonnegative budget.")
    root=args.out or Path("practice" if args.demo else "results")
    if args.out and root.exists():
        p.error("Select a new output folder to preserve earlier results.")
    if not args.out:
        i=2
        original=root
        while root.exists():
            root=Path(str(original)+"_"+str(i))
            i+=1
    root.mkdir(parents=True)
    if args.demo:
        print("Synthetic practice only. Use the real CSVs for the study.")
        for robot in ("humanoid","walker2d"):
            source=root/(robot+"_demo.csv")
            demo.make(source,robot)
            jobs[robot]=[source]
    failed=[]
    for robot,files in jobs.items():
        print("\n"+robot.upper())
        try:
            run_one(files,robot,root/robot,args)
        except (ValueError, OSError, ConvergenceWarning) as ex:
            message=f"{robot} could not complete. {ex}"
            print(message, file=sys.stderr)
            (root/(robot+"_message.txt")).write_text(message+"\n",encoding="utf-8")
            failed.append(robot)
    print("\nOutput folder",root.resolve())
    if failed:
        sys.exit(1)


if __name__=="__main__":
    main()
