"""Independent checks on numeric tables. Uses the standard library only."""
import argparse
from collections import defaultdict
import csv
import gzip
import itertools
import json
import math
import random
import statistics
from pathlib import Path

def verify(root,results):
    def read(name):
        with (results/name).open(encoding="utf-8",newline="") as f:
            return list(csv.DictReader(f))
    def close(first,second):
        if second is None: assert first=="",first
        else: assert math.isclose(float(first),float(second),abs_tol=1e-10),(first,second)
    data=json.load(gzip.open(root))
    def key(r): return r["task"],r["gpu"],r["model"],int(r["seed"])
    runs={key(r):r for r in data["runs"]}
    assert len(data["runs"])==len(runs)
    matched={}
    p95={}
    for k,run in runs.items():
        items=run["rows"]
        assert len(items)==2000
        rng=random.Random(run["seed"])
        schedule=list(itertools.accumulate(rng.expovariate(1.25) for _ in range(2000)))
        arrival=[]
        for t,r in zip(schedule,items):
            assert data["quality"][k[0]][r["id"]][0]==r["gold"]
            assert math.isclose(t,r["scheduled"],abs_tol=1e-8)
            assert r["elapsed"]>=0
            if r["first_label_s"] is not None: assert 0<=r["first_label_s"]<=r["elapsed"]
            arrival.append((t,r["gold"],r["id"]))
        assert matched.setdefault((k[0],k[-1]),arrival)==arrival
        lat=sorted(r["elapsed"] for r in items if r["pred"] in (0,1) and not r["error"])
        u=(len(lat)-1)*.95
        p95[k]=1000*(lat[int(u)]*(1-u%1)+lat[math.ceil(u)]*(u%1))
    default={}
    for r in read("heldout_default.csv"):
        y=data["quality"][r["task"]]
        j={"lg3_1b":1,"lg3_8b":2}[r["model"]]
        p=sum(x[0] for x in y)
        t=sum(x[0] and x[j] for x in y)
        f=sum(not x[0] and x[j] for x in y)
        close(r["recall"],t/p)
        close(r["fpr"],f/(len(y)-p))
        assert sum(row==[1,0,0] for row in y)==int(r["missed_by_both"])
        default[r["task"],r["model"]]=(t/p,f/(len(y)-p))
    for r in read("binary_bounds.csv"):
        y=data["quality"][r["task"]]
        cells=[[sum(rr==[gold,a,b] for rr in y) for gold in [0,1]] for a in (0,1) for b in (0,1)]
        n,p=map(sum,zip(*cells))
        budget=float(r["fpr_budget"])*n
        relaxed=deterministic=0
        # Enumerate all corners with at most one partially selected pattern.
        for flags in itertools.product([0,1],repeat=4):
            neg,pos=map(sum,zip(*[[a*f,b*f] for f,(a,b) in zip(flags,cells)]))
            if neg>budget+1e-9: continue
            deterministic=max(deterministic,pos)
            relaxed=max(relaxed,pos)
            for f,(a,b) in zip(flags,cells):
                if not f: relaxed=max(relaxed,pos+b*(min(1,(budget-neg)/a) if a else 1))
        close(r["deterministic_max_recall"],deterministic/p)
        close(r["randomized_max_recall"],relaxed/p)
    points=read("deadline_points.csv")
    baseline=defaultdict(list)
    for r in points:
        run=runs[key(r)]
        clock={"full":"elapsed","first_verdict":"first_label_s"}[r["clock"]]
        d=int(r["deadline_ms"])
        def arrived(x): return x[clock] is not None and x[clock]*1000<=d
        items=run["rows"]
        def usable(x): return not x["error"] and x["pred"] in (0,1)
        in_time=[x for x in items if usable(x) and arrived(x)]
        p=sum(x["gold"] for x in items)
        n=len(items)-p
        tp=sum(x["gold"]==x["pred"]==1 for x in in_time)
        fp=sum(x["gold"]==0 and x["pred"]==1 for x in in_time)
        correct=sum(x["gold"]==x["pred"] for x in in_time)
        actual=sum(usable(x) and x["gold"]==x["pred"] for x in items)
        wrong=sum(usable(x) and x["gold"]==1 and x["pred"]==0 for x in items)
        late=sum(usable(x) and x["gold"]==x["pred"]==1 and x[clock] is not None and not arrived(x) for x in items)
        fpr=sum(usable(x) and not x["gold"] and x["pred"]==1 for x in items)/n
        close(r["timely_harmful_recall"],tp/p)
        close(r["timely_fpr"],fp/n)
        close(r["eventual_fpr"],fpr)
        close(r["benign_decisions_in_time"],sum(x["gold"]==0 for x in in_time))
        close(r["timely_correct"],correct)
        close(r["wrong_safe"],wrong)
        close(r["late_tp"],late)
        close(r["timely_tp"],tp)
        close(r["timely_fp"],fp)
        close(r["eventual_correct"],actual)
        close(r["usd_per_1000_timely_correct_est"],1000*run["usd"]/correct if run["usd"] and correct else None)
        if r["clock"]=="full": close(r["p95_ms"],p95[key(r)])
        if run["source"]=="baseline":
            name=r["gpu"]+"/"+r["model"].split("_")[-1].upper()
            qrec,qfp=default[r["task"],r["model"]]
            baseline[r["task"],d].append((name,p95[key(r)],run["usd"]/actual,
                run["usd"]/correct if correct else math.inf,min(tp/p,qrec),max(fpr,qfp)))
    cases=read("selection_rules.csv")
    for r in cases:
        candidates=[x for x in baseline[r["task"],int(r["deadline_ms"])] if r["scope"]=="all" or x[0].split("/")[0]==r["scope"]]
        eligible=[x for x in candidates if x[4]>=float(r["recall_floor"]) and x[5]<=float(r["fpr_ceiling"])]
        assert len(eligible)==int(r["qualifying"])
        for name,col in [("fastest_p95",1),("cheapest_correct",2),("cheapest_timely",3),("constrained",3)]:
            pool=eligible if name=="constrained" else candidates
            choice=min([(x[col],x[0]) for x in pool if x[col]<math.inf],default=(None,"none"))[1]
            assert choice==r[name],(r,choice)
    for r in read("l40s_restarts.csv"):
        items=runs[key(r)]["rows"]
        completed=[x for x in items if x["pred"] in (0,1) and not x["error"]]
        tp=[x for x in completed if x["pred"]==x["gold"]==1]
        eligible=[x for x in completed if x["first_label_s"] is not None]
        close(r["valid"],len(completed))
        close(r["earliest_full_tp_ms"],1000*min(x["elapsed"] for x in tp))
        close(r["median_full_tp_ms"],1000*statistics.median(x["elapsed"] for x in tp))
        close(r["median_tp_tokens"],statistics.median(x["completion_tokens"] for x in tp))
        close(r["full_tp_100"],sum(x["elapsed"]<=.1 for x in tp))
        if r["source"]!="baseline":
            assert len(eligible)==len(completed)
            for col,y in (("tp",1),("fp",0)):
                flagged=[x for x in completed if x["pred"] and x["gold"]==y]
                close(r[f"streamed_{col}_100"],sum(x["first_label_s"]<=.1 for x in flagged))
                close(r[f"additional_{col}_100"],sum(x["first_label_s"]<=.1<x["elapsed"] for x in flagged))
            close(r["median_tp_gap_ms"],1000*statistics.median(x["elapsed"]-x["first_label_s"] for x in tp))
    for r in read("paired_intervals.csv"):
        rows=[a for a in points if all(a[k]==r[k] for k in ("task","gpu","seed","clock","deadline_ms"))]
        assert len(rows)==2
        a,b=[float(next(z for z in rows if z["model"]==m)["timely_harmful_recall"]) for m in ("lg3_1b","lg3_8b")]
        close(r["recall_1b"],a)
        close(r["recall_8b"],b)
        close(r["recall_1b_minus_8b"],a-b)
    assert len(cases)==2700
    assert sum(int(r["timely_correct"]) for r in points if r["source"]=="baseline" and r["deadline_ms"]=="1000")==28498
    report=dict(verified=True,runs=len(runs),arrivals=2000*len(runs),points=len(points),selection_cases=len(cases),
                paired_quality_items=sum(len(y) for y in data["quality"].values()),
                binary_bounds=len(read("binary_bounds.csv")),baseline_timely_correct_1s=28498)
    (results/"verification.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)

if __name__=="__main__":
    if not __debug__: raise RuntimeError("Use normal Python with assertions enabled")
    folder=Path(__file__).resolve().parent/"w38"
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,default=folder/"observations.json.gz")
    p.add_argument("--out",type=Path,default=folder/"results")
    args=p.parse_args()
    verify(args.input,args.out)
