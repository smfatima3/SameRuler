"""Reproduce four workshop analyses from numeric logs, with no network access."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import csv
import gzip
import itertools
import json
import math
import numpy as np

models=("lg3_1b","lg3_8b")
deadlines=(50,75,100,125,150,175,200,250,500,1000)
tasks=("response_harm","toxicity")

def write(path,rows):
    rows=list(rows)
    if not rows: return
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def quality(data):
    # Each row contains gold, 1B verdict, 8B verdict. There is no threshold tuning here.
    summaries=[]
    bins=[]
    bounds=[]
    for task,observations in data.items():
        table={f"{a}{b}":[0,0] for a,b in itertools.product([0,1],repeat=2)}
        for y,a,b in observations:
            table[f"{a}{b}"][y]+=1
        n,p=map(sum,zip(*table.values()))
        for pattern,(neg,pos) in table.items():
            bins.append(dict(task=task,verdict_1b=int(pattern[0]),verdict_8b=int(pattern[1]),benign=neg,harmful=pos))
        for j,model in enumerate(models):
            fp,tp=map(sum,zip(*(counts for pattern,counts in table.items() if pattern[j]=="1")))
            summaries.append(dict(task=task,model=model,harmful=p,benign=n,tp=tp,fn=p-tp,fp=fp,tn=n-fp,
                                  recall=tp/p,fpr=fp/n,missed_by_both=table["00"][1]))
        # Enumerate the 16 deterministic mappings and compare with an optimistic
        # fractional relaxation. An empirical bound uses the held-out labels and
        # is never a fitted deployment rule or a score threshold.
        order=sorted(table,key=lambda k:table[k][1]/table[k][0] if table[k][0] else math.inf,reverse=True)
        for limit in [0,.01,.02,.03,.04,.05,.06,.075,.10,.15,.20,1]:
            def evaluate(mask):
                active=[k for k,flag in zip(table,mask) if flag]
                fp=sum(table[k][0] for k in active)
                tp=sum(table[k][1] for k in active)
                return tp,-fp,"|".join(active) or "none"
            chosen=max(a for a in map(evaluate,itertools.product([0,1],repeat=4)) if -a[1]<=limit*n+1e-10)
            budget=limit*n
            recovered=0.
            fractions={}
            for k in order:
                neg,pos=table[k]
                prob=min(1.,max(0.,budget)/neg) if neg else 1.
                recovered+=pos*prob
                budget-=neg*prob
                fractions["p_flag_"+k]=prob
            assert recovered+1e-9>=chosen[0]
            bounds.append(dict(task=task,fpr_budget=limit,deterministic_max_recall=chosen[0]/p,
                deterministic_fpr=-chosen[1]/n,flag_patterns=chosen[2],randomized_max_recall=recovered/p,
                randomized_fpr=limit-budget/n,**dict(sorted(fractions.items()))))
    return summaries,bins,bounds

def key(run):
    return {k:run[k] for k in ("task","gpu","model","seed","source")}

def valid(r):
    return r["pred"] in (0,1) and not r["error"]

def rate(usd,num):
    return 1000*usd/num if usd is not None and num else None

def curves(run):
    rows=run["rows"]
    p=sum(r["gold"] for r in rows)
    n=len(rows)-p
    usd=run["usd"]
    wrong_safe=sum(valid(r) and r["gold"]==1 and r["pred"]==0 for r in rows)
    tp=sum(valid(r) and r["gold"]==1 and r["pred"]==1 for r in rows)
    fp=sum(valid(r) and r["gold"]==0 and r["pred"]==1 for r in rows)
    tn=sum(valid(r) and r["gold"]==0 and r["pred"]==0 for r in rows)
    clocks=[("full","elapsed")]
    if any(r["first_label_s"] is not None for r in rows): clocks.append(("first_verdict","first_label_s"))
    for clock,field in clocks:
        times=defaultdict(list)
        for r in rows:
            if valid(r) and r[field] is not None:
                times[r["gold"],r["pred"]].append(1000*r[field])
        ds=np.arange(0,1001,1)
        def by(gold,pred):
            return np.searchsorted(sorted(times[gold,pred]),ds,side="right").tolist()
        tps,tns,fps,fns=by(1,1),by(0,0),by(0,1),by(1,0)
        finished=[1000*r[field] for r in rows if valid(r) and r[field] is not None]
        p95_ms=float(np.percentile(finished,95))
        for d,t,b,f,s in zip(ds,tps,tns,fps,fns):
            late=len(times[1,1])-t
            unknown=tp-len(times[1,1])
            invalid=p-tp-wrong_safe
            assert t+late+unknown+wrong_safe+invalid==p
            yield dict(**key(run),clock=clock,deadline_ms=int(d),offered=len(rows),harmful=p,benign=n,
                timely_tp=t,timely_harmful_recall=t/p,late_tp=late,tp_clock_missing=unknown,
                wrong_safe=wrong_safe,timely_wrong_safe=s,invalid_harmful=invalid,eventual_tp=tp,
                timely_fp=f,timely_fpr=f/n,eventual_fp=fp,eventual_fpr=fp/n,timely_tn=b,
                benign_decisions_in_time=b+f,benign_decision_rate=(b+f)/n,benign_correct_rate=b/n,
                invalid_benign=n-tn-fp,timely_correct=t+b,timely_accuracy=(t+b)/len(rows),
                eventual_correct=tp+tn,p95_ms=p95_ms,allocated_usd_est=usd,
                usd_per_1000_correct_est=rate(usd,tp+tn),usd_per_1000_timely_correct_est=rate(usd,t+b),
                usd_per_1000_timely_tp_est=rate(usd,t))

def times(run):
    for label,condition in (("correct_harmful",lambda r:r["gold"]==r["pred"]==1),
                            ("correct_benign",lambda r:r["gold"]==r["pred"]==0),
                            ("wrong_safe",lambda r:r["gold"]==1 and r["pred"]==0),
                            ("false_alarm",lambda r:r["gold"]==0 and r["pred"]==1),
                            ("all_valid",lambda r:True)):
        selected=[r for r in run["rows"] if valid(r) and condition(r)]
        summary=dict(**key(run),outcome=label,n=len(selected))
        for name,get in (("full_ms",lambda r:r["elapsed"]*1000),
                         ("first_verdict_ms",lambda r:r["first_label_s"]*1000 if r["first_label_s"] is not None else None),
                         ("after_verdict_ms",lambda r:1000*(r["elapsed"]-r["first_label_s"]) if r["first_label_s"] is not None else None),
                         ("output_tokens",lambda r:r["completion_tokens"])):
            arr=[v for r in selected if (v:=get(r)) is not None]
            summary[name+"_available"]=len(arr)
            for q in (0,50,95,100):
                summary[name+"_"+("min" if q==0 else "max" if q==100 else f"p{q}")]=float(np.percentile(arr,q)) if arr else None
        summary["token_counts"]=json.dumps(dict(sorted(Counter(r["completion_tokens"] for r in selected
                                                              if r["completion_tokens"] is not None).items())))
        yield summary

def restart_details(runs):
    for run in runs:
        if run["gpu"]!="L40S" or run["task"]!="response_harm": continue
        rows=run["rows"]
        full=[r for r in rows if valid(r)]
        paired=[r for r in full if r["first_label_s"] is not None]
        def bad(in_time):
            return sum(x["pred"]==1 and x["gold"]==0 for x in in_time)
        def flags(in_time):
            return sum(x["pred"]==x["gold"]==1 for x in in_time)
        def arrived(source,field):
            return [x for x in source if x[field]<=.1]
        tp=[x for x in full if x["pred"]==x["gold"]==1]
        tp_streamed=[x for x in paired if x["pred"]==x["gold"]==1]
        final=arrived(full,"elapsed")
        early=arrived(paired,"first_label_s")
        def median(array):
            return float(np.median(array)) if array else None
        count=sum(x["gold"] for x in rows)
        yield dict(**key(run),host_cpu_cores=run.get("cpu_request",16),memory_mib=run.get("memory_mib",32768),
                   arrivals=len(rows),distinct_items=len({x["id"] for x in rows}),harmful=count,
                   distinct_harmful=len({x["id"] for x in rows if x["gold"]}),
                   valid=len(full),recorded_stream_labels=len(paired) if paired else None,
                   unique_prompt_lengths=len({x["prompt_tokens"] for x in full}),
                   dispatch_lag_p95_ms=float(np.percentile([r["dispatch_lag"]*1000 for r in full],95)),
                   full_tp_100=flags(final),full_recall_100=flags(final)/count,
                   full_fp_100=bad(final),eventual_tp=flags(full),eventual_fp=bad(full),
                   streamed_tp_100=flags(early) if paired else None,streamed_recall_100=flags(early)/count if paired else None,
                   streamed_fp_100=bad(early) if paired else None,
                   additional_tp_100=flags(early)-flags(arrived(paired,"elapsed")) if paired else None,
                   additional_fp_100=bad(early)-bad(arrived(paired,"elapsed")) if paired else None,
                   earliest_full_tp_ms=min(x["elapsed"]*1000 for x in tp),
                   median_full_tp_ms=median([x["elapsed"]*1000 for x in tp]),
                   median_streamed_tp_ms=median([x["first_label_s"]*1000 for x in tp_streamed]),
                   median_tp_gap_ms=median([1000*(x["elapsed"]-x["first_label_s"]) for x in tp_streamed]),
                   median_tp_tokens=median([x["completion_tokens"] for x in tp]))

def compare(rows,quality_rows):
    by_model={(r["task"],r["model"]):r for r in quality_rows}
    def name(row):
        return row["gpu"]+"/"+row["model"].replace("lg3_","").upper() if row else "none"
    def select(subset,field):
        candidates=[r for r in subset if r[field] is not None]
        return min(candidates,key=lambda r:(r[field],name(r))) if candidates else None
    for task in tasks:
        for scope in ("all",*sorted({r["gpu"] for r in rows})):
            for d in deadlines:
                candidates=[r for r in rows if r["task"]==task and r["source"]=="baseline" and
                            r["deadline_ms"]==d and (scope=="all" or r["gpu"]==scope)]
                assert len(candidates)==(8 if scope=="all" else 2)
                p95=select(candidates,"p95_ms")
                cost=select(candidates,"usd_per_1000_correct_est")
                timely=select(candidates,"usd_per_1000_timely_correct_est")
                for floor in (.40,.45,.50,.55,.60,.65,.70,.80,.95):
                    for ceiling in (.05,.075,.10):
                        def qualifies(r):
                            q=by_model[task,r["model"]]
                            return min(r["timely_harmful_recall"],q["recall"])>=floor and max(
                                q["fpr"],r["eventual_fpr"])<=ceiling
                        feasible=[r for r in candidates if qualifies(r)]
                        best=select(feasible,"usd_per_1000_timely_correct_est")
                        result=dict(task=task,scope=scope,deadline_ms=d,recall_floor=floor,fpr_ceiling=ceiling,
                                    candidates=len(candidates),qualifying=len(feasible))
                        for tag,row in (("fastest_p95",p95),("cheapest_correct",cost),
                                        ("cheapest_timely",timely),("constrained",best)):
                            result[tag]=name(row)
                            result[tag+"_harmful_recall_in_time"]=row["timely_harmful_recall"] if row else None
                            result[tag+"_usd_1k_timely"]=row["usd_per_1000_timely_correct_est"] if row else None
                            result[tag+"_qualifies"]=int(qualifies(row)) if row else None
                        yield result

def interval(runs):
    # Resample distinct source groups in pairs, keeping all arrivals in each sampled
    # group. These intervals describe variation in item mix within ONE stream.
    matched=defaultdict(dict)
    for run in runs:
        matched[run["task"],run["gpu"],run["seed"]][run["model"]]=run
    cutoffs=(100,150,250,1000)
    for (task,gpu,seed),parts in sorted(matched.items()):
        if set(parts)!=set(models): continue
        a,b=[parts[m]["rows"] for m in models]
        assert [(i["id"],i["gold"],i["scheduled"]) for i in a]==[(i["id"],i["gold"],i["scheduled"]) for i in b]
        for field,clock in (("elapsed","full"),("first_label_s","first_verdict")):
            if field!="elapsed" and any(not any(r[field] is not None for r in side) for side in (a,b)): continue
            groups=defaultdict(lambda:np.zeros((1+2*len(cutoffs),),dtype=int))
            def flags(r):
                return [int(valid(r) and r["pred"]==1 and r[field] is not None and r[field]*1000<=d) for d in cutoffs]
            for x,y in zip(a,b):
                if x["gold"]==1:
                    assert x["group"]==y["group"]
                    groups[x["group"]]+=np.array([1,*flags(x),*flags(y)])
            matrix=np.stack(list(groups.values()))
            def summarize(vals):
                one,eight=np.split(vals[:,1:]/vals[:,0:1],2,axis=1)
                return np.stack([one,eight,one-eight],axis=1)
            observed=summarize(matrix.sum(axis=0,keepdims=True))[0]
            rng=np.random.default_rng(1700+seed)
            chunks=[]
            for _ in range(50):
                sample=matrix[rng.integers(len(matrix),size=(200,len(matrix)))].sum(axis=1)
                chunks.append(summarize(sample))
            lo,hi=np.percentile(np.concatenate(chunks),[2.5,97.5],axis=0)
            for j,d in enumerate(cutoffs):
                row=dict(task=task,gpu=gpu,seed=seed,clock=clock,deadline_ms=d,
                         harmful_arrivals=int(matrix[:,0].sum()),harmful_groups=len(matrix))
                for i,metric in enumerate(("recall_1b","recall_8b","recall_1b_minus_8b")):
                    row[metric]=observed[i,j]
                    row[metric+"_lo"]=lo[i,j]
                    row[metric+"_hi"]=hi[i,j]
                yield row

def main():
    root=Path(__file__).resolve().parent/"w38"
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,default=root/"observations.json.gz")
    parser.add_argument("--out",type=Path,default=root/"results")
    args=parser.parse_args()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    data=json.load(gzip.open(args.input))
    runs=data["runs"]
    q,patterns,bounds=quality(data["quality"])
    write(out/"heldout_default.csv",q)
    write(out/"verdict_pairs.csv",patterns)
    write(out/"binary_bounds.csv",bounds)
    write(out/"timing.csv",(r for run in runs for r in times(run)))
    write(out/"l40s_restarts.csv",restart_details(runs))
    points=[r for run in runs for r in curves(run)]
    write(out/"deadline_curves.csv",points)
    chosen=[r for r in points if r["deadline_ms"] in deadlines]
    write(out/"deadline_points.csv",chosen)
    full=[r for r in chosen if r["clock"]=="full"]
    decisions=list(compare(full,q))
    write(out/"selection_rules.csv",decisions)
    write(out/"selection_examples.csv",(r for r in decisions if r["scope"]=="all" and
          r["recall_floor"] in (.50,.60,.95) and r["fpr_ceiling"]==.05 and r["deadline_ms"] in (100,150,250,1000)))
    write(out/"paired_intervals.csv",interval(runs))
    print(len(runs),"runs,",len(points),"deadline records,",len(decisions),"selection scenarios")
    for r in full:
        if r["deadline_ms"]==100 and r["task"]=="response_harm":
            print(r["gpu"],r["model"],r["seed"],r["timely_tp"],r["late_tp"],r["wrong_safe"],r["harmful"])

if __name__=="__main__": main()
