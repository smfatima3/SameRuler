"""Empirical minimum deadline for a fixed cost ceiling, on the priced seed-17 traces."""
from pathlib import Path
from bisect import bisect_right
import json, gzip, csv, math, sys
p=Path(__file__).resolve().parent
root=Path(sys.argv[1]) if len(sys.argv)>1 else p.parent/'.'/'workshop'
ds=json.loads(gzip.decompress((root/'w38/observations.json.gz').read_bytes()))
def kth(xs,n):return 0 if n==0 else (xs[n-1] if len(xs)>=n else math.inf)
def evaluate(run,rho,alpha,gamma,cap):
    rows=run['rows']
    assert all(not r['error'] for r in rows)
    a=ds['quality'][run['task']]
    m=1 if run['model']=='lg3_1b' else 2
    Q=sum(y[0] for y in a)
    hrec=sum(y[m] for y in a if y[0])/Q
    hfpr=sum(y[m] for y in a if not y[0])/(len(a)-Q)
    P=sum(x['gold'] for x in rows)
    N=len(rows)-P
    fp=sum(x['pred'] for x in rows if not x['gold'])
    if hrec<rho or hfpr>alpha or fp/N>alpha:return None
    h=sorted(x['elapsed']*1000 for x in rows if x['gold']==1 and x['pred']==1)
    b=sorted(x['elapsed']*1000 for x in rows if x['gold']==0)
    c=sorted(x['elapsed']*1000 for x in rows if x['gold']==x['pred'])
    nh,nb,nc=math.ceil(P*rho),math.ceil(N*gamma),math.ceil(1000*run['usd']/cap)
    d=max(kth(h,nh),kth(b,nb),kth(c,nc))
    if not math.isfinite(d):return None
    def ok(t):return bisect_right(h,t)>=nh and bisect_right(b,t)>=nb and bisect_right(c,t)*cap>=1000*run['usd']
    assert ok(d) and not ok(math.nextafter(d,-math.inf))
    assert min(t for t in sorted(set(h+b+c)) if ok(t))==d
    return d,run['gpu'],run['model'],bisect_right(h,d),bisect_right(b,d),bisect_right(c,d),1000*run['usd']/bisect_right(c,d),kth(h,nh),kth(b,nb),kth(c,nc)
with (p/'frontier.csv').open('w',newline='') as f:
 w=csv.writer(f)
 w.writerow('recall fpr coverage price_cap ms gpu model flags benign correct price recall_ms coverage_ms cost_ms'.split())
 for alpha in [.05,.075]:
    for gamma in [0,.95]:
      for rho in [.5,.55,.60,.61,.62,.65,.95]:
        for cap in [math.inf,1.25,1.23,1.2,1.1,1.,.95,.91,.905,.90,.89,.87,.85,.83,.82,.815,.81,.8]:
            results=[x for run in ds['runs'] if run['task']=='response_harm' and run['seed']==17 if (x:=evaluate(run,rho,alpha,gamma,cap))]
            row=min(results) if results else ['']*10
            w.writerow([rho,alpha,gamma,cap,*row])
            if gamma==.95 and rho==.6 and alpha==.05:
                print(cap,*(round(x,4) if isinstance(x,float) else x for x in row))
            if rho==.6 and alpha==.05 and cap==math.inf:print('All eligible',gamma,sorted(results))
