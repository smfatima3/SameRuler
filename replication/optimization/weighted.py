"""Rebuild the entire frontier for the policy in the paper, then test linear support.
Only the Python standard library is required. Costs and times are unrounded.
"""
from pathlib import Path
import json, csv, gzip, math, sys
from itertools import groupby
from fractions import Fraction as Q
from collections import Counter

here = Path(__file__).resolve().parent
path = Path(sys.argv[1]) if len(sys.argv)>1 else here.parent/'.'/'workshop'
data = json.loads(gzip.decompress((path/'w38/observations.json.gz').read_bytes()))
runs = [r for r in data['runs'] if r['seed']==17 and r['task']=='response_harm']
assert len(runs)==8
quality = data['quality']['response_harm']
events=[]
for run in runs:
    mi = {'lg3_1b':1,'lg3_8b':2}[run['model']]
    positive = sum(y[0] for y in quality)
    if 5*sum(y[0]*y[mi] for y in quality) < 3*positive: continue
    if 20*sum((1-y[0])*y[mi] for y in quality)>len(quality)-positive: continue
    a=run['rows']
    assert all(not x['error'] for x in a)
    p=sum(x['gold'] for x in a)
    n=len(a)-p
    if 20*sum(x['pred']*(1-x['gold']) for x in a)>n:continue
    tp=benign=correct=0
    for time,items in groupby(sorted(a,key=lambda x:x['elapsed']),key=lambda x:x['elapsed']):
        for x in items:
            tp+=x['gold']*x['pred']
            benign+=1-x['gold']
            correct+=x['gold']==x['pred']
        if tp*5>=p*3 and benign*20>=n*19 and correct:
            events.append((Q(str(time))*1000,Q(str(run['usd']))*1000/correct,run['gpu'],correct))

front=[]
for e in sorted(events):
    if not front or e[1]<front[-1][1]: front.append(e)
assert len(front)==30
with (here/'weighted_support.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['ms','usd_per_thousand','gpu','correct','lambda_min','lambda_max','supported'])
    eligible=[]
    for i,(d,c,g,n) in enumerate(front):
        # U_i + lambda*d_i <= U_j + lambda*d_j for all j.
        lo=max([Q(0)]+[(c-b)/(a-d) for a,b,_,_ in front[i+1:]])
        hi=min([(b-c)/(d-a) for a,b,_,_ in front[:i]] or [math.inf])
        if lo<=hi: eligible.append(i)
        w.writerow((float(d),float(c),g,n,float(lo),float(hi),int(lo<=hi)))
# Independent support check by the lower convex hull. Keep collinear points.
hull=[]
for i,(d,c,_,_) in enumerate(front):
    while len(hull)>1:
        s,u=front[hull[-2]][:2]
        t,v=front[hull[-1]][:2]
        if (t-s)*(c-v)>=(v-u)*(d-t):break
        hull.pop()
    hull.append(i)
assert hull==eligible and len(eligible)==9
v=next(i for i,e in enumerate(front) if e[1]<=Q('1.23'))
u=next(i for i,e in enumerate(front) if e[1]<=Q('1.00'))
assert v not in eligible
def slope(i,j):
    return (front[i][1]-front[j][1])/(front[j][0]-front[i][0])
print('Supported',len(eligible),'of',len(front), 'using linear weights. Zero-based indices',eligible)
print('$1.23 optimum',float(front[v][0]),float(front[v][1]))
print('Necessary lambda >=',float(slope(v,u)),'and <=',float(slope(0,v)))
for d,c,g,n in front:
    assert all(not (a<=d and b<=c and (a<d or b<c)) for a,b,_,_ in events)
other=here/'nondominated.csv'
if other.is_file():
    with other.open() as f:
        values=list(csv.DictReader(f))
    assert len(values)==len(front)
    for (d,c,g,n),r in zip(front,values):
        assert abs(float(d)-float(r['ms']))<1e-9 and abs(float(c)-float(r['unit_cost']))<1e-12
        assert g==r['device'] and n==int(r['timely_correct'])
print('All event and dominance checks passed.')

# Test the same queries after restricting allowable times to coarse grids.
# Round arrivals UP to the first allowed deadline, then recompute the envelope.
with (here/'grid_sensitivity.csv').open('w',newline='') as out:
    w=csv.writer(out)
    w.writerow(['step_ms','efficient','supported','budget','optimal_ms','supported_ms','opportunity_cost_ms'])
    for step in (0,1,5,10,20,25,50):
        grid=[]
        for t,c in sorted((Q(math.ceil(t/step)*step) if step else t,c) for t,c,_,_ in events):
            if not grid or c<grid[-1][1]: grid.append((t,c))
        def supported(i):
            d,c=grid[i]
            lo=max([(c-v)/(t-d) for t,v in grid[i+1:]]+[0])
            hi=min([(v-c)/(d-t) for t,v in grid[:i]]+[math.inf])
            return lo<=hi
        hull=[z for i,z in enumerate(grid) if supported(i)]
        cap=Q('1.23')
        d0=next(t for t,c in grid if c<=cap)
        d1=next(t for t,c in hull if c<=cap)
        if step==0: assert len(hull)==9 and round(float(d1-d0),1)==39.1
        if step==10: assert (len(grid),len(hull),d0,d1)==(15,7,180,220)
        w.writerow([step,len(grid),len(hull),float(cap),float(d0),float(d1),float(d1-d0)])
