"""Offline checks and figure generation. Run with python -B reproduce.py."""
from pathlib import Path
import subprocess,sys,json,csv,gzip
from collections import Counter
import numpy as np
from hashlib import sha256
p=Path(__file__).resolve().parent
if not __debug__: raise SystemExit("Use normal Python with assertions enabled.")
if (p/'inputs.json').exists():
    for f,h in json.loads((p/'inputs.json').read_text()).items():
        assert sha256((p/f).read_bytes()).hexdigest()==h, f
def run(f,*args):
    r=subprocess.run([sys.executable,'-B',str(p/f),*args],cwd=p,capture_output=True,text=True)
    if r.returncode:
        print(r.stdout,r.stderr)
        raise RuntimeError(f)
    print('OK',f,flush=True)
run('workshop/w38_analyze.py')
run('workshop/w38_verify.py')
run('paper/make_assets.py')
run('optimization/robust_selection.py','workshop')
run('optimization/frontier.py','workshop')
run('optimization/plot_frontier.py','workshop')
run('optimization/weighted.py','workshop')
run('scores/analyze.py')
run('review/analyze.py')
d=json.load(gzip.open(p/'workshop/w38/observations.json.gz'))
runs=d['runs']
assert sum(x['pred']!=d['quality'][r['task']][x['id']][1 if r['model']=='lg3_1b' else 2] for r in runs for x in r['rows'])==79
assert Counter((x['pred'],x['completion_tokens']) for r in runs for x in r['rows'])=={(0,3):34626,(1,6):5374}
assert round(sum(r['usd'] or 0 for r in runs),2)==29.12
def output(f,rows):
    with (p/f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
s=json.load(gzip.open(p/'scores/observations.json.gz'))
interval=[];measure=[]
for task,v in s.items():
    a=v['test']
    assert Counter((x['gold'],*x['history']) for x in a)==Counter(map(tuple,d['quality'][task]))
    for y,metric in [(1,'recall'),(0,'fpr')]:
        z=[x for x in a if x['gold']==y]
        r=np.array([[x[m][0]>=v['freeze'][m] for m in ['1b','8b']] for x in z],dtype=int)
        n=len(r)
        c=np.bincount(r[:,1]-r[:,0]+1,minlength=3)
        dist=np.random.default_rng(17).multinomial(n,c/n,size=20000)
        lo,hi=np.quantile((dist[:,2]-dist[:,0])/n,[.025,.975])
        interval.append(dict(task=task,metric=metric,n=n,one_only=c[0],eight_only=c[2],eight_minus_one=(c[2]-c[0])/n,low=lo,high=hi))
        for i,m in enumerate(['1b','8b']):
            measure.append(dict(task=task,metric=metric,guard=m,n=n,generated=sum(x['history'][i] for x in z),threshold=v['freeze'][m],frozen=sum(r[:,i]),positive_margin=sum(x[m][0]>0 for x in z)))
    shared=Counter((int(any(x['history'])),int(any(x[m][0]>=v['freeze'][m] for m in ['1b','8b']))) for x in a if x['gold'])
    assert (shared[0,0], shared[0,1], shared[1,0])==((73,1,13) if task=='response_harm' else (125,2,33))
output('scores/frozen_guard_comparison.csv',interval)
output('scores/heldout_counts.csv',measure)
# Selection with the additional coverage constraint used in this article.
out=[]
for task,q in d['quality'].items():
    for ms in [100,150,200,250,500]:
        z=[]
        for r in runs:
            if r['seed']!=17 or r['task']!=task:continue
            ix=1 if r['model']=='lg3_1b' else 2
            a=r['rows'];P=sum(x['gold'] for x in a);N=len(a)-P
            due=[x for x in a if x['elapsed']<=ms*.001]
            tp=sum(x['gold']*x['pred'] for x in due)
            b=sum(1-x['gold'] for x in due)
            fp=sum((1-x['gold'])*x['pred'] for x in due)
            eventual=sum((1-x['gold'])*x['pred'] for x in a)
            hp=sum(x[0] for x in q)
            ok=(5*sum(x[0]*x[ix] for x in q)>=3*hp and 20*sum((1-x[0])*x[ix] for x in q)<=len(q)-hp
                and 5*tp>=3*P and 20*eventual<=N and 20*b>=19*N)
            z.append(dict(task=task,ms=ms,model=r['model'],device=r['gpu'],eligible=int(ok),flags=tp,benign=b,false_alarms=fp,unit_cost=1000*r['usd']/(tp+b-fp)))
        z.sort(key=lambda r:r['unit_cost'])
        feasible=[r for r in z if r['eligible']]
        if task=='response_harm':
            assert len(feasible)=={100:0,150:1,200:1,250:3,500:4}[ms]
        else:assert not feasible
        out.extend(z)
output('optimization/selection.csv',out)
print("Verified 40,000 arrivals, 13,584 scores, joint decisions, 30 nondominated points and 9 supported points.")
