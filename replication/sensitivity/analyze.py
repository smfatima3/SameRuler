"""SameRuler supplemental checks. Recompute with Python 3.11+ and NumPy.
All inference outputs are already recorded. No network, accelerator or credentials.
"""
import csv, gzip, json, math, itertools
from pathlib import Path
import numpy as np

p=Path(__file__).resolve().parent
src=p/'data'
out=p/'results'
out.mkdir(exist_ok=True)
def save(fn,rows):
    with (out/fn).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def read(fn):
    with (src/fn).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
d=json.loads(gzip.decompress((src/'observations.json.gz').read_bytes()))
q=d['quality']['response_harm']
gates=[(sum(y[i] for y in q if y[0])/284, sum(y[i] for y in q if not y[0])/1425) for i in (1,2)]
assert gates[0][1]>.05 and gates[1][1]<.05 and gates[1][0]>.60
runs={(r['gpu'],r['seed']):r for r in d['runs'] if r['task']=='response_harm' and r['model']=='lg3_8b'}
assert len(runs)==6
assert all(len(r['rows'])==2000 and not any(i['error'] for i in r['rows']) for r in runs.values())
gpus=['RTX-PRO-6000','A100-40GB','A100-80GB','L40S']

# Question 1. Test the directional substitution premium and billing reserve separately.
points=read('weighted_support.csv')
front=[(float(a['ms']),float(a['usd_per_thousand']),a['gpu'],int(a['supported']))for a in points]
assert len(front)==30 and sum(a[3] for a in front)==9
def envelope(c):
    pool=[]
    for device in gpus:
        r=runs[device,17]
        rows=r['rows']
        assert sum(i['gold'] for i in rows)==324 and sum(i['pred'] for i in rows if not i['gold'])<=.05*1676
        tp=b=good=0
        for x in sorted(rows,key=lambda z:z['elapsed']):
            good+=x['gold']==x['pred']
            tp+=x['gold']*x['pred']
            b+=1-x['gold']
            if tp>=195 and b>=1593:
                pool.append((x['elapsed']*1000,r['usd']*1000*c[device]/good,device))
    a=[]
    for z in sorted(pool):
        if not a or a[-1][1]>z[1]:
            a.append(z)
    return a
def is_supported(a,i):
    t,u,_=a[i]
    return max([0]+[(u-v)/(b-t)for b,v,_ in a[i+1:]])<=min([math.inf]+[(v-u)/(t-b)for b,v,_ in a[:i]])
base=envelope(dict.fromkeys(gpus,1))
assert len(base)==len(front)
for i,(t,v,g,s) in enumerate(front):
    b,u,h=base[i]
    assert abs(b-t)<1e-7 and abs(v-u)<1e-10 and g==h and s==is_supported(base,i)
sub=[]
for i,(t,v,g,s) in enumerate(front):
    if s:continue
    b,u,h,_=next(r for r in reversed(front[:i]) if r[3])
    assert g==h
    sub.append(dict(gpu=g,ms=t,unit_cost=v,faster_supported_ms=b,supported_unit_cost=u,
                    premium_pct=100*(u/v-1),distinct_at_1pct=int(u>1.01*v),distinct_at_2pct=int(u>1.02*v)))
save('substitution.csv',sub)
print('Unsupported by device and largest faster supported substitute premium (%)')
for g in gpus:
    a=[i['premium_pct'] for i in sub if i['gpu']==g]
    if a: print(g,len(a),max(a))
assert not any(x['distinct_at_1pct'] for x in sub)
choices=[]
for pct in [-2,-1,0,1,2]:
    for search in ['all','weighted_only']:
        b,u,g,_=next(x for x in front if x[1]*(1+pct/100)<=1.23 and (search=='all'or x[3]))
        choices.append(dict(common_cost_shift_pct=pct,budget=1.23,search=search,ms=b,device=g,adjusted_unit_cost=u*(1+pct/100)))
save('cost_cap.csv',choices)
# A common error for all deadlines in a run preserves its ordering.
# At all corners of the independent run-level box, the same 30 events are
# efficient. Terminal costs before each switch remain separated.
corners=[]
for eps in [.01,.02]:
    for errors in itertools.product([-eps,eps],repeat=4):
        a=envelope(dict(zip(gpus,[1+x for x in errors])))
        assert [(t,g) for t,u,g in a]==[(t,g) for t,u,g in base]
        z=[i for i in range(len(a)) if is_supported(a,i)]
        corners.append(dict(tolerance_pct=100*eps,**{g:100*x for g,x in zip(gpus,errors)},
                            efficient=len(a),supported=len(z),supported_event_indices_zero_based=' '.join(map(str,z))))
save('charge_corners.csv',corners)
# Are any unsupported points strictly above one fixed chord for the
# entire perturbation box? A linear gap attains a minimum at a corner.
robust=[]
for e in (.01,.02):
    for i,(d0,c0,g0,flag) in enumerate(front):
        if flag:continue
        def min_gap(left,right):
            dl,cl,gl,_=left
            dr,cr,gr,_=right
            u=(dr-d0)/(dr-dl)
            z=dict.fromkeys(gpus,0.)
            z[g0]+=c0
            z[gl]-=u*cl
            z[gr]-=(1-u)*cr
            return sum(z.values())-e*sum(abs(t) for t in z.values())
        bound=max(min_gap(a,b)for a in front[:i] for b in front[i+1:])
        supported_elsewhere=any(i in list(map(int,z['supported_event_indices_zero_based'].split())) for z in corners if z['tolerance_pct']==100*e)
        assert (bound>1e-10) != supported_elsewhere
        robust.append(dict(tolerance_pct=e*100,gpu=g0,ms=d0,minimum_gap_from_witness_chord=bound,
                           unsupported_for_entire_box=int(bound>1e-10),supported_at_some_corner=int(supported_elsewhere)))
save('charge_support.csv',robust)
for e in (1,2):
    print('Unsupported throughout +/-',e,'percent:',sum(q['unsupported_for_entire_box'] for q in robust if q['tolerance_pct']==e))


# Question 2. Distinguish two observed endpoints on the same trace.
def deadline(rows,key,rho):
    harms=[a for a in rows if a['gold']]
    benign=[a for a in rows if not a['gold']]
    assert len(harms)+len(benign)==2000 and sum(a['pred'] for a in benign)<=.05*len(benign)
    h=sorted(a[key]*1000 for a in harms if a['pred'])
    b=sorted(a[key]*1000 for a in benign)
    assert all(a[key] is not None for a in rows)
    k=(len(harms)*rho+99)//100
    if k>len(h):return math.inf
    return max(h[k-1],b[(len(benign)*95+99)//100-1])
timing=[]
counter=json.loads((src/'server_counters.json').read_text())
for seed in (29,43):
    m=counter[str(seed)]
    dif={k:m['after'][k]-m['before'][k] for k in m['before']}
    assert dif['prefix_cache_queries_total']==dif['prefix_cache_hits_total']==0
    for part in ['prefill','decode']:assert dif[f'request_{part}_time_seconds_count']==2000
    rows=runs['L40S',seed]['rows']
    assert all(0<i['first_label_s']<=i['elapsed'] and i['completion_tokens']==(6 if i['pred'] else 3) for i in rows)
    for rho in (55,60):
        for key in ('elapsed','first_label_s'):
            t=deadline(rows,key,rho)
            timing.append(dict(seed=seed,rho_pct=rho,clock=key,earliest_ms=t,integer_ms=math.ceil(t) if math.isfinite(t) else 'infeasible',
                prefill_mean_ms=dif['request_prefill_time_seconds_sum']/2,
                decode_mean_ms=dif['request_decode_time_seconds_sum']/2,
                eventual_tp=sum(i['pred']*i['gold'] for i in rows),harmful=sum(i['gold'] for i in rows)))
save('timing.csv',timing)

# Question 3. For a fixed design j, recompute the three required ranks in
# bootstrap traces, retaining failures as infinity. Harmful groups are drawn
# exactly as in the original study. Benign groups use an independent RNG.
# Common weights across devices and clocks preserve pairing. Weighted class
# totals are normalized to the original P, N to retain prevalence and cost.
B=10000
results=[]
def pctl(a,pct):
    return np.sort(a)[(pct*len(a)+99)//100-1]
def stats(seed,name,clock,rho,cap,raw,a):
    results.append(dict(seed=seed,device=name,endpoint=clock,recall_pct=rho,budget=cap,nominal_ms=raw,
                        draws=len(a),never_feasible=int(np.isinf(a).sum()),infeasible_pct=100*np.isinf(a).mean(),
                        median_ms=pctl(a,50),p95_ms=pctl(a,95),
                        at_nominal_deadline_pct=(100*np.mean(a<=raw) if math.isfinite(raw) else ''),
                        at_150ms_pct=100*np.mean(a<=150),
                        at_250ms_pct=100*np.mean(a<=250),at_500ms_pct=100*np.mean(a<=500)))
def clusters(rows):
    # Preserve first-occurrence order, since it fixes the resampling sequence.
    indices={}
    idx=np.array([indices.setdefault(r['group'],len(indices))for r in rows],dtype=np.int32)
    return idx,len(indices)
def weights(index,n,size,rng):
    if rng is None:return np.ones((1,len(index)),dtype=np.int32)
    col=rng.integers(n,size=(size,n))+np.arange(size)[:,None]*n
    return np.bincount(col.ravel(),minlength=n*size).reshape(size,n)[:,index].astype(np.int32)
def rank(times,counts,need):
    z=np.cumsum(counts,axis=1)
    if np.ndim(need):need=need[:,None]
    idx=np.sum(z<need,axis=1)
    return np.r_[times,math.inf][idx]
def replay(seed):
    devices=gpus if seed==17 else ['L40S']
    clocks=['elapsed'] if seed==17 else ['elapsed','first_label_s']
    baseline=runs[devices[0],seed]['rows']
    h=[r for r in baseline if r['gold']]
    b=[r for r in baseline if not r['gold']]
    P,N=len(h),len(b)
    assert not {r['group']for r in h}&{r['group']for r in b}
    ix,nh=clusters(h)
    iy,nb=clusters(b)
    rng1=np.random.default_rng(1700+seed)
    rng0=np.random.default_rng(17000+seed)
    prepared={}
    for g,key in itertools.product(devices,clocks):
        run=runs[g,seed];r=run['rows']
        assert [(i['group'],i['scheduled'],i['gold'],i['id']) for i in r]==[(i['group'],i['scheduled'],i['gold'],i['id']) for i in baseline]
        def arrays(y):
            a=[i for i in r if i['gold']==y]
            times=np.array([1000*i[key] for i in a])
            return times,np.array([int(i['pred']) for i in a],dtype=np.int32)
        th,ph=arrays(1)
        tb,pb=arrays(0)
        ih=np.argsort(th)
        ih=ih[ph[ih]==1]
        ib=np.argsort(tb)
        good=np.r_[th[ih],tb[ib[pb[ib]==0]]]
        seq=np.argsort(good)
        prepared[g,key]=th[ih],tb[ib],ih,ib,pb,good[seq],seq
    vals={}
    for j in range(-1,B//200):
        x=weights(ix,nh,200,None if j<0 else rng1)
        y=weights(iy,nb,200,None if j<0 else rng0)
        rawh=x.sum(1);rawb=y.sum(1)
        for (g,key),(th,tb,ih,ib,pb,good,seq) in prepared.items():
            benign=rank(tb,y[:,ib],(95*rawb+99)//100)
            fail=20*(y@pb)>rawb
            cost={None:0.0}
            if seed==17:
                wh=x[:,ih]*(P/rawh)[:,None]
                wb=y[:,ib[pb[ib]==0]]*(N/rawb)[:,None]
                wc=np.concatenate([wh,wb],axis=1)[:,seq]
                for cap in (1.23,1.25):
                    cost[cap]=rank(good,wc,1000*runs[g,seed]['usd']/cap)
            for floor in (50,55,60):
                ht=rank(th,x[:,ih],(floor*rawh+99)//100)
                for cap,ct in cost.items():
                    z=np.maximum(np.maximum(ht,benign),ct)
                    z[fail]=math.inf
                    vals.setdefault((g,key,floor,cap),[]).append(z)
    vv={k:np.concatenate(v) for k,v in vals.items()}
    for (g,key,floor,cap),v in vv.items():
        assert len(v)==B+1
        if cap is None: assert v[0]==deadline(runs[g,seed]['rows'],key,floor)
        stats(seed,g,key,floor,cap or 'none',v[0],v[1:])
    if seed==17:
        for floor in [50,55,60]:
            for cap in [None,1.23,1.25]:
                z=np.min([vv[g,'elapsed',floor,cap] for g in devices],axis=0)
                stats(seed,'reselect_per_draw','elapsed',floor,cap or 'none',z[0],z[1:])
    return vv
a=replay(17)
for seed in (29,43):replay(seed)
save('deadline_bootstrap.csv',results)
for v in results:
    if v['recall_pct']==60 and (v['budget']=='none' or v['budget']==1.23 and v['seed']==17):
        print(v['seed'],v['device'],v['endpoint'],v['budget'],v['nominal_ms'],round(v['infeasible_pct'],2),v['p95_ms'])
assert abs(a['RTX-PRO-6000','elapsed',60,1.23][0]-179.60801069)<1e-6
# Independent check of seed-17 ultimate recall using harmful groups only.
from collections import defaultdict
z=defaultdict(lambda:np.zeros(2,dtype=int))
for r in runs['RTX-PRO-6000',17]['rows']:
    if r['gold']:z[r['group']]+=np.array([1,r['pred']])
mat=np.stack(list(z.values()))
assert len(mat)==199
rng=np.random.default_rng(1717)
v=np.vstack([mat[rng.integers(len(mat),size=(200,len(mat)))].sum(axis=1) for _ in range(50)])
assert sum(5*v[:,1]<3*v[:,0])==np.isinf(a['RTX-PRO-6000','elapsed',60,None]).sum()==2037
assert sum(20*v[:,1]<11*v[:,0])==164
# Illustrative independent-item lower confidence limit for held-out 8B recall.
# The one-sided exact lower endpoint solves Pr_p(X>=175 | n=284)=0.05.
left,right=0.,1.
for _ in range(55):
    m=(left+right)/2
    tail=sum(math.comb(284,k)*m**k*(1-m)**(284-k) for k in range(175,285))
    if tail>.05:right=m
    else:left=m
print('Illustrative lower bound under IID item assumption:',left)
assert .5662<left<.5663
print('Checks passed. The bootstrap is conditional on the measured traces, fixed quality gates and run allocations.')
