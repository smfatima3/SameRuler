"""Paired source-group resampling, conditional on recorded latencies. Requires NumPy."""
from pathlib import Path
import sys
import numpy as np
from analyze import read, save, ARMS, PAIRS

def compute(path,folder,reps=10000):
    _,rows=read(path)
    base=rows[ARMS[0]]
    rng=np.random.default_rng(4317)
    groups,ix=np.unique([v['group'] for v in base],return_inverse=True)
    ix=ix.ravel()
    g=np.array([v['gold'] for v in base],dtype=bool)
    w=np.zeros((reps,len(base)),dtype=np.int16)
    assert not set(ix[g]) & set(ix[~g])
    for mask in (g,~g):
        ids,rr=np.unique(ix[mask],return_inverse=True)
        draws=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=reps)
        w[:,mask]=draws[:,rr.ravel()]
    p=w[:,g].sum(axis=1)
    n=w[:,~g].sum(axis=1)
    def order(x,idx,need):
        # Find time at which cumulative resampled arrivals reach the required count.
        rank=np.flatnonzero(idx)[np.argsort(x[idx])]
        if not len(rank):return np.full(reps,np.inf)
        cumulative=np.cumsum(w[:,rank],axis=1,dtype=np.int32)
        at=np.argmax(cumulative>=need[:,None],axis=1)
        return np.where(cumulative[:,-1]>=need,x[rank[at]],np.inf)
    def interval(sample):
        fin=sample[np.isfinite(sample)]
        out=np.quantile(fin,[.025,.50,.975]) if len(fin) else [None]*3
        return dict(n_finite=len(fin),finite_fraction=len(fin)/reps,
           conditional_p025_ms=out[0],conditional_median_ms=out[1],conditional_p975_ms=out[2])
    vals={}
    out=[]
    effects=[]
    for a,r in rows.items():
        tp=np.array([v['pred']==1 for v in r])
        valid=np.array([v['label_ok'] for v in r])
        t=np.array([v['ms'] for v in r])
        eligible=w[:,~g & tp].sum(axis=1)*100<=5*n
        cov=order(t,~g & valid,(95*n+99)//100)
        for f in (55,60):
            hit=order(t,g & tp,(f*p+99)//100)
            d=np.where(eligible,np.maximum(hit,cov),np.inf)
            vals[a,f]=d
            out.append(dict(arm=a,recall_floor_pct=f,reps=reps,**interval(d),
               frac_fpr_fails=np.mean(~eligible),frac_eventual_recall_fails=np.mean(np.isinf(hit))))
    for i,j in PAIRS:
        a,b=ARMS[i],ARMS[j]
        for f in (55,60):
            before,after=vals[a,f],vals[b,f]
            ok=np.isfinite(before) & np.isfinite(after)
            diff=after[ok]-before[ok]
            effects.append(dict(before=a,after=b,recall_floor_pct=f,reps=reps,**interval(diff),
                  after_earlier_given_both=np.mean(diff<0) if len(diff) else None))
    save(folder,'group_resampling',out)
    save(folder,'paired_resampling',effects)

if __name__=='__main__':
    compute(Path(sys.argv[1]),Path(sys.argv[2]))
