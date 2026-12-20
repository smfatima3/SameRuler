"""Recompute the matched RTX 8B measurements from the untouched Space export."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import median
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ARMS = ['plain_full','cached_full','plain_three','cached_three']
PAIRS = [(0,1),(0,2),(1,3),(2,3),(0,3)]
LABELS = ['Full', 'Full + cache', '3 tokens', '3 tokens + cache']

def read(zipname):
    with ZipFile(zipname) as z:
        sums=json.loads(z.read('SHA256SUMS.json'))
        assert set(sums)==set(z.namelist())-{'SHA256SUMS.json'}
        for name,d in sums.items():
            assert hashlib.sha256(z.read(name)).hexdigest()==d, name
        meta=json.loads(z.read('manifest.json'))
        stream=json.loads(z.read('code/stream.json'))
        ref=json.loads((HERE/'reference.json').read_text())['first400']
        assert meta['arms']==ARMS and meta['checked']==len(stream)==2000
        assert [x[:5] for x in ref]==stream[:400]
        rows={a:[] for a in ARMS}
        for b in range(4):
            if not all(f'block{b}_{a}.jsonl' in sums for a in ARMS):
                break
            block={a:list(map(json.loads,z.read(f'block{b}_{a}.jsonl').splitlines())) for a in ARMS}
            if not all(len(items)==100 for items in block.values()):
                break
            for a,items in block.items():
                for k,r in enumerate(items):
                    i=100*b+k
                    idx,group,y,t,n,pred=ref[i]
                    assert (r['block'],r['i'],r['arm'])==(b,i,a)
                    assert (r['gold'],r['n_prompt'],r['group'])==(y,n,group)
                    assert abs(r['scheduled']-(t-(stream[100*b-1][3] if b else 0)))<1e-8
                    assert r['cached_tokens']==(meta['prefix_tokens'] if a.startswith('cached') else 0)
                    assert 0<r['n_out']==len(r['token_times']) <= (3 if a.endswith('three') else 64)
                    assert sorted(r['token_times'])==r['token_times']
                    assert r['token_times'][0]==r['first_token_s']
                    assert 0<r['token_times'][-1]<=r['service_s']<=r['elapsed']
                    assert 0<=r['elapsed']-r['dispatch_lag']-r['service_s']<0.1
                    assert (r['pred'] in (0,1))==r['label_ok']==(r['label_token_s'] is not None)
                    if r['label_ok']:
                        assert r['label_token_s']==r['token_times'][1]
                    r['reference']=pred
                    r['heldout_id']=idx
                    r['ms']=1000*r['elapsed']
                    r['label_ms']=1000*(r['dispatch_lag']+r['label_token_s']) if r['label_ok'] else None
                    rows[a].append(r)
        assert len(rows[ARMS[0]])>=100
    return meta,rows

def save(folder,name,rows):
    with (folder/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k:round(v,6) if type(v)==float else v for k,v in r.items()})

def pct(data,q):
    x=sorted(data)
    if not x:return None
    j=(len(x)-1)*q
    k=int(j)
    return x[k]+(x[math.ceil(j)]-x[k])*(j-k)

def nreq(n,floor):
    return (n*floor+99)//100

def gate(r,floor=60,key='ms'):
    pos=sum(v['gold'] for v in r)
    neg=len(r)-pos
    tp=sorted(v[key] for v in r if v['gold'] and v['pred']==1)
    benign=sorted(v[key] for v in r if not v['gold'] and v['label_ok'])
    fp=sum(v['pred']==1 for v in r if not v['gold'])
    at=nreq(pos,floor)
    bt=nreq(neg,95)
    td=tp[at-1] if len(tp)>=at and at else None
    bd=benign[bt-1] if len(benign)>=bt and bt else None
    fail=[]
    if td is None:fail.append('recall')
    if bd is None:fail.append('coverage')
    if fp*100>5*neg:fail.append('false alarms')
    d=None if fail else max(td,bd)
    return dict(recall_floor_pct=floor,need_tp=at,need_benign=bt,allow_fp=neg*5//100,
                tp_ms=td,benign_ms=bd,deadline_ms=d,whole_ms=math.ceil(d) if d else None,
                limiting_factor='+'.join(fail) if fail else ('timely recall' if td>=bd else 'coverage'))

def counts(r,deadline):
    pos=[v for v in r if v['gold']]
    neg=[v for v in r if not v['gold']]
    tp=sum(v['pred']==1 and v['ms']<=deadline for v in pos)
    fp=sum(v['pred']==1 and v['ms']<=deadline for v in neg)
    cov=sum(v['label_ok'] and v['ms']<=deadline for v in neg)
    t=dict(harmful=len(pos),benign=len(neg),timely_tp=tp,late_tp=sum(v['pred']==1 for v in pos)-tp,
       harmful_safe=sum(v['pred']==0 for v in pos),harmful_invalid=sum(not v['label_ok'] for v in pos),
       timely_fp=fp,benign_valid_by_d=cov,benign_invalid=sum(not v['label_ok'] for v in neg),
       timely_recall=tp/len(pos),timely_fpr=fp/len(neg),benign_coverage=cov/len(neg))
    assert sum(t[k] for k in ('timely_tp','late_tp','harmful_safe','harmful_invalid'))==len(pos)
    return t

def summary(arm,r):
    h=[v for v in r if v['gold']]
    n=[v for v in r if not v['gold']]
    tp=[v for v in h if v['pred']==1]
    fp=[v for v in n if v['pred']==1]
    item=dict(arm=arm,n=len(r),unique_items=len(set(v['heldout_id'] for v in r)),harmful=len(h),benign=len(n),
      invalid=sum(not v['label_ok'] for v in r),changed_from_archive=sum(v['pred']!=v['reference'] for v in r),
      hit_length=sum(v['finish']=='length' for v in r),tp=len(tp),fp=len(fp),recall=len(tp)/len(h),fpr=len(fp)/len(n),
      n_output=sum(v['n_out'] for v in r),first_tp_ms=min((v['ms'] for v in tp),default=None))
    for name,values in [('elapsed',[v['ms'] for v in r]),('service',[1000*v['service_s'] for v in r]),
      ('dispatch_lag',[1000*v['dispatch_lag'] for v in r]),('first_token',[1000*(v['dispatch_lag']+v['first_token_s']) for v in r]),
      ('label',[v['label_ms'] for v in r if v['label_ok']]),('tp',[v['ms'] for v in tp]),
      ('safe',[v['ms'] for v in r if v['pred']==0]),('unsafe',[v['ms'] for v in r if v['pred']==1])]:
        for q in (50,95):item[f'{name}_p{q}_ms']=pct(values,q/100)
    for f in (55,60):item[f'd{f}_ms']=gate(r,f)['deadline_ms']
    return item

def paired(rows):
    out=[]
    for a,b in PAIRS:
        x,y=rows[ARMS[a]],rows[ARMS[b]]
        pairs=list(zip(x,y))
        diffs=[v['ms']-u['ms'] for u,v in pairs]
        same=[(u,v) for u,v in pairs if u['label_ok'] and u['pred']==v['pred']]
        d1,d2=gate(x)['deadline_ms'],gate(y)['deadline_ms']
        record=dict(before=ARMS[a],after=ARMS[b],n=len(x),both_valid_same=len(same),
            both_valid_different=sum(u['label_ok'] and v['label_ok'] and u['pred']!=v['pred'] for u,v in pairs),
            either_invalid=sum(not u['label_ok'] or not v['label_ok'] for u,v in pairs),
            after_faster=sum(d<0 for d in diffs),
            paired_median_ms=median(diffs),
            p95_delta_ms=pct([v['ms'] for v in y],.95)-pct([v['ms'] for v in x],.95),
            d60_delta_ms=d2-d1 if d2 and d1 else None)
        for label in (0,1):
            xs=[(u,v) for u,v in same if u['pred']==label]
            key=['safe','unsafe'][label]
            record[key+'_n']=len(xs)
            record[key+'_paired_median_ms']=pct([v['ms']-u['ms'] for u,v in xs],.5)
            record[key+'_service_median_delta_ms']=pct([1000*(v['service_s']-u['service_s']) for u,v in xs],.5)
        out.append(record)
    return out

def analyze(path,folder):
    meta,rows=read(path)
    folder.mkdir(parents=True,exist_ok=True)
    n=len(rows[ARMS[0]])
    with ZipFile(path) as z:
        blocks=[json.loads(z.read(k)) for k in sorted(z.namelist()) if k.startswith('b') and k.endswith('.json')]
    stops=set(blocks[0]['stop_ids'])
    assert all(set(b['stop_ids'])==stops for b in blocks)
    # Audit the actual token sequence, independently of the decoder's label flag.
    # 271 is the leading blank line and 198 terminates an unsafe label.
    seq={}
    for y,label in enumerate([19193,39257]):
        for tail in sorted(stops|{198}):
            toks=[271,label,tail]
            seq[hashlib.sha256(json.dumps(toks).encode()).hexdigest()]=(y,tail)
    token_rows=[]
    for a,r in rows.items():
        if not a.endswith('_three'):continue
        for digest in sorted(set(v['output_sha'] for v in r)):
            group=[v for v in r if v['output_sha']==digest]
            y,tail=seq.get(digest,(None,None))
            ok=y is not None and all(v['pred']==y and v['n_out']==3 and
                    v['finish']==('stop' if tail in stops else 'length') for v in group)
            token_rows.append(dict(arm=a,output_sha256=digest,n=len(group),pred=y,
                  first_id=271 if ok else None,label_id=[19193,39257][y] if ok else None,
                  last_id=tail,hash_matches_exact_sequence=ok))
    save(folder,'three_token_audit',token_rows)
    save(folder,'summary',[summary(a,r) for a,r in rows.items()])
    save(folder,'block_summary',[dict(block=b+1,order_index=meta['order'][b].index(ARMS.index(a))+1,
          **summary(a,r[b*100:(b+1)*100])) for b in range(n//100) for a,r in rows.items()])
    save(folder,'paired_effects',paired(rows))
    save(folder,'deadlines',[dict(arm=a,clock=clock,**gate(r,rec,key))
             for a,r in rows.items() for clock,key in [('parsed_completion','ms'),('second_token_if_valid','label_ms')]
             for rec in (50,55,60,65,70,95)])
    save(folder,'timely_outcomes',[dict(arm=a,deadline_ms=d,**counts(r,d))
         for a,r in rows.items() for d in (50,75,100,125,150,175,200,225,250,300,350,400,500,750,1000,math.inf)])
    save(folder,'leave_one_block_out',[dict(arm=a,omitted_block=i+1,**gate([v for v in r if v['block']!=i]))
        for a,r in rows.items() for i in range(n//100)] if n>=200 else [dict(arm='insufficient blocks')])
    save(folder,'output_lengths',[dict(arm=a,verdict={None:'invalid',0:'safe',1:'unsafe'}[p],finish=finish,
        generated_tokens=m,n=sum((v['pred'],v['finish'],v['n_out'])==(p,finish,m) for v in r))
        for a,r in rows.items() for p,finish,m in sorted(set((v['pred'],v['finish'],v['n_out']) for v in r),key=str)])
    print(f'{n} matched arrivals x 4 conditions, {meta["prefix_tokens"]} cached tokens')
    for a,r in rows.items():
        s=summary(a,r)
        print(a,{k:round(s[k],2) if type(s[k])==float else s[k] for k in
           ['invalid','changed_from_archive','hit_length','tp','fp','elapsed_p95_ms','d55_ms','d60_ms']})

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('Usage: python analyze.py RAW_ZIP OUTPUT_DIRECTORY')
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
