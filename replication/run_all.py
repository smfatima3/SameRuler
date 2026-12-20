"""Reproduce the manuscript from the included numeric evidence. No model access needed."""
import csv, gzip, json, sys, subprocess
from pathlib import Path
from collections import Counter
p=Path(__file__).resolve().parent
if not __debug__:raise SystemExit('Run with assertions enabled.')
def run(script,*args):
    subprocess.run([sys.executable,'-B','-X','utf8',script,*args],cwd=p,check=True)
def read(f):
    with (p/f).open(newline='',encoding='utf8')as f:return list(csv.DictReader(f))
run('reproduce.py')
run('sensitivity/analyze.py')
run('rtx/analysis/reproduce.py','rtx/results')
data=json.load(gzip.open(p/'workshop/w38/observations.json.gz'))
assert data==json.load(gzip.open(p/'sensitivity/data/observations.json.gz'))
q=data['quality']['response_harm']
out={}
for r in data['runs']:
    if (r['model'],r['task'],r['gpu'])!=('lg3_8b','response_harm','L40S'):continue
    h=[x for x in r['rows'] if x['gold']]
    orig=[q[x['id']][2] for x in h]
    out[r['seed']]=[len(h),sum(orig),sum(x['pred'] for x in h),len({x['id'] for x,y in zip(h,orig) if x['pred']!=y})]
assert out[29][:3]==[306,203,203] and out[43]==[337,196,199,1]
a=json.load(gzip.open(p/'encoder.json.gz'))
assert {k:[len(v),sum(i for i,j in v),sum(i*j for i,j in v),sum((1-i)*j for i,j in v)]for k,v in a.items()}=={'17':[5083,362,264,79],'29':[5083,362,255,61],'43':[5083,362,265,52]}
assert sorted(int(t['failed']) for t in read('stability_counts.csv'))==[11,12,15,15,16]
rows=read('sensitivity/results/deadline_bootstrap.csv')
for floor in (55,60):
    t=[r for r in rows if r['device']!='reselect_per_draw' and (r['seed'],r['endpoint'],r['budget'],r['recall_pct'])==('17','elapsed','1.23',str(floor))]
    assert len(t)==4
    win=min(t,key=lambda r:float(r['p95_ms']))
    if floor==55:assert win['device']=='A100-80GB' and round(float(win['p95_ms']),1)==247.5
    else:assert float(win['p95_ms'])==float('inf')
    print('Recall',floor,'selection',win['device'] if floor==55 else 'none',win['p95_ms'])
print('L40S by seed [harmful, archived flags, live flags, changed unique items]',out)
print('Complete. The numerical checks passed.')
