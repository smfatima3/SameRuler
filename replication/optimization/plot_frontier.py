"""Draw constrained unit cost and two-restart deadline queries from measured traces."""
import json, gzip, math, csv, sys
from pathlib import Path
from bisect import bisect_right
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,FormatStrFormatter
w=Path(__file__).resolve().parent
base=Path(sys.argv[1]) if len(sys.argv)>1 else w.parent/'.'/'workshop'
data=json.loads(gzip.decompress((base/'w38/observations.json.gz').read_bytes()))
runs={(r['gpu'],r['seed']):r for r in data['runs'] if r['model']=='lg3_8b' and r['task']=='response_harm'}
ink='#162d45'
teal='#00756d'
red='#b84214'
blue='#165d88'
grid='#d6dfe4'
mpl.rcParams.update({'pdf.fonttype':42,'font.size':8.6,'font.family':'DejaVu Sans','axes.labelcolor':ink,
'text.color':ink,'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.spines.top':False,'axes.spines.right':False,
'axes.edgecolor':grid,'axes.axisbelow':True})
fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.78))
fig.subplots_adjust(left=.081,right=.978,top=.765,bottom=.182,wspace=.26)
def order(rows,key,rate,cov=.95):
    h=[i for i in rows if i['gold']]
    n=[i for i in rows if not i['gold']]
    tp=sorted(x[key]*1000 for x in h if x['pred'])
    assert sum(x['pred'] for x in n)*20<=len(n)
    ix=math.ceil(len(h)*rate-1e-10)
    if ix>len(tp) or rate>175/284:return math.inf
    return max(tp[ix-1],sorted(x[key]*1000 for x in n)[math.ceil(cov*len(n))-1])
assert 38/1425<=.05<89/1425
events=[]
for device in ['RTX-PRO-6000','A100-40GB','A100-80GB','L40S']:
    r=runs[device,17]
    rows=r['rows']
    assert all(not x['error'] for x in rows)
    d=order(rows,'elapsed',.6)
    good=sorted(x['elapsed']*1000 for x in rows if x['gold']==x['pred'])
    for time in sorted({d}|{t for t in good if t>d}):
        correct=bisect_right(good,time)
        events.append((time,r['usd']*1000/correct,device,correct))
front=[]
for e in sorted(events):
    if not front or e[1]<front[-1][1]:front.append(e)
with (w/'nondominated.csv').open('w',newline='')as f:
    out=csv.writer(f);out.writerow(['ms','unit_cost','device','timely_correct']);out.writerows(front)
print('frontier',len(front),[e for i,e in enumerate(front) if not i or e[2]!=front[i-1][2]],front[-1])
for cap in [1.25,1.23,1,.9,.81,.8]:
 print(cap,next((e for e in front if e[1]<=cap),None))
a.set_title('A   Minimum cost by deadline',loc='left',fontweight='bold',fontsize=10,pad=28)
a.text(0,1.083,'Response harm, 60% recall floor',transform=a.transAxes)
a.axvspan(100,front[0][0],color='#eff2f5')
a.text(116,.995,'Infeasible',ha='center',va='center',rotation=90,color='#56677a',fontsize=8)
a.step([e[0] for e in front]+[330],[e[1] for e in front]+[front[-1][1]],where='post',color=blue,lw=1.8)
for i,(t,q,g,n) in enumerate(front):
    if not i or front[i-1][2]!=g:
        a.scatter(t,q,fc='white',ec=blue,s=22,zorder=5,lw=1.3)
target=next(r for r in front if r[1]<=1.23)
a.scatter(*target[:2],marker='D',s=26,fc=red,ec='white',lw=.65,zorder=7)
a.annotate('$1.23 cap',xy=(target[0],target[1]-.015),xytext=(172,1.102),bbox=dict(facecolor="white",edgecolor="none",pad=1.5),ha='center',va='center',fontsize=8.2,color=red,arrowprops={'arrowstyle':'-','color':red,'lw':.77})
a.text(139,1.262,'RTX PRO 6000',fontsize=8.4,color=blue)
a.annotate('A100 40 GB',xy=(237,.908),xytext=(228,1.04),fontsize=8.4,color=blue,ha='left',arrowprops={'arrowstyle':'-','color':blue,'lw':.75})
a.text(267,.843,'L40S',color=blue,fontsize=8.4)
a.set(xlim=(100,330),xticks=[100,150,200,250,300],ylim=(.772,1.33),yticks=[.8,.9,1.,1.1,1.2,1.3],xlabel='Allowed deadline (ms)')
a.yaxis.set_major_formatter(FormatStrFormatter('$%.2f'))
b.set_title('B   Minimum deadline by recall',loc='left',fontweight='bold',fontsize=10,pad=28)
b.text(0,1.083,'L40S 8B, seeds 29 and 43',transform=b.transAxes)
s1,s2=[runs['L40S',i]['rows'] for i in (29,43)]
maxfloor=min(sum(x['gold']*x['pred'] for x in y)/sum(x['gold']for x in y)for y in [s1,s2])
b.axvspan(100*maxfloor,62.4,color='#eff2f5')
b.axvline(100*maxfloor,ls=':',lw=.9,color=ink)
for k,col in [('elapsed',red),('first_label_s',teal)]:
 for pooling in [True,False]:
    traces=[s1+s2] if pooling else [s1,s2]
    floors=sorted({.45,175/284}|{i/n for s in traces for n in [sum(x['gold']for x in s)] for i in range(math.ceil(n*.45),math.floor(n*.62)+1)})
    res=[(f, max(order(s,k,f) for s in traces))for f in floors]
    res=[(f,t)for f,t in res if math.isfinite(t)]
    b.step([f*100 for f,t in res],[t for f,t in res],where='pre',ls=(0,(2,1.5)) if pooling else '-',lw=1.2 if pooling else 1.7,color=col)
    b.scatter(res[-1][0]*100,res[-1][1],s=14,fc='white' if pooling else col,ec=col,zorder=5)
b.text(45.55,233,'Complete',color=red,fontsize=8.5)
b.text(45.55,155,'First label',color=teal,fontsize=8.5)
b.set(xlim=(45,62.4),xticks=[45,50,55,60],ylim=(100,485),yticks=[125,200,275,350,425],xlabel='Required timely recall')
b.yaxis.set_major_formatter(FormatStrFormatter('%d ms'))
b.xaxis.set_major_formatter(PercentFormatter(100,decimals=0))
b.plot([],[],color=ink,lw=1.5,label='Each run')
b.plot([],[],color=ink,lw=1.5,ls=(0,(2,1.5)),label='Pooled')
b.legend(loc='upper left',fontsize=8.3,frameon=False,borderpad=0,handlelength=2.1,ncol=1)
for ax in (a,b):
 ax.tick_params(length=0,pad=3)
 ax.grid(axis='y',color=grid,lw=.6)
fig.savefig(w/'frontier.pdf',metadata={'CreationDate':None})
fig.savefig(w/'frontier.png',dpi=160)
