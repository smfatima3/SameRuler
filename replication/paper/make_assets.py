"""Build the two article figures and four compact tables from the included measurements."""
from pathlib import Path
import csv,json,gzip,statistics,math,collections
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from matplotlib import get_data_path
here=Path(__file__).resolve().parent
root=here.parent
path=root/"workshop"/"w38"/"results"
def read(p):return list(csv.DictReader(p.open(encoding="utf-8")))
def write_csv(p,items):
 with (here/p).open("w",newline="",encoding="utf8") as f:
  w=csv.DictWriter(f,fieldnames=list(items[0]),lineterminator="\n")
  w.writeheader();w.writerows(items)
data=read(path/'deadline_points.csv')
decisions=read(path/'selection_rules.csv')
restarts=read(path/'l40s_restarts.csv')
runs=json.load(gzip.open(root/'workshop'/'w38'/'observations.json.gz'))['runs']
curves=collections.defaultdict(list)
for r in read(path/'deadline_curves.csv'):
 if r['task']=='response_harm' and r['gpu']=='L40S' and int(r['deadline_ms'])<=300:
  curves[int(r['seed']),r['model'],r['clock']].append(float(r['timely_harmful_recall']))
base=[r for r in data if r['seed']=='17' and r['clock']=='full']
def point(gpu,model,ms=100,task='response_harm'):
 rs=[r for r in base if r['gpu']==gpu and r['model']==model and int(r['deadline_ms'])==ms and r['task']==task]
 assert len(rs)==1
 return rs[0]
devices={'L40S':'L40S','A100-40GB':'A100 40 GB','A100-80GB':'A100 80 GB','RTX-PRO-6000':'RTX PRO 6000'}
mods={'lg3_1b':'1B','lg3_8b':'8B'}
for weight,filename in [('normal','DejaVuSans.ttf'),('bold','DejaVuSans-Bold.ttf')]:
 pdfmetrics.registerFont(TTFont(weight,str(Path(get_data_path())/'fonts/ttf'/filename)))
ink='#172A42';sub='#41566B';faint='#D6DFE4';teal='#007367';purple='#65305C';amber='#F1BA56'
blue='#0B6087';red='#B6421B'
W=510;H=216
def init(fname,title,h):
 global cc
 cc=canvas.Canvas(str(here/(fname+'.pdf')),pagesize=(W,h),invariant=1,pageCompression=1,initialFontName="normal")
 cc.setTitle(title);cc.setAuthor('SameRuler');cc.setCreator('SameRuler');cc.setLineJoin(1)
def text(x,y,value,size=8,color=ink,bold=False,align='left'):
 font='bold' if bold else 'normal'
 cc.setFont(font,size);cc.setFillColor(HexColor(color))
 w=pdfmetrics.stringWidth(str(value),font,size)
 if align=='center':x-=w/2
 if align=='right':x-=w
 assert x>=-0.2 and x+w<=W+.2,(x,w,value)
 cc.drawString(x,y,str(value))
def line(x,y,xx,yy,col=faint,lw=.5,ds=None):
 cc.setStrokeColor(HexColor(col));cc.setLineWidth(lw);cc.setDash(ds or []);cc.line(x,y,xx,yy);cc.setDash([])
def box(x,y,w,h,col):
 cc.setFillColor(HexColor(col));cc.rect(x,y,w,h,stroke=0,fill=1)
def dot(x,y,color):
 cc.setStrokeColor(HexColor('#ffffff'));cc.setFillColor(HexColor(color));cc.setLineWidth(.7);cc.circle(x,y,2.55,stroke=1,fill=1)
def lines_key(x,y,txt,col,dashed=False):
 line(x,y+2.4,x+14,y+2.4,col,1.7,[4,2.5] if dashed else None)
 text(x+18,y,txt,8.1)
def graph(left,bottom,width,height,seed,both):
 def px(ms):return left+ms*width/300
 def py(f):return bottom+height*f/.8
 for v in [0,.2,.4,.6,.8]:
  line(left,py(v),left+width,py(v),faint,.6)
  text(left-6,py(v)-2.6,f'{v:.0%}',7.8,sub,align='right')
 for d in [0,50,100,150,200,250,300]:
  text(px(d),bottom-12,d,7.7,ink if d==100 else sub,d==100,'center')
 line(px(100),bottom,px(100),py(.8),sub,.95,[1.5,2])
 text(px(150),bottom-26,'Deadline from scheduled arrival (ms)',8.1,sub,align='center')
 for model,col in [('lg3_1b',blue),('lg3_8b',red)]:
  for clock in (['first_verdict','full'] if both else ['full']):
   ys=curves[seed,model,clock];assert len(ys)==301
   p=cc.beginPath();p.moveTo(left,bottom)
   # Draw only actual changes so the dashed curves retain their pattern.
   for i in range(1,301):
    if ys[i]!=ys[i-1]:
     p.lineTo(px(i),py(ys[i-1]));p.lineTo(px(i),py(ys[i]))
   p.lineTo(px(300),py(ys[-1]))
   cc.setLineWidth(1.7);cc.setStrokeColor(HexColor(col))
   cc.setDash([4,2.4] if clock!='full' else [])
   cc.drawPath(p);cc.setDash([]);dot(px(100),py(ys[100]),col)
def figure1():
 init('figure1_deadline','Response harm by 100 ms on four GPUs',H)
 text(3,202,'A   Harmful arrivals at 100 ms',10.3,bold=True)
 text(277,202,'B   Timely harmful recall on L40S',10.3,bold=True)
 for x,c,label in [(4,teal,'On time'),(68,amber,'Late'),(113,purple,'Classified safe')]:
  box(x,183,8,8,c);text(x+12,183.8,label,8.2)
 lines_key(278,184,'1B complete',blue);lines_key(380,184,'8B complete',red)
 for j,(gpu,display) in enumerate(devices.items()):
  y=166-j*39.4
  text(3,y-9.9,display,7.4,bold=True)
  for i,(model,label) in enumerate(mods.items()):
   yy=y-i*13.7
   text(79,yy-2.7,label,7.8,sub,True,'right')
   r=point(gpu,model);xx=84
   for key,c in [('timely_tp',teal),('late_tp',amber),('wrong_safe',purple)]:
    n=int(r[key]);span=174*n/324
    if n:
     box(xx,yy-5.95,span,11.9,c)
     if span>12:text(xx+span/2,yy-2.65,n,7.8,ink if c==amber else '#FFFFFF',True,'center')
     else:
      assert n==10
      line(xx+span/2,yy+4.2,xx+span/2,yy+7.6,ink,.7)
      text(xx+span/2,yy+8.7,n,7.3,ink,True,'center')
    xx+=span
   assert abs(xx-258)<.00001
 text(3,11,'Each bar represents 324 harmful arrivals.',8.1,sub)
 graph(305,37,192,132,17,False)
 cc.showPage();cc.save()
def figure2():
 init('figure2_streaming','First readable verdict and full completion on L40S',221)
 for x,m,col,ds in [(7,'1B complete',blue,False),(114,'1B first verdict',blue,True),(255,'8B complete',red,False),(361,'8B first verdict',red,True)]:
  lines_key(x,208,m,col,ds)
 for j,(seed,n,cpus) in enumerate([(29,306,16),(43,337,6)]):
  x=5+254*j
  text(x,185,('A' if j==0 else 'B')+f'   Seed {seed}    /    {n} harmful arrivals',10.2,bold=True)
  text(x,171,f'Timely harmful recall on L40S, {cpus} host CPU cores',7.9,sub)
  graph(x+27,45,210,113,seed,True)
  r=next(a for a in restarts if a['model']=='lg3_8b' and a['seed']==str(seed))
  text(x,4,'8B at 100 ms',8.0,bold=True)
  text(x+66,4,f'{r["streamed_tp_100"]} correct flags read, {r["full_tp_100"]} completed',7.9,red,True)
 cc.showPage();cc.save()
def tables():
 t1=[]
 for q in read(path/'heldout_default.csv'):
  t1.append({k:q[k] for k in ['task','model','harmful','benign','tp','fn','fp','tn','recall','fpr','missed_by_both']})
 write_csv('table1_heldout.csv',t1)
 t2=[]
 for task in ['response_harm','toxicity']:
  for device in devices:
   for model in mods:
    p=point(device,model,100,task);r=point(device,model,250,task)
    t2.append({**{k:p[k] for k in ['task','gpu','model','harmful','benign','p95_ms','timely_tp','late_tp','wrong_safe','timely_fp','eventual_fp','benign_decisions_in_time','timely_correct']},'recall_100ms':p['timely_harmful_recall'],'recall_250ms':r['timely_harmful_recall'],'usd_1k_timely_correct_100ms':p['usd_per_1000_timely_correct_est'],'usd_1k_timely_correct_250ms':r['usd_per_1000_timely_correct_est']})
 write_csv('table2_hardware_100ms.csv',t2)
 t3=[]
 for r in sorted(restarts,key=lambda x:(x['seed'],x['model'])):
  t3.append({k:r[k] for k in ['seed','model','host_cpu_cores','harmful','full_tp_100','streamed_tp_100','full_fp_100','streamed_fp_100','earliest_full_tp_ms','median_full_tp_ms','median_streamed_tp_ms','median_tp_gap_ms','median_tp_tokens']})
 write_csv('table3_response_timing.csv',t3)
 t4=[r for r in decisions if r['scope']=='all' and r['task']=='response_harm' and r['recall_floor']=='0.6' and r['fpr_ceiling']=='0.05']
 write_csv('table4_decisions.csv',t4)
 assert len(t1)==4 and len(t2)==16 and len(t3)==6 and len(t4)==10
 checks=[]
 for r in runs:
  ys=r['rows'];assert len(ys)==2000 and all(x['pred'] in [0,1] and not x['error'] for x in ys)
  for pred in [0,1]:
   valid=[x for x in ys if x['pred']==pred]
   for gold in [0,1]:
    same=[x for x in valid if x['gold']==gold]
    if not same:continue
    tokens=[x['completion_tokens'] for x in same]
    checks.append(dict(task=r['task'],gpu=r['gpu'],seed=r['seed'],model=r['model'],gold=gold,pred=pred,n=len(same),
       min_tokens=min(tokens),max_tokens=max(tokens),full_100ms=sum(x['elapsed']<=.100 for x in same),
       median_full_ms=1000*statistics.median(x['elapsed'] for x in same)))
 write_csv("output_lengths.csv",checks)
 assert sum(x['n'] for x in checks)==40000
 assert all(r['min_tokens']==r['max_tokens']==3+3*r['pred'] for r in checks)
 print('Token totals', {p:sum(x['n'] for x in checks if x['pred']==p) for p in [0,1]})
 assert abs(sorted(x['elapsed'] for r in runs if r['task']=='response_harm' and r['gpu']=='L40S' and r['seed']==17 and r['model']=='lg3_8b' for x in r['rows'] if x['pred']==x['gold']==1)[194]*1000-257.42)<.005
if __name__=='__main__':
 tables();figure1();figure2()
