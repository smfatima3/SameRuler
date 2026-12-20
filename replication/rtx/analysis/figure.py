"""Create vector and raster versions of the matched serving figure."""
import sys
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analyze import ARMS,read,gate

def plot(path,folder):
    _,rows=read(path)
    mpl.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#afbbc2','axes.labelcolor':'#283540','text.color':'#172838',
        'xtick.color':'#334a59','ytick.color':'#334a59','xtick.major.size':3,'ytick.major.size':0})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(8.3,3.45),gridspec_kw={'width_ratios':[1.13,1]})
    fig.subplots_adjust(left=.083,bottom=.19,top=.76,right=.98,wspace=.44)
    colors=['#AA4513','#0A618D']
    styles=['-',(0,(3,1.6))]
    for canvas in (ax,bx):
        canvas.grid(axis='y' if canvas==ax else 'x',color='#dce3e8',lw=.6)
        canvas.set_axisbelow(True)
    ax.set_title('A   Harmful arrivals flagged in time',loc='left',fontsize=10,pad=12,fontweight='bold')
    timed=[]
    for r in rows.values():
        timed.extend(v['ms'] for v in r if v['gold'] and v['pred']==1)
    lim=50*np.ceil((max(timed)+15)/50)
    for j,(a,r) in enumerate(rows.items()):
        true=sorted(v['ms'] for v in r if v['gold'] and v['pred']==1)
        recall=100*np.arange(len(true)+1)/sum(v['gold'] for v in r)
        ax.step([0]+true+[max(true[-1]+1,lim)],list(recall)+[recall[-1]],where='post',
                 lw=1.7,ls=styles[j%2],color=colors[j//2])
    ax.axhline(60,color='#4e585f',alpha=.75,ls=(0,(1.8,2)),lw=1)
    ax.text(.02,62,'60% target',fontsize=8,transform=ax.get_yaxis_transform(),color='#4e585f')
    ax.set(xlim=(0,lim),ylim=(0,80),yticks=[0,20,40,60,80],ylabel='Timely harmful recall (%)',
           xlabel='Deadline from scheduled arrival (ms)')
    bx.set_title('B   Earliest qualifying deadline',loc='left',fontsize=10,pad=12,fontweight='bold')
    for j,(a,r) in enumerate(rows.items()):
        y=3-j
        criteria=gate(r,60)
        t=criteria['deadline_ms']
        color=colors[j//2]
        if t is not None:
            bx.hlines(y,0,t,ls=styles[j%2],lw=1.8,color=color)
            bx.plot(criteria['tp_ms'],y,'o',color=color,markerfacecolor='white',mew=1.3,ms=5)
            bx.plot(criteria['benign_ms'],y,'s',color=color,ms=4)
            bx.text(t+8,y,f'{t:.1f}',color=color,va='center',fontsize=9,fontweight='bold')
        else:
            bx.text(10,y,'Infeasible',va='center',color=color)
    ma=max(gate(r)['deadline_ms'] or 0 for r in rows.values())
    bx.set(xlim=(0,max(140,ma*1.32)),ylim=(-.5,3.95),yticks=[3,2,1,0],
           yticklabels=['Full','Full + cache','3 tokens','3 + cache'],xlabel='Time to meet all trace constraints (ms)')
    bx.legend([Line2D([0],[0],ls='',marker='o',color='#293d4e',mfc='white',ms=5),
               Line2D([0],[0],ls='',marker='s',color='#293d4e',ms=4)],
              ['60% recall','95% benign coverage'],ncol=2,fontsize=8.2,
              loc='upper left',borderaxespad=.1,columnspacing=1.2,handletextpad=.4,handlelength=.8,frameon=False)
    handles=[Line2D([0],[0],color=colors[k//2],lw=2,ls=styles[k%2]) for k in range(4)]
    fig.legend(handles,['Full','Full + cache','3 tokens','3 tokens + cache'],loc='upper center',
               ncol=4,frameon=False,columnspacing=2,handlelength=2.6,bbox_to_anchor=(.51,1.01),fontsize=9)
    for ext in ('png','pdf'):
        metadata = {'CreationDate': None} if ext == 'pdf' else None
        fig.savefig(folder/('rtx_deadlines.'+ext), dpi=220, facecolor='white', metadata=metadata)
    plt.close(fig)

if __name__=='__main__':plot(Path(sys.argv[1]),Path(sys.argv[2]))
