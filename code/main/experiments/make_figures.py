"""Three PNG figures. Geometry is schematic in Fig. 1, measured in Figs. 2 and 3."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

ROOT=Path(__file__).resolve().parents[1]
MAIN=ROOT/'outputs'

def run():
    settings=json.loads((MAIN/'report.json').read_text(encoding='utf8'))
    TRAIN,MIMIC,NIH=settings['train'],settings['mimic'],settings['nih']
    PATHS,METHODS=settings['paths'],settings['methods']
    def read(name):return pd.read_csv(MAIN/(name+'.csv'))
    data=read(TRAIN+'/trajectory_steps')
    ref=read(TRAIN+'/concentration')
    ranks=read('rankings')
    s=read('stability_summary') if (MAIN/'stability_summary.csv').is_file() else None
    out=ROOT/'figures'
    out.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'text.color':'#182b44','axes.titleweight':'bold','axes.titlepad':12})
    blue,orange='#176695','#bd522a'
    def save(f,name):
        f.savefig(out/(name+'.png'),dpi=320,bbox_inches='tight',facecolor='white')
        plt.close(f)
    f,ax=plt.subplots(1,3,figsize=(11,3.5),constrained_layout=True)
    for i,(a,title) in enumerate(zip(ax,['A   Paired images','B   Directional variance','C   Transfer'])):
        a.set(xlim=(-1,1),ylim=(-1,1),aspect='equal')
        a.axis('off')
        a.set_title(title,loc='left')
    def arrow(a,end,start,color):
        a.annotate('',end,start,arrowprops=dict(arrowstyle='-|>',color=color,lw=1.8))
    for j in range(5):
        start=(-.74,.58-.28*j)
        end=(.17+.14*j,.62-.23*j)
        arrow(ax[0],end,start,blue)
        ax[0].scatter(*start,color=blue,s=20)
        ax[0].scatter(*end,color=orange,s=20)
    ax[0].text(0,-.85,r'MIMIC Train    $\Delta u=u_k-u_0$',ha='center')
    for scale in [.5,1]:
        ax[1].add_patch(Ellipse((0,0),1.56*scale,.68*scale,angle=30,
                        facecolor='#deeff5',edgecolor=blue,alpha=.85))
    for x,y,c,label in [(.78,.45,orange,'1'),(-.45,.78,blue,'2')]:
        arrow(ax[1],(x,y),(0,0),c)
        ax[1].text(x,y,'$h_'+label+'$',color=c,fontsize=13)
    ax[1].text(0,-.85,r'$S_{a,d}=h_d^\top M_a h_d$',ha='center',fontsize=13)
    for y,txt in [(.7,'9 frozen matrices'),(.1,'New finding prompts'),(-.56,'MIMIC / NIH rankings')]:
        ax[2].text(0,y,txt,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',fc='#e8f2f6',ec=blue))
    for y in [.7,.1]:arrow(ax[2],(0,y-.44),(0,y-.16),orange)
    save(f,'fig1_method')
    f,ax=plt.subplots(1,3,figsize=(13,4.5),layout='constrained')
    labels=['Gaussian','Uniform','S&P','Grid','Downscale','Contrast +','Contrast −','Brightness +','Brightness −']
    r=ref.groupby('reference',sort=False).R.median()
    ax[0].barh(r.index,r,color=blue)
    ax[0].set(title='A   Concentration',xlabel='Median resultant length',xlim=(0,1))
    for p,label,color in zip(PATHS,labels,plt.get_cmap('tab10').colors):
        z=data[data.path==p].groupby('k').median(numeric_only=True)
        ax[1].plot(z.index,z.angle,color=color,label=label)
        ax[2].plot(z.index,z.trace_change,color=color)
    ax[1].set(title='B   Mean path',ylabel='Angle to reference (degrees)')
    ax[2].set(title='C   Variance change',ylabel='Trace difference from clean')
    ax[2].axhline(0,color='gray',ls='--',lw=.8)
    for a in ax[1:]:a.set(xlabel='Corruption step',xticks=[0,5,10,15,20])
    f.legend(*ax[1].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.005),ncol=5,frameon=False)
    f.suptitle('MIMIC Train   /   Median across five encoders')
    save(f,'fig2_geometry')
    f,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    r=ranks[(ranks.method==METHODS[-1])&(ranks.outcome=='variance')&(ranks.cohort=='full')]
    for a,target,color,label in zip(ax,[MIMIC,NIH],[blue,orange],['MIMIC Test','NIH Test']):
        g=r[r.target==target]
        lim=max(abs(g.pred_shift).max(),abs(g.obs_shift).max(),1)*1.04
        a.scatter(g.pred_shift,g.obs_shift,s=10,alpha=.34,color=color,edgecolors='none')
        a.plot([-lim,lim],[-lim,lim],'--',lw=1,color='gray')
        a.set(xlim=(-lim,lim),ylim=(-lim,lim),title=label,xlabel='Predicted rank shift',ylabel='Observed rank shift')
        if s is None:continue
        g=s[(s.target==target)&(s.outcome=='variance')&s.n.astype(str).str.isdigit()].copy()
        g['n']=g.n.astype(int)
        g=g.sort_values('n')
        ax[2].plot(g.n,g['rho_0.5'],marker='o',color=color,label=label)
        ax[2].fill_between(g.n.to_numpy(),g['rho_0.25'].to_numpy(),g['rho_0.75'].to_numpy(),alpha=.14,color=color)
    if s is not None:
        ax[2].set(title='Sample stability',xlabel='Train patients',xscale='log',ylabel='Median Spearman correlation')
        ax[2].legend(frameon=False)
    f.suptitle('MIMIC Train   /   Transfer of margin variance rankings')
    save(f,'fig3_transfer')

if __name__=='__main__':
    if not (MAIN/'report.json').is_file():raise SystemExit('Run analysis.py first.')
    run()
