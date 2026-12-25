"""Fig. 1 is schematic. Figs. 2 and 3 use the saved Train and Test measurements."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
MAIN=ROOT/'outputs'
INK,BLUE,ORANGE,MUTED='#172f46','#166992','#b54c21','#51667a'


def method():
    f,axes=plt.subplots(1,3,figsize=(13,4.3),width_ratios=[1,1.1,1.36])
    f.subplots_adjust(left=.015,right=.985,top=.87,bottom=.035,wspace=.16)
    for a,title in zip(axes,['A   Paired Train embeddings','B   Projection for each finding','C   Predictions by clean margin source']):
        a.set(xlim=(0,1),ylim=(0,1))
        a.axis('off')
        a.set_title(title,loc='left',fontsize=12)
    a,b,c=axes
    def label(ax,x,y,text,color=INK,size=11,**kw):
        ax.text(x,y,text,ha='center',va='center',color=color,fontsize=size,**kw)
    for ax in (a,b):
        ax.annotate('',(1.105,.55),(1.01,.55),arrowprops=dict(arrowstyle='-|>',color=MUTED,lw=1.7),
                    annotation_clip=False)
    label(a,.5,.95,'MIMIC Train  ·  Same image at two steps',MUTED,10)
    label(a,.2,.82,r'Clean $u_i$',BLUE)
    label(a,.79,.82,r'Corrupted $u_{i,k}$',ORANGE)
    for start,end in zip([.72,.61,.50,.39],[.64,.69,.39,.49]):
        a.plot([.2,.79],[start,end],color='#94adc0',lw=1.4)
        a.scatter([.2,.79],[start,end],s=53,c=[BLUE,ORANGE],zorder=3)
    label(a,.5,.26,'Joint statistics at step $k$',size=11,weight='bold')
    label(a,.5,.145,r'$\mu_0,\ \mu_{a,k},\ \Sigma_I,\ \Sigma_{a,k},\ \Sigma_{a,k;0}$',size=14)
    label(a,.5,.035,'Shared across findings',MUTED,10)

    label(b,.5,.95,r'Project onto the prompt normal $h_d$',MUTED,10)
    label(b,.5,.835,r'$b_0,\ b_k,\ v_0,\ v_k,\ c_k$',size=14)
    # A vertical slice of the joint distribution gives the conditional density.
    t=np.linspace(0,2*np.pi,201)
    for r,fill in [(1,'#e7f3f7'),(.62,'#c4e2ed')]:
        b.fill(.46+.32*r*np.cos(t),.56+.17*r*np.cos(t-.79),color=fill,ec='#72a7be')
    b.plot([.115,.89],[.355,.355],color=MUTED,lw=.9)
    b.plot([.115,.115],[.355,.76],color=MUTED,lw=.9)
    label(b,.065,.735,'$Y_k$',size=12)
    label(b,.94,.355,'$X$',size=12)
    b.plot([.14,.78],[.44,.68],color=BLUE,lw=1.6)
    y=np.linspace(.415,.775,120)
    x=.56+.205*np.exp(-.5*((y-.5975)/.053)**2)
    b.fill_betweenx(y,.56,x,color='#f7d9c8',alpha=.95)
    b.plot(x,y,color=ORANGE,lw=1.6)
    b.plot([.56,.56],[.355,.775],'--',color=ORANGE,lw=1)
    label(b,.56,.305,'$x$',ORANGE,12)
    label(b,.5,.17,r'$Y_k\mid X=x\ \sim\ \mathcal{N}(\hat m_k(x),s_k^2)$',size=13)
    label(b,.5,.045,r'$\hat m_k(x)=b_k+\beta_k(x-b_0)$',BLUE,12)

    label(c,.5,.95,'Same conditional distribution for both predictions',MUTED,10)
    for x,title,dist,color in [(.61,'Train',r'$\mathcal{N}(b_0,v_0)$',BLUE),(.87,'Clean Test',r'$\{x_i\}_{i=1}^{N_Q}$',ORANGE)]:
        label(c,x,.813,title,color,11,weight='bold')
        label(c,x,.709,dist,color,12)
    c.text(.01,.76,'Outcome',weight='bold',va='center')
    for y,name,symbol in [(.56,'Margin change variance','V'),(.415,'Decision flip rate','F'),(.27,'Weighted AUROC drop',r'\Delta A')]:
        c.axhline(y+.0725,color='#c3d3de',lw=.8)
        c.text(.01,y,name,va='center',fontsize=11)
        for x,source,color in [(.61,'T',BLUE),(.87,'Q',ORANGE)]:
            label(c,x,y,r'$\widehat{'+symbol+'}^{'+source+'}$',color,14)
    c.axhline(.1975,color='#c3d3de',lw=.8)
    label(c,.5,.119,'Compare finding ranks with observed Test ranks',size=10,weight='bold')
    label(c,.5,.035,'MIMIC Test  ·  NIH Test  ·  19 intermediate steps',MUTED,10)
    return f


def geometry(data,ref,paths):
    f,ax=plt.subplots(1,3,figsize=(13.2,4.55),layout='constrained')
    r=ref.groupby('reference',sort=False).R.median()
    names={'clean':'Clean','salt_and_pepper':'S&P','grid_pattern':'Grid','solid_gray':'Solid gray'}
    bars=ax[0].barh([names.get(k,k.capitalize()) for k in r.index],r,height=.62,
                    color=[ORANGE if k=='clean' else BLUE for k in r.index])
    ax[0].bar_label(bars,fmt='%.4f',padding=4,fontsize=9)
    ax[0].invert_yaxis()
    ax[0].set(title='A   Concentration',xlabel='Mean embedding length',xlim=(0,1.27),xticks=[0,.25,.5,.75,1])
    labels=['Gaussian','Uniform','Salt-and-pepper','Grid','Downscaling','Contrast +','Contrast −','Brightness +','Brightness −']
    colors=['#2166ac','#da6627','#188164','#8e5090','#4f4392','#8e582e','#cf4380','#505d68','#aa8700']
    for p,label,color,marker in zip(paths,labels,colors,'os^DvP<X>'):
        z=data[data.path==p].groupby('k')[['angle','trace_change']].median()
        for a,key in zip(ax[1:],['angle','trace_change']):
            a.plot(z.index,z[key],color=color,label=label,lw=1.65,marker=marker,ms=4,markevery=2)
    ax[1].set(title='B   Mean direction',ylabel='Angle to reference (degrees)')
    ax[2].set(title='C   Total variance change',ylabel='Total variance − clean variance')
    ax[2].axhline(0,color=MUTED,ls='--',lw=.9,zorder=1)
    for a in ax[1:]:
        a.set(xlabel='Corruption step',xticks=[0,5,10,15,20])
        a.grid(axis='y',color='#e2e9ee')
    f.legend(*ax[1].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.005),ncol=5,frameon=False)
    f.suptitle('MIMIC Train   ·   Median across five encoders')
    return f


def transfer(ranks,settings):
    method=settings['methods'][0]
    r=ranks[(ranks.method==method)&(ranks.outcome=='variance')&(ranks.cohort=='full')]
    lim=np.ceil(r[['pred_shift','obs_shift']].abs().to_numpy().max()+.2)
    f,ax=plt.subplots(1,2,figsize=(8.8,4.5),layout='constrained')
    for a,key,color,title in zip(ax,['mimic','nih'],[BLUE,ORANGE],['A   MIMIC Test','B   NIH Test']):
        g=r[r.target==settings[key]]
        a.plot([-lim,lim],[-lim,lim],'--',lw=1,color=MUTED)
        a.grid(color='#e2e9ee')
        a.scatter(g.pred_shift,g.obs_shift,s=14,alpha=.42,color=color,edgecolors='none')
        a.set(xlim=(-lim,lim),ylim=(-lim,lim),aspect='equal',title=title,
              xlabel='Predicted rank shift',ylabel='Observed rank shift')
    f.suptitle(method+'   ·   Rank shifts across corruptions')
    return f


def run():
    settings=json.loads((MAIN/'report.json').read_text(encoding='utf8'))
    def read(name):return pd.read_csv(MAIN/(name+'.csv'))
    out=ROOT/'figures'
    out.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.axisbelow':True,'axes.edgecolor':MUTED,'axes.labelcolor':INK,
                         'text.color':INK,'axes.titleweight':'bold','axes.titlepad':12})
    def save(f,name):
        f.savefig(out/(name+'.png'),dpi=320,bbox_inches='tight',facecolor='white')
        plt.close(f)
    train=settings['train']+'/'
    save(method(),'fig1_method')
    save(geometry(read(train+'trajectory_steps'),read(train+'concentration'),settings['paths']),'fig2_geometry')
    save(transfer(read('rankings'),settings),'fig3_transfer')


if __name__=='__main__':
    if not (MAIN/'report.json').is_file():raise SystemExit('Run analysis.py first.')
    run()
