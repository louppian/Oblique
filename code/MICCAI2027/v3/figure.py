"""Run from any directory after code/analysis.py. Inputs are the archived v3 CSVs."""
from pathlib import Path
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

root=Path(__file__).resolve().parent
def read(key):return pd.read_csv(root/'results'/f'{key}.csv')
ink,blue,orange,teal='#17283d','#2662ad','#c24d16','#007866'
plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titleweight':'bold',
    'axes.titlepad':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a5b2bc',
    'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':ink,'ytick.color':ink,
    'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
def save(n):
    fig.savefig(root/'figure'/f'v3.4_figure{n}.png',dpi=320,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def line(ax,p,q,color=ink,style='-',width=1.5):
    ax.plot(*zip(p,q),style,color=color,lw=width)
def arrow(ax,p,q,color=ink):
    ax.annotate('',q,p,arrowprops=dict(arrowstyle='-|>',color=color,lw=2,shrinkA=0,shrinkB=0,mutation_scale=14))
def label(ax,x,y,t,c=ink):
    ax.text(x,y,t,ha='center',va='center',color=c,fontsize=12)
def plane(ax,points,c):
    ax.fill(*zip(*points),facecolor=c+'19',edgecolor=c,lw=1)
def arc(ax,p,t,r,txt):
    a=np.linspace(0,np.deg2rad(t),60)
    ax.plot(p[0]+r*np.cos(a),p[1]+r*np.sin(a),color=ink,lw=1)
    label(ax,p[0]+(r+.35)*np.cos(a[30]),p[1]+(r+.35)*np.sin(a[30]),txt)

fig,axs=plt.subplots(2,2,figsize=(10,6.3),layout='constrained')
for ax,title in zip(axs.flat,['A   Global and local planes','B   Disease normals','C   Observed displacement','D   Pre-corruption ranking']):
    ax.set(xlim=(0,10),ylim=(0,6),aspect='equal')
    ax.set_title(title,loc='left')
    ax.axis('off')
a,b,c,d=axs.flat
plane(a,[(.4,.4),(7,.4),(9.6,3.5),(3,3.5)],blue)
plane(a,[(2,1.5),(8.6,1.5),(7.6,5.6),(1,5.6)],teal)
line(a,(2,1.5),(8.6,1.5),ink,'--')
O,M,U,B=(1.6,.75),(3.7,1.5),(4.8,4.8),(7.8,1.5)
for p,q,col in [(O,(5.8,2.25),blue),(M,B,ink),(M,U,teal),(U,B,teal)]:arrow(a,p,q,col)
for p,t,dx,dy in [(O,'O',-.3,0),(M,r'$\mu_I$',0,-.48),(U,r'$u_i$',0,.4),(B,r'$b_c$',.32,-.36)]:
    a.scatter(*p,s=28,color=ink,zorder=5)
    label(a,p[0]+dx,p[1]+dy,t)
label(a,6.1,2.64,r'$r_I$',blue)
label(a,2.6,4.5,'Local',teal)
label(a,5.9,.78,'Global',blue)
plane(b,[(.2,.45),(8.5,.45),(9.8,1.94),(1.5,1.94)],teal)
for i,(x,t,col) in enumerate([(1,28,blue),(6,70,orange)],1):
    p=(x,1.2)
    q=(x+4*np.cos(np.deg2rad(t)),1.2+4*np.sin(np.deg2rad(t)))
    foot=(q[0],1.2)
    arrow(b,p,q,col);arrow(b,p,foot,teal);line(b,foot,q,col,'--',1)
    arc(b,p,t,1.25 if i==1 else .85,rf'$\phi_{i}$')
    label(b,q[0],q[1]+.46,rf'$\hat w_{i}$',col)
    label(b,(x+foot[0])/2,.68,rf'$\cos\phi_{i}$',teal)
plane(c,[(.1,.5),(8.4,.5),(9.8,2.05),(1.5,2.05)],teal)
p,h,q=(1,1.25),(5.5,1.25),(5.5,4.65)
from matplotlib.path import Path as Curve
from matplotlib.patches import PathPatch
c.add_patch(PathPatch(Curve([p,(1.8,5.6),(4,5.1),q,(7,4.2),(7.8,2.2),(9,3.4)],[1]+[4]*6),fill=False,lw=2,color=blue))
arrow(c,p,h,teal);arrow(c,h,q,orange);arrow(c,p,q)
arc(c,p,np.degrees(np.arctan2(3.4,4.5)),1.3,r'$\eta$')
for point,t,dy in [(p,r'$u_i$',-.43),(q,r'$u_{i,k}^a$',.55),((9,3.4),r'$u_{i,T}^a$',.55),((8,1.25),r'$b_c$',-.43)]:
    c.scatter(*point,s=32,color=blue if point!=(8,1.25) else teal)
    label(c,point[0],point[1]+dy,t)
label(c,3.5,.72,r'$\Delta u_\parallel$',teal);label(c,6.32,2.84,r'$\Delta u_\perp$',orange);label(c,3,3.55,r'$\Delta u$')
for x,title,txt,col in [(2.35,'Clean + reference',r'$u_i,\ \mu_I,\ b_c\ \to\ P_{i,c}^L$',teal),(7.65,'Prompt ensemble',r'$t^+,\ t^-\ \to\ \hat w_d$',blue)]:
    label(d,x,5.25,title,col);label(d,x,4.37,txt,col)
    arrow(d,(x,3.95),(4 if x<5 else 6,3.15),col)
label(d,5,2.53,r'$S^L_{c,d}=\sqrt{\frac{1}{N}\sum_i\|\Pi_{P^L_{i,c}}\hat w_d\|^2}$')
arrow(d,(5,1.8),(5,1.04))
label(d,5,.55,'Rank diseases by decreasing score')
save(1)

f=read('concentration')
models=f.model.unique()
names=['CheXzero','BioViL','BioViL-T','R50','SwinT']
refs=f.reference.unique()
short=['Gaussian','Uniform','S&P','Grid','Gray','White','Black']
paths=read('association').path.unique()
labels=['Gaussian','Uniform','S&P','Grid','Down','C+','C−','B+','B−']
def heat(ax,z,rows,cols,title,cmap='Blues',lo=0,hi=1,p=None):
    im=ax.imshow(z,cmap=cmap,vmin=lo,vmax=hi,aspect='auto')
    ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows)
    ax.xaxis.tick_top()
    ax.set_title(title,loc='left')
    for (i,j),v in np.ndenumerate(z):
        rgb=im.cmap(im.norm(v))[:3]
        stars='' if p is None else '*'*sum(p[i,j]<t for t in [.05,.01,.001])
        ax.text(j,i,f'{v:.4f}'+stars,ha='center',va='center',fontsize=9,color=ink if np.dot(rgb,[.299,.587,.114])>.55 else 'white')
    return im

ang=read('angles').set_index(['model','reference'])
def pairs(ax,ids,title):
    z=np.array([[ang.loc[(m,refs[i]),refs[j]] for m in models] for i,j in ids])
    heat(ax,z,[short[i]+' – '+short[j] for i,j in ids],names,title,'YlGnBu',0,130)
fig,(a,b)=plt.subplots(2,1,figsize=(7.5,6.6),height_ratios=[5,10],layout='constrained')
z=f.pivot(index='reference',columns='model',values='R').loc[refs[:5],models].values
heat(a,z,short[:5],names,'A   Concentration  ·  mean resultant length','BuGn',.8,1)
pairs(b,[(0,1),(0,2),(0,3),(0,4),(2,3),(2,4),(3,4),(4,5),(4,6),(5,6)],'B   Angle between reference directions (°)')
save(2)
fig,a=plt.subplots(figsize=(7.5,8),layout='constrained')
pairs(a,list(combinations(range(7),2)),'All reference pairs (°)')
save('S1')

pc=read('pca')
colors=[blue,'#978025','#0678a8','#a43375',orange,'#25446f','#943610','#299675','#7655ac']
def pathplot(ax,m,title,focus=False):
    g=pc[pc.model==m]
    ax.set_title(title,loc='left')
    for i,path in enumerate(paths):
        if focus and i not in [2,4,5,6]:continue
        z=g[(g.label==path)&(g.k>=0)]
        xy=z[['x','y']].values
        col=colors[i]
        ax.plot(*xy.T,'--' if i in (5,6) else '-',color=col,lw=2 if focus else 1.45,label=labels[i])
        ax.scatter(*xy[-1],marker='s',color=col,s=23)
        if focus:
            k=np.linalg.norm(np.diff(xy,axis=0),axis=1).argmax()
            arrow(ax,xy[k],.55*xy[k]+.45*xy[k+1],col)
    anchors=g[g.k==-1]
    if focus:anchors=anchors[anchors.label.isin([refs[2],refs[4]])]
    ax.scatter(anchors.x,anchors.y,s=100,facecolors='none',edgecolors=ink,lw=1.2,zorder=6)
    ax.scatter(*xy[0],marker='*',color=ink,s=128,zorder=7)
    ax.set(xlabel=f'PC1 ({g.pc1.iloc[0]:.4%})',ylabel=f'PC2 ({g.pc2.iloc[0]:.4%})',aspect='equal')
    ax.margins(.13)
    ax.grid(alpha=.23)
    if focus:
        for row in anchors.itertuples():
            ax.annotate('Gray' if row.label==refs[4] else 'S&P',(row.x,row.y),xytext=(10,4) if row.label==refs[4] else (-8,-15),textcoords='offset points',ha='left' if row.label==refs[4] else 'right',weight='bold')
        ax.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,fontsize=9)
fig,((a,b),(c,d))=plt.subplots(2,2,figsize=(11,9.2),layout='constrained')
pathplot(a,models[0],'A   CheXzero')
pathplot(b,models[2],'B   BioViL-T')
pathplot(d,models[2],'D   BioViL-T  ·  shared references',True)
z=pc[pc.k==20].pivot(index='label',columns='model',values='angle').loc[paths,models]
heat(c,z.values,labels,names,'C   Endpoint angle to expected reference (°)','YlGnBu',0,85)
fig.legend(*a.get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,1.055),ncol=9,frameon=False)
save(3)
fig,axes=plt.subplots(3,4,figsize=(16,11),layout='constrained')
for i,m in enumerate(models):
    ax,bot=axes.flat[2*i:2*i+2]
    pathplot(ax,m,names[i])
    for j,path in enumerate(paths):
        g=pc[(pc.model==m)&(pc.label==path)&(pc.k>=0)]
        bot.plot(g.k,g.angle,color=colors[j],ls='--' if j in (5,6) else '-')
    bot.set(xticks=[0,5,10,15,20],xlabel='Stage',ylabel='Angle (°)',ylim=(0,130))
    bot.grid(alpha=.25)
for ax in axes.flat[10:]:ax.axis('off')
axes[2,2].legend(*axes[0,0].get_legend_handles_labels(),loc='center',ncol=2,frameon=False)
save('S2')

motion=read('motion').query("0<k<20 and item!='No Finding'")
assert motion.item.nunique()==14
values=motion.groupby(['basis','path','model']).mean(numeric_only=True).groupby(['basis','path']).mean()
rank=read('metrics').query("method=='Local Plane'").groupby('path').rho.median().loc[paths]
fig=plt.figure(figsize=(10,7.8),layout='constrained')
top,bottom=fig.subfigures(2,1)
axes=top.subplots(1,3)
y=np.arange(9)
def grid(ax,title,ticks):
    ax.set(yticks=y,yticklabels=labels if ticks else [],ylim=(8.55,-.55))
    ax.set_title(title,loc='left')
    ax.grid(axis='x',alpha=.24)
    ax.axhspan(4.5,6.5,color='#fcf1e7',zorder=-1)
for ax,col,scale,end,title in zip(axes,['energy_fraction','eta'],[100,1],[100,90],['A   In-plane energy (%)','B   Deviation (°)']):
    grid(ax,title,ax==axes[0])
    z=values[col].unstack('basis').loc[paths]*scale
    ax.hlines(y,z['global'],z.local,color='#adb9c6',lw=2)
    for key,color,marker in [('global',blue,'o'),('local',orange,'D')]:
        ax.scatter(z[key],y,color=color,marker=marker,label=key.title(),zorder=4)
    ax.set_xlim(-2,end+2)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),frameon=False,ncol=2)
ax=axes[2]
grid(ax,'C   Local score  ·  Spearman ρ',False)
ax.barh(y,rank,height=.44,color=teal)
ax.set_xlim(0,1.12)
for i,v in enumerate(rank):ax.text(v+.02,i,f'{v:.4f}',va='center',fontsize=9)
for j,ax in enumerate(bottom.subplots(1,2)):
    key=['global','local'][j]
    grid(ax,['D   Global plane','E   Local plane'][j]+'  ·  normalized margin RMS',j==0)
    g=values.loc[key].loc[paths]
    for i,(col,color,marker) in enumerate([('inside',blue,'o'),('outside',orange,'s'),('total',ink,'D')]):
        ax.scatter(g[col],y+(i-1)*.21,s=25,label=col.title(),color=color,marker=marker)
    ax.set_xlim(0,values[['inside','outside','total']].max().max()*1.08)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.08),frameon=False,ncol=3)
save(4)

f=read('association').query('n==14')
fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
for i,key in enumerate(['global','local']):
    def matrix(col):return f[f.basis==key].pivot(index='path',columns='model',values=col).loc[paths,models].values
    ax=axes[i]
    im=heat(ax,matrix('rho'),labels if not i else ['']*9,names,['A   Global plane','B   Local plane'][i],'RdBu_r',-1,1,matrix('p'))
    for pos in [4.5,6.5]:ax.axhline(pos,color=ink,lw=1)
fig.colorbar(im,ax=axes,location='bottom',shrink=.5,aspect=45,pad=.06,label='Spearman ρ  ·  angle vs. observed sensitivity')
save(5)
