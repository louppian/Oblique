from dataset import ROOT,TRAIN,CLASSES,DISPLAY
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def run(dataset=TRAIN):
    count=len(CLASSES['mimic_test'])
    root=ROOT/'results'/dataset
    out=ROOT/'figure'
    out.mkdir(parents=True,exist_ok=True)
    def read(key):return pd.read_csv(root/f'{key}.csv')
    ink,blue,orange,teal='#17283d','#2662ad','#c24d16','#007866'
    plt.rcParams.update({'font.size':10,'text.color':ink,'axes.labelcolor':ink,'axes.titleweight':'bold',
        'axes.titlepad':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a5b2bc',
        'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':ink,'ytick.color':ink,
        'xtick.major.size':0,'ytick.major.size':0,'axes.axisbelow':True})
    def save(n):
        fig.savefig(out/f'figure{n}.png',dpi=320,bbox_inches='tight',pad_inches=.12)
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

    fig=plt.figure(figsize=(12,9.5),layout='constrained')
    layout=fig.add_gridspec(3,2,height_ratios=[3,3,1.8])
    axs=np.array([fig.add_subplot(layout[i//2,i%2]) for i in range(4)])
    d=fig.add_subplot(layout[2,:])
    d.set(xlim=(0,20),ylim=(0,4))
    d.set_title('E   Freeze Train scores before independent validation',loc='left')
    d.axis('off')
    for ax,title in zip(axs.flat,['A   Unit sphere and reference directions','B   Global and local planes','C   Disease normals','D   Path and displacement']):
        ax.set(xlim=(0,10),ylim=(0,6),aspect='equal')
        ax.set_title(title,loc='left')
        ax.axis('off')
    first,a,b,c=axs.flat
    def sphere(ax,o,r):
        ax.add_patch(plt.Circle(o,r,fc='#f6f9fc',ec='#9dadbf',lw=1.2))
    def point(ax,p,t,dx,dy,col=ink):
        ax.scatter(*p,s=24,color=col,zorder=6)
        label(ax,p[0]+dx,p[1]+dy,t,col)

    # Orthographic view of the unit sphere. Global: y=0. Affine local: x=h.
    o=np.array([4.35,3.0])
    R=2.78
    sphere(a,o,R)
    h=.60
    r=np.sqrt(1-h*h)
    proj=np.array([[np.sqrt(3)/2,0,.5],[-.25,np.sqrt(3)/2,np.sqrt(3)/4]])
    def view(x,y,z):return o+R*proj@np.array([x,y,z])
    t=np.linspace(0,2*np.pi,400)
    for xyz,col in [((np.cos(t),0*t,np.sin(t)),blue),((h+0*t,r*np.cos(t),r*np.sin(t)),teal)]:
        poly=(o[:,None]+R*proj@np.array(xyz)).T
        plane(a,poly,col)
        a.plot(*poly.T,color=col,lw=2)
    M,B,U=view(h,0,0),view(h,0,r),view(h,-r,0)
    sphere(first,o,R)
    for p,name,col in [(view(1,0,0),r'$r_M$',blue),(U,r'$u_i$',teal),(B,r'$b_c$',orange)]:
        arrow(first,o,p,col)
        point(first,p,name,.38,.05,col)
    point(first,o,'O',-.25,.25)
    line(a,view(h,0,-r),B,ink,'--',1)
    arrow(a,o,view(1,0,0),blue)
    line(a,U,B,orange,':',2)
    for p,s,dx,dy in [(o,'O',-.27,.24),(M,r'$\mu_M$',0,-.46),(view(1,0,0),r'$r_M$',.34,0),(U,r'$u_i$',.35,-.05),(B,r'$b_c$',.35,.2)]:
        point(a,p,s,dx,dy)
    for i,(txt,col) in enumerate([('Global',blue),('Local',teal),('Chord',orange)]):
        y=5.65-.68*i
        line(a,(7.8,y),(8.4,y),col,':' if i==2 else '-',2)
        a.text(8.55,y,txt,va='center',color=col,fontsize=11)
    plane(b,[(.2,.45),(8.5,.45),(9.8,1.94),(1.5,1.94)],teal)
    for i,(x,t,col) in enumerate([(1,28,blue),(6,70,orange)],1):
        p=(x,1.2)
        q=(x+4*np.cos(np.deg2rad(t)),1.2+4*np.sin(np.deg2rad(t)))
        foot=(q[0],1.2)
        arrow(b,p,q,col);arrow(b,p,foot,teal);line(b,foot,q,col,'--',1)
        arc(b,p,t,1.25 if i==1 else .85,rf'$\phi_{i}$')
        label(b,q[0],q[1]+.46,rf'$\hat w_{i}$',col)
        label(b,(x+foot[0])/2,.68,rf'$\cos\phi_{i}$',teal)
    # A discrete normalized trajectory, shown in orthographic projection.
    center=np.array([2.48,3.15])
    sphere(c,center,2.34)
    t=np.linspace(0,1,21)
    theta=np.deg2rad(212-191*t)
    lat=.32+.69*np.sin(np.pi*t)**2
    xyz=np.stack([np.cos(lat)*np.cos(theta),np.cos(lat)*np.sin(theta),np.sin(lat)])
    assert np.allclose(np.linalg.norm(xyz,axis=0),1)
    xy=center[:,None]+2.34*xyz[:2]
    start,k,end=xy[:,0],xy[:,12],xy[:,-1]
    target=center+2.34*np.array([.78,-.55])
    line(c,start,target,orange,':',2)
    c.plot(*xy,'o',ms=3.7,color=blue)
    arrow(c,start,k)
    point(c,start,r'$u_i$',0,-.44)
    point(c,k,r'$u_{i,k}^a$',-.44,.55,blue)
    point(c,end,r'$u_{i,T}^a$',.51,.31,blue)
    point(c,target,r'$b_c$',-.02,-.46,orange)
    label(c,1.82,2.95,r'$\Delta u$')
    p,h,q=(5.38,1.65),(8.62,1.65),(8.62,4.55)
    plane(c,[(4.96,1.08),(9.04,1.08),(9.75,2.22),(5.67,2.22)],teal)
    arrow(c,p,h,teal);arrow(c,h,q,orange);arrow(c,p,q)
    arc(c,p,np.degrees(np.arctan2(2.9,3.24)),1.18,r'$\eta$')
    label(c,7,.7,r'$\Delta u_\parallel$',teal)
    label(c,9.34,3.2,r'$\Delta u_\perp$',orange)
    label(c,6.54,3.47,r'$\Delta u$')
    label(d,2.5,2,'MIMIC Train\nClean images + 7 references',teal)
    arrow(d,(5,2),(6,2))
    label(d,9,2,'Fixed plane geometry\nTarget prompt normals',blue)
    for y,target,col in [(3,'MIMIC Test   /   13 findings',teal),(1,'NIH Test   /   14 findings',orange)]:
        arrow(d,(11.6,2),(13,y),col)
        label(d,16.5,y,target,col)
    save(1)
    f=read('concentration')
    models=f.model.unique()
    names=['CheXzero','BioViL','BioViL-T','R50','SwinT']
    refs=f.reference.unique()
    short=['Gaussian','Uniform','S&P','Grid','Gray','White','Black']
    paths=read('association').path.unique()
    labels=['Gaussian','Uniform','S&P','Grid','Down','C+','C−','B+','B−']
    def heat(ax,z,rows,cols,title,cmap='Blues',lo=0,hi=1):
        im=ax.imshow(z,cmap=cmap,vmin=lo,vmax=hi,aspect='auto')
        ax.set(xticks=range(len(cols)),xticklabels=cols,yticks=range(len(rows)),yticklabels=rows)
        ax.xaxis.tick_top()
        ax.set_title(title,loc='left')
        for (i,j),v in np.ndenumerate(z):
            rgb=im.cmap(im.norm(v))[:3]
            ax.text(j,i,f'{v:.4f}',ha='center',va='center',fontsize=9,color=ink if np.dot(rgb,[.299,.587,.114])>.55 else 'white')
        return im

    ang=read('angles').set_index(['model','reference'])
    def pairs(ax,ids,title):
        z=np.array([[ang.loc[(m,refs[i]),refs[j]] for m in models] for i,j in ids])
        heat(ax,z,[short[i]+' – '+short[j] for i,j in ids],names,title,'YlGnBu',0,130)
    fig,(a,b)=plt.subplots(2,1,figsize=(7.5,6.6),height_ratios=[6,10],layout='constrained')
    z=f.pivot(index='reference',columns='model',values='R').loc[[DISPLAY[dataset],*refs[:5]],models].values
    heat(a,z,[DISPLAY[dataset],*short[:5]],names,'A   Concentration  ·  mean resultant length','BuGn',.25,1)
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
    assert motion.item.nunique()==count
    values=motion.groupby(['basis','path','model']).mean(numeric_only=True).groupby(['basis','path']).mean()
    rank=read('association').query("basis=='local'").groupby('path').rho.median().loc[paths]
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
    grid(ax,'C   Local angle  ·  Spearman ρ',False)
    ax.barh(y,rank,height=.44,color=teal)
    ax.set_xlim(-1.05,1.2)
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

    f=read('association').query('n==@count')
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    for i,key in enumerate(['global','local']):
        def matrix(col):return f[f.basis==key].pivot(index='path',columns='model',values=col).loc[paths,models].values
        ax=axes[i]
        im=heat(ax,matrix('rho'),labels if not i else ['']*9,names,['A   Global plane','B   Local plane'][i],'RdBu_r',-1,1)
        for pos in [4.5,6.5]:ax.axhline(pos,color=ink,lw=1)
    fig.colorbar(im,ax=axes,location='bottom',shrink=.5,aspect=45,pad=.06,label='Spearman ρ  ·  angle vs. observed sensitivity')
    save("S3")

    fig,axes=plt.subplots(2,2,figsize=(13,10),layout='constrained')
    for i,(d,items) in enumerate(CLASSES.items()):
        r=pd.read_csv(ROOT/'results'/d/'rankings.csv')
        for j,field in enumerate(['Local Plane_rank','observed_rank']):
            ax=axes[i,j]
            z=r.groupby(['item','path'])[field].median().unstack().loc[items,paths].values
            ax.imshow(z<=3,cmap='Blues',vmin=0,vmax=1.35,aspect='auto')
            ax.set(xticks=range(9),xticklabels=labels,yticks=range(len(items)),yticklabels=items if not j else ['']*len(items))
            ax.tick_params(axis='x',rotation=35)
            ax.set_title(DISPLAY[d]+'  ·  '+('Observed' if j else 'Estimated')+' median rank across models')
            for (u,v),value in np.ndenumerate(z):
                ax.text(v,u,f'{value:g}',ha='center',va='center',color='white' if value<=3 else ink)
    save(5)
    trials=pd.read_csv(ROOT/'results'/'stability_trials.csv')
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for j,d in enumerate(CLASSES):
        for i,key in enumerate(['rho','overlap']):
            ax=axes[i,j]
            for method,color in [('Global Plane',blue),('Local Plane',orange)]:
                v=trials[(trials.dataset==d)&(trials.method==method)].groupby(['n','trial'])[key].mean().unstack()
                ax.errorbar(range(len(v)),v.mean(axis=1),yerr=v.std(axis=1).fillna(0),label=method,color=color,marker='o',capsize=3)
            ax.set(xticks=range(len(v)),xticklabels=[str(n) for n in v.index[:-2]]+['1/patient','All'],ylabel=['Spearman ρ','Overlap@3'][i],title=DISPLAY[d])
            ax.tick_params(axis='x',rotation=35)
            ax.grid(alpha=.25)
            ax.legend(frameon=False)
    save(6)

if __name__=='__main__':run()
