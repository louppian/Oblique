from dataset import ROOT,CLASSES,DISPLAY
from itertools import combinations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


def run(dataset):
    count=len(CLASSES[dataset])
    root=ROOT/'results'/dataset
    out=ROOT/'figure'/dataset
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

    # Figure 1 uses the v3.5 sphere schematic.
    from runpy import run_path
    arrow=run_path(str(ROOT.parent/'v3'/'code'/'method_v35.py'),init_globals={'figure_target':out/'figure1.png'})['arrow']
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

    f=read('association').query('n==@count')
    fig,axes=plt.subplots(1,2,figsize=(12,4.3),layout='constrained')
    for i,key in enumerate(['global','local']):
        def matrix(col):return f[f.basis==key].pivot(index='path',columns='model',values=col).loc[paths,models].values
        ax=axes[i]
        im=heat(ax,matrix('rho'),labels if not i else ['']*9,names,['A   Global plane','B   Local plane'][i],'RdBu_r',-1,1)
        for pos in [4.5,6.5]:ax.axhline(pos,color=ink,lw=1)
    fig.colorbar(im,ax=axes,location='bottom',shrink=.5,aspect=45,pad=.06,label='Spearman ρ  ·  angle vs. observed sensitivity')
    save(5)

    scores=read('rankings')
    codes=['G','U','SP','Gr','D','C+','C−','B+','B−']
    def ranking(indices,num):
        nonlocal fig
        fig,axs=plt.subplots(len(indices),3,figsize=(13,5.7*len(indices)),squeeze=False,layout='constrained')
        for row,i in enumerate(indices):
            sub=scores[scores.model==models[i]]
            items=sub.item.unique()
            def wide(col):return sub.pivot(index='item',columns='path',values=col).loc[items,paths]
            for j,key in enumerate(['observed_rank','Local Plane_rank','observed']):
                ax=axs[row,j]
                corr=j==2
                z=wide(key).corr(method='spearman').values if corr else wide(key).values
                im=ax.imshow(z,aspect='equal' if corr else 'auto',cmap='RdBu_r' if corr else 'YlGnBu_r',
                             vmin=-1 if corr else 1,vmax=1 if corr else count)
                ax.set(xticks=range(9),xticklabels=codes,yticks=range(len(z)),
                       yticklabels=codes if corr else items if j==0 else ['']*count)
                ax.xaxis.tick_top()
                title=['Observed rank','Local Plane rank','Observed rank correlation'][j]
                ax.set_title(f'{chr(65+row*3+j)}   {names[i]}  ·  {title}',loc='left')
                if corr:
                    fig.colorbar(im,ax=ax,location='bottom',pad=.04,aspect=26,label='Spearman ρ')
                else:
                    for (r,k),v in np.ndenumerate(z):
                        ax.text(k,r,str(int(v)),ha='center',va='center',color='white' if v<=6 else ink,
                                weight='bold' if v<=3 else 'normal')
        save(num)

    order=read('cross_path').groupby('model').rho.median().sort_values(ascending=False).index
    index=[list(models).index(m) for m in order]
    ranking([index[0],index[-1]],6)
    for i,j in enumerate(index[1:-1],3):ranking([j],f'S{i}')

if __name__=='__main__':
    for dataset in CLASSES:run(dataset)
