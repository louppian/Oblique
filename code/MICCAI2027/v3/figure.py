from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root=Path(__file__).parent
def read(name):return pd.read_csv(root/'results'/f'{name}.csv')
def finish(n):
    fig.savefig(root/'figure'/f'figure{n}.png',dpi=320,bbox_inches='tight',pad_inches=.08)
    plt.close(fig)

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlepad':9})
df=read('angles')
models=df.model.unique()
names=['CheXzero','BioViL','BioViL-T','CXR-CLIP-R50','CXR-CLIP-SwinT']
refs=['G','U','S&P','Grid','Gray','W','B']
paths=read('association').path.unique()
labels=['Gaussian','Uniform','S&P','Grid','Down','C+','C−','B+','B−']
colors=['#0068ad','#db8115','#00996c','#b63c71','#7149ad','#a63b24','#507624','#168da4','#434958']
def heat(ax,z,x,y,title,limit=0):
    im=ax.imshow(z,cmap='RdBu_r' if limit else 'YlGnBu',vmin=-limit,vmax=limit or vmax)
    ax.set(xticks=range(len(x)),xticklabels=x,yticks=range(len(y)),yticklabels=y,title=title)
    ax.tick_params(length=0,labelsize=8)
    for (i,j),v in np.ndenumerate(z):
        ax.text(j,i,f'{v:.2f}' if limit else f'{v:.1f}',ha='center',va='center',fontsize=8,color='white' if abs(im.norm(v)-(.5 if limit else 0))>(.31 if limit else .62) else '#152331')
    return im

fig,axes=plt.subplots(2,3,figsize=(12,7.6),layout='constrained')
vmax=df.iloc[:,:7].values.max()
for ax,m,title in zip(axes.flat,models,names):
    im=heat(ax,df[df.model==m].iloc[:,:7].values,refs,refs,title)
ax=axes[-1,-1]
ax.axis('off')
ax.text(.1,.8,'Reference directions',weight='bold',transform=ax.transAxes)
ax.text(.1,.69,'G   Gaussian      U   Uniform\nS&P   Salt-and-pepper\nGrid   Periodic grid\nGray   Solid gray\nW   White          B   Black',linespacing=1.7,va='top',transform=ax.transAxes)
fig.colorbar(im,cax=ax.inset_axes([.1,.18,.75,.05]),orientation='horizontal',label='Angle (degrees)')
finish(1)

df=read('pca')
fig,axes=plt.subplots(2,5,figsize=(16,6.7),layout='constrained')
for j,(m,title) in enumerate(zip(models,names)):
    ax,bot=axes[:,j]
    f=df[df.model==m]
    anchors=f[f.k==-1]
    for path,c,label in zip(paths,colors,labels):
        g=f[(f.label==path)&(f.k>=0)]
        ax.plot(g.x,g.y,'.-',ms=3,lw=1,color=c)
        ax.scatter(g.x.iloc[-1],g.y.iloc[-1],s=23,marker='s',color=c)
        bot.plot(g.k,g.angle,color=c,label=label,lw=1.6)
    ax.scatter(anchors.x,anchors.y,s=55,facecolors='none',edgecolors='black',zorder=5)
    ax.scatter(*anchors.iloc[0][['x','y']],marker='*',s=75,color='black',zorder=6)
    ax.set(title=title,xlabel=f'PC1 ({f.pc1.iloc[0]:.1%})',ylabel=f'PC2 ({f.pc2.iloc[0]:.1%})',aspect='equal')
    bot.set(xticks=[0,5,10,15,20],xlabel='Stage',ylim=(0,df.angle.max()*1.04))
    bot.grid(alpha=.2)
axes[1,0].set_ylabel('Angle to reference (degrees)')
fig.legend(*axes[1,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.065),ncol=9,frameon=False)
finish(2)

df=read('motion').query('0<k<20')
fig,axes=plt.subplots(2,3,figsize=(14,7.5),layout='constrained')
for row,basis in enumerate(['global','local']):
    f=df[df.basis==basis].groupby(['model','path']).mean(numeric_only=True).groupby('path').mean().loc[paths]
    for ax,cols,title in zip(axes[row],[['energy_fraction'],['eta'],['inside','outside','total']],['In-plane energy (%)','Deviation (degrees)','Normalized margin RMS']):
        for i,col in enumerate(cols):
            width=.24 if len(cols)>1 else .63
            ax.barh(np.arange(9)+(i-(len(cols)-1)/2)*width,f[col]*(100 if col=='energy_fraction' else 1),height=width,color=['#126784','#dd8a31','#343343'][i],label=col.capitalize())
        ax.set(yticks=range(9),yticklabels=labels,title=basis.title()+'  |  '+title,xlim=(0,100 if cols[0]=='energy_fraction' else 90 if cols[0]=='eta' else None))
        ax.invert_yaxis()
        if len(cols)>1:ax.legend(loc='upper center',bbox_to_anchor=(.5,-.09),ncol=3,frameon=False)
finish(3)

df=read('association').query('n==14')
fig,axes=plt.subplots(2,1,figsize=(10,6.4),layout='constrained')
for ax,basis in zip(axes,['global','local']):
    z=df[df.basis==basis].pivot(index='model',columns='path',values='rho').loc[models,paths]
    im=heat(ax,z.values,labels,names,basis.title()+' plane',1)
    ax.set_aspect('auto')
fig.colorbar(im,ax=axes,label='Spearman ρ  ·  14 diseases',shrink=.88)
finish(4)
