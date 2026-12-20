from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from importlib import import_module
EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def plane(u,mu,b):
    a=unit(u-mu);z=u-b;z=z-(z*a).sum(1)[:,None]*a
    assert np.linalg.norm(z,axis=1).min()>1e-8
    return a,unit(z)
from dataloader import nih
threadpool_limits(8)
OUT = Path(__file__).resolve().parents[1] / 'outputs' / Path(__file__).stem
TABLES = OUT / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES = OUT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
def save(frame,name):frame.to_csv(TABLES/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
names=nih.NIH_CLASSES+['No Finding'];rows=[]
def rms(x):return np.sqrt(np.mean(x*x,axis=0))
for model in ['chexzero','biovil']:
    cache=EmbeddingCache(model)
    bank=cache.load('nih_test',expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});x0=unit(bank['images'].astype(float));u_T=unit(bank['texts'].astype(float));w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1);length=np.linalg.norm(w,axis=1);s0=x0@w.T
    labels=nih.labels(nih.ids())
    clean_auc=roc_auc_score(labels,s0,average=None)
    for distribution in ['uniform','gaussian']:
        b=unit(unit(cache.image_only_noise(distribution).astype(float)).mean(0));a,c=plane(x0,x0.mean(0),b);aw=a@w.T;cw=c@w.T
        phi=np.degrees(np.arccos(np.sqrt(np.clip((aw*aw+cw*cw)/length**2,0,1)))).mean(0)
        r=unit(x0.mean(0));Q=np.stack([r,unit(b-(b@r)*r)],1)
        global_phi=angle(np.sqrt(np.clip(((w@Q)**2).sum(1)/length**2,0,1)))
        for level in np.arange(1,21)/20:
            x=unit(cache.image_noise('nih_test',distribution,level).astype(float));delta=x-x0;s=x@w.T;change=s-s0
            projected=np.sum(delta*a,axis=1)[:,None]*aw+np.sum(delta*c,axis=1)[:,None]*cw;outside=change-projected
            metrics=dict(margin_change_rms=rms(change),normalized_change=rms(change)/length,relative_change=rms(change)/rms(s0),sign_keep=((s>0)==(s0>0)).mean(0),plane_change=rms(projected)/length,outside_plane_change=rms(outside)/length)
            auroc=roc_auc_score(labels,s,average=None)
            metrics.update(auroc=auroc,auc_drop=clean_auc-auroc,macro_auc14=np.full_like(auroc,auroc[:14].mean()))
            for d,name in enumerate(names):rows.append(dict(model=model,distribution=distribution,level=level,disease=name,local_phi=phi[d],global_phi=global_phi[d],**{key:val[d] for key,val in metrics.items()}))
    print(model,'complete',flush=True)
frame=pd.DataFrame(rows);save(frame,'9_table3_per_level.csv')
summary=frame[frame.level<1].groupby(['model','distribution','disease'],sort=False).mean(numeric_only=True).drop(columns='level').reset_index();
for model,g in summary.groupby('model',sort=False):save(g,f'9_table{1 if model=="chexzero" else 2}_{model}_stability.csv')

correlations=[]
for (model,distribution),g in summary.groupby(['model','distribution']):
    for basis in ['global','local']:
        for metric in ['normalized_change','relative_change','sign_keep']:
            result=spearmanr(g[basis+'_phi'],g[metric]);correlations.append(dict(model=model,distribution=distribution,basis=basis,scope='all15',metric=metric,rho=result.statistic,p=result.pvalue))
save(pd.DataFrame(correlations),'9_table4_correlations.csv')
# Separate intermediate levels and endpoint. No Finding is excluded from AUROC correlations.
results=[]
for stage,data in [('intermediate',summary),('endpoint',frame[frame.level==1])]:
    for (model,distribution),group in data.groupby(['model','distribution']):
        for basis in ('global','local'):
            for metric in ('normalized_change','sign_keep','auroc','auc_drop'):
                g=group[group.disease!='No Finding'] if metric in ('auroc','auc_drop') else group
                rho,p=spearmanr(g[basis+'_phi'],g[metric])
                results.append(dict(model=model,distribution=distribution,stage=stage,basis=basis,metric=metric,n=len(g),rho=rho,p_unadjusted=p))
save(pd.DataFrame(results),'9_table5_stage_correlations.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,4,figsize=(21,10),layout='constrained')
for row,model in enumerate(['chexzero','biovil']):
    for col,(basis,metric) in enumerate([('global','normalized_change'),('local','normalized_change'),('global','sign_keep'),('local','sign_keep')]):
        ax=axes[row,col]
        for distribution,color,marker in [('uniform','#1768AC','o'),('gaussian','#D55E00','x')]:
            g=summary[(summary.model==model)&(summary.distribution==distribution)];scale=100 if metric=='sign_keep' else 1
            ax.scatter(g[basis+'_phi'],g[metric]*scale,color=color,marker=marker,label=distribution)
            if distribution=='uniform':
                for _,item in g.iterrows():ax.annotate(str(names.index(item.disease)+1),(item[basis+'_phi'],item[metric]*scale),xytext=(3,3),textcoords='offset points',fontsize=8)
        ax.set(title=model+' | '+basis,xlabel='Angle to '+basis+' image plane (degrees)',ylabel='Original selection retained (%)' if metric=='sign_keep' else 'RMS score change / norm(w)');ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.suptitle('Figure 9-1. Global vs local plane angles and stability | 15 items; mean over noise ratios 0.05 to 0.95')
fig.savefig(FIGURES/'9_figure1_orthogonality_stability.png',dpi=150,bbox_inches='tight');plt.close(fig)
