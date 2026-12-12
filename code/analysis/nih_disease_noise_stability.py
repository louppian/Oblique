from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from data import nih
from data.nih_cache import load,noise_path
from utils.sample_geometry import unit,plane
threadpool_limits(4)
SOURCE=ROOT/'results/analysis/nih_noise_sweep005';OUT=SOURCE/'disease_stability';OUT.mkdir(exist_ok=True)
names=nih.NIH_CLASSES+['No Finding'];rows=[]
def rms(x):return np.sqrt(np.mean(x*x,axis=0))
for model in ['chexzero','biovil']:
    bank=load(model);x0=unit(bank['images'].astype(float));u_T=unit(bank['texts'].astype(float));w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1);length=np.linalg.norm(w,axis=1);s0=x0@w.T
    for distribution in ['uniform','gaussian']:
        def path(level):
            return noise_path(model,distribution,level)
        b=unit(unit(np.load(path(1))[:1000].astype(float)).mean(0));a,c=plane(x0,x0.mean(0),b);aw=a@w.T;cw=c@w.T
        phi=np.degrees(np.arccos(np.sqrt(np.clip((aw*aw+cw*cw)/length**2,0,1)))).mean(0)
        for level in np.arange(1,21)/20:
            x=unit(np.load(path(level)).astype(float));delta=x-x0;s=x@w.T;change=s-s0
            projected=np.sum(delta*a,axis=1)[:,None]*aw+np.sum(delta*c,axis=1)[:,None]*cw;outside=change-projected
            metrics=dict(margin_change_rms=rms(change),normalized_change=rms(change)/length,relative_change=rms(change)/rms(s0),sign_keep=((s>0)==(s0>0)).mean(0),plane_change=rms(projected)/length,outside_plane_change=rms(outside)/length)
            for d,name in enumerate(names):rows.append(dict(model=model,distribution=distribution,level=level,disease=name,plane_angle=phi[d],**{key:val[d] for key,val in metrics.items()}))
    print(model,'complete',flush=True)
frame=pd.DataFrame(rows);frame.to_csv(OUT/'per_level.csv',index=False)
summary=frame[frame.level<1].groupby(['model','distribution','disease'],sort=False).mean(numeric_only=True).drop(columns='level').reset_index();summary.to_csv(OUT/'summary.csv',index=False)
correlations=[]
for (model,distribution),group in summary.groupby(['model','distribution']):
    for scope,g in [('all15',group),('diseases14',group[group.disease!='No Finding'])]:
        for metric in ['normalized_change','relative_change','sign_keep']:
            result=spearmanr(g.plane_angle,g[metric]);correlations.append(dict(model=model,distribution=distribution,scope=scope,metric=metric,rho=result.statistic,p=result.pvalue))
pd.DataFrame(correlations).to_csv(OUT/'correlations.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(2,2,figsize=(14,10),layout='constrained')
for row,model in enumerate(['chexzero','biovil']):
    for distribution,color,marker in [('uniform','#1768AC','o'),('gaussian','#D55E00','x')]:
        g=summary[(summary.model==model)&(summary.distribution==distribution)]
        for ax,metric in zip(axes[row],['normalized_change','sign_keep']):
            ax.scatter(g.plane_angle,g[metric]*(100 if metric=='sign_keep' else 1),color=color,marker=marker,label=distribution)
            if distribution=='uniform':
                for _,item in g.iterrows():ax.annotate(str(names.index(item.disease)+1),(item.plane_angle,item[metric]*(100 if metric=='sign_keep' else 1)),xytext=(4,3),textcoords='offset points',fontsize=8)
            ax.set_xlabel('Angle of disease difference vector to clean sample plane (degrees)');ax.grid(alpha=.2)
    axes[row,0].set(title=model+' | score change',ylabel='RMS score change / difference-vector norm (lower = more stable)')
    axes[row,1].set(title=model+' | preference retained',ylabel='Original positive/negative preference retained (%)')
    for ax in axes[row]:ax.legend()
fig.suptitle('Disease-wise orthogonality vs noise stability | Mean over noise ratios 0.05 to 0.95\nLabels 1–15 follow the disease table; all 25,596 images')
fig.savefig(OUT/'orthogonality_stability.png',dpi=160,bbox_inches='tight');plt.close(fig)
print(summary[summary.distribution=='uniform'].round(5).to_string(index=False))
print(pd.DataFrame(correlations).round(5).to_string(index=False))
