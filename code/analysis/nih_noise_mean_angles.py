from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from data.nih_cache import load,noise_path
from utils.sample_geometry import unit
threadpool_limits(4)
OUT=ROOT/'results/analysis/nih_noise_sweep005';rows=[];nf=[]
for model in ['chexzero','biovil']:
    a=load(model);clean=unit(a['images'].astype(float));r=unit(clean.mean(0));u_T=unit(a['texts'].astype(float));w=(u_T[140:150]-u_T[290:300]).mean(0)
    for distribution in ['uniform','gaussian']:
        def path(level):
            return noise_path(model,distribution,level)
        endpoint=unit(np.load(path(1)).astype(float));b=unit(endpoint[:1000].mean(0))
        nf.append(dict(model=model,distribution=distribution,positive_choice_rate=float(np.mean(endpoint@w>0))))
        for level in np.arange(21)/20:
            u=clean if level==0 else unit(np.load(path(level)).astype(float));mean=unit(u.mean(0))
            rows.append(dict(model=model,distribution=distribution,level=level,mean_to_noise_deg=np.degrees(np.arccos(np.clip(mean@b,-1,1))),mean_to_clean_mean_deg=np.degrees(np.arccos(np.clip(mean@r,-1,1)))))
frame=pd.DataFrame(rows);frame.to_csv(OUT/'mean_direction_angles.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(14,5),layout='constrained')
for ax,model in zip(axes,['chexzero','biovil']):
    for distribution,color in [('uniform','#1768AC'),('gaussian','#D55E00')]:
        v=frame[(frame.model==model)&(frame.distribution==distribution)]
        ax.plot(v.level,v.mean_to_noise_deg,'o-',color=color,ms=3,label=f'{distribution}: to noise mean')
        ax.plot(v.level,v.mean_to_clean_mean_deg,'s--',color=color,ms=3,label=f'{distribution}: to clean image mean')
    ax.set(title='CheXzero' if model=='chexzero' else 'BioViL',xlabel='Noise ratio',ylabel='Angle of current image mean direction (degrees)',xticks=np.arange(21)/20)
    ax.tick_params(axis='x',rotation=90);ax.grid(alpha=.2);ax.legend(fontsize=9)
fig.suptitle('Mean direction over all 25,596 images | Fixed clean mean and 1,000-sample noise mean')
fig.savefig(OUT/'mean_direction_angles.png',dpi=180,bbox_inches='tight');plt.close(fig)
scores=pd.read_csv(OUT/'sentence_scores.csv');n=scores[(scores.level==1)&scores.prompt_id.between(140,149)].sort_values(['model','distribution','rank']).groupby(['model','distribution']).head(1)
print('BEST NO FINDING POSITIVE PROMPT');print(n[['model','distribution','prompt','rank','mean_cosine']].to_string(index=False));print(pd.DataFrame(nf).to_string(index=False))
print(frame[frame.level.isin([0,.25,.5,.75,1])].round(4).to_string(index=False))
