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
from dataloader import nih
threadpool_limits(8)
OUT = Path(__file__).resolve().parents[1] / 'outputs' / Path(__file__).stem
TABLES = OUT / 'tables'
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES = OUT / 'figures'
FIGURES.mkdir(parents=True, exist_ok=True)
def save(frame,name):frame.to_csv(TABLES/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=[]
for model in ['chexzero','biovil']:
    cache=EmbeddingCache(model)
    a=cache.load('nih_test',expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_T=unit(a['texts'].astype(float));w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1)
    r_I=unit(unit(a['images'].astype(float)).mean(0))
    for distribution in ['uniform','gaussian']:
        endpoint=unit(cache.image_only_noise(distribution).astype(float));b_I=unit(endpoint.mean(0));g=r_I@b_I
        for level in np.arange(21)/20:
            u_I=unit((a['images'] if level==0 else cache.image_noise('nih_test',distribution,level)).astype(float))
            alpha=(u_I@r_I-g*(u_I@b_I))/(1-g*g);beta=(u_I@b_I-g*(u_I@r_I))/(1-g*g)
            margin=u_I@w.T;noise=beta[:,None]*(b_I@w.T)
            rows.append(dict(model=model,distribution=distribution,level=level,noise_preference_agreement=np.mean((margin>0)==((b_I@w.T)>0)),margin_rms=np.sqrt(np.mean(margin**2)),noise_term_rms=np.sqrt(np.mean(noise**2)),noise_reference_concentration=np.linalg.norm(endpoint[:1000].mean(0))))
frame=pd.DataFrame(rows);save(frame,'7_table2_noise_metrics.csv')
table=frame.pivot(index='level',columns=['model','distribution'],values='noise_preference_agreement')*100
table=table.reindex(columns=pd.MultiIndex.from_product([['chexzero','biovil'],['uniform','gaussian']]))
table.columns=['_'.join(c) for c in table.columns];save(table.reset_index(),'7_table1_noise_preference.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharex=True,sharey=True)
for ax,model in zip(axes,['chexzero','biovil']):
    for dist,color in [('uniform','#1768AC'),('gaussian','#D55E00')]:
        v=frame[(frame.model==model)&(frame.distribution==dist)]
        ax.plot(v.level,100*v.noise_preference_agreement,'o-',label='1ch '+dist,color=color,ms=3)
    ax.set(title={'chexzero':'CheXzero','biovil':'BioViL'}[model],xlabel='Noise ratio',xticks=np.arange(21)/20,ylim=(0,103));ax.tick_params(axis='x',rotation=90);ax.grid(alpha=.2);ax.legend()
axes[0].set_ylabel('Agreement with noise preference (%)')
fig.suptitle('All 25,596 images; distribution-specific noise direction from 1,000 endpoints')
fig.tight_layout();fig.savefig(FIGURES/'7_figure1_noise_preference.png',bbox_inches='tight');plt.close(fig)
