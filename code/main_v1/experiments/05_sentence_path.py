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
sentences=[];directions=[]
for model in ['chexzero','biovil']:
    cache=EmbeddingCache(model)
    a=cache.load('nih_test',expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_T=unit(a['texts'].astype(float));clean=unit(a['images'].astype(float));r=unit(clean.mean(0))
    for distribution in ['uniform','gaussian']:
        b=unit(unit(cache.image_only_noise(distribution).astype(float)).mean(0))
        for level in np.arange(21)/20:
            u_I=clean if level==0 else unit(cache.image_noise('nih_test',distribution,level).astype(float));mean=u_I.mean(0);scores=mean@u_T.T
            directions.append(dict(model=model,distribution=distribution,level=level,mean_to_noise_deg=angle(unit(mean)@b),mean_to_clean_mean_deg=angle(unit(mean)@r)))
            rank=np.empty(300,int);rank[np.argsort(-scores,kind='stable')]=np.arange(1,301)
            for j,prompt in enumerate(a['prompts']):sentences.append(dict(model=model,distribution=distribution,level=level,prompt_id=j,prompt=str(prompt),mean_cosine=scores[j],rank=rank[j]))
all_scores=pd.DataFrame(sentences);top=all_scores[all_scores['rank']<=3]
save(top.sort_values(['model','distribution','level','rank']),'5_table1_top3_sentences.csv')
frame=pd.DataFrame(directions);save(frame,'5_table2_mean_direction_angles.csv')
first=top[top['rank']==1].sort_values(['model','distribution','level']);change=first.groupby(['model','distribution']).prompt_id.shift().ne(first.prompt_id)
save(first[change],'5_table3_top1_changes.csv')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
from matplotlib.lines import Line2D
for model in ['chexzero','biovil']:
    names=top[top.model==model].groupby('prompt_id').agg(count=('level','size'),prompt=('prompt','first')).sort_values('count',ascending=False)
    colors={j:plt.cm.tab20(i/20) for i,j in enumerate(names.index)}
    fig=plt.figure(figsize=(15,8 if len(names)<=12 else 10),layout='constrained');grid=fig.add_gridspec(2,2,height_ratios=[3,2 if len(names)<=12 else 3])
    axes=[fig.add_subplot(grid[0,0])];axes.append(fig.add_subplot(grid[0,1],sharey=axes[0]))
    for ax,dist in zip(axes,['uniform','gaussian']):
        for j,record in names.iterrows():
            scores=all_scores[(all_scores.model==model)&(all_scores.distribution==dist)&(all_scores.prompt_id==j)].sort_values('level')
            selected=scores['rank']<=3
            ax.plot(scores.level,scores.mean_cosine.where(selected),'o-',color=colors[j],lw=1.4,ms=4)
        ax.set(title='1ch '+dist,xlabel='Noise ratio',xticks=np.arange(21)/20)
        ax.tick_params(axis='x',rotation=90);ax.grid(alpha=.2)
    axes[0].set_ylabel('Mean original cosine over all 25,596 images')
    legend=fig.add_subplot(grid[1,:]);legend.axis('off')
    legend.legend(handles=[Line2D([],[],color=colors[j],marker='o',label=record['prompt']) for j,record in names.iterrows()],loc='center',ncol=2,fontsize=10,frameon=False)
    fig.suptitle(f'{"BioViL" if model=="biovil" else "CheXzero"}: Top 3 sentences at each noise ratio\nSame sentence = same color; points shown only while ranked in the top 3')
    fig.savefig(FIGURES/f'5_figure{1 if model=="chexzero" else 2}_{model}_top3_sentences.png',bbox_inches='tight');plt.close(fig)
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
fig.savefig(FIGURES/'5_figure3_mean_direction_angles.png',dpi=180,bbox_inches='tight');plt.close(fig)
