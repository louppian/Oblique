from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator,PercentFormatter
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from data.nih_cache import load,noise_path as path
from utils.sample_geometry import unit
threadpool_limits(8)
OUT=ROOT/'results/analysis/nih_noise_sweep005';rows=[];sentences=[]
for model in ['chexzero','biovil']:
    a=load(model);u_T=unit(a['texts'].astype(float));w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1)
    r_I=unit(unit(a['images'].astype(float)).mean(0))
    for distribution in ['uniform','gaussian']:
        endpoint=unit(np.load(path(model,distribution,1)).astype(float));b_I=unit(endpoint[:1000].mean(0));g=r_I@b_I
        for level in np.arange(21)/20:
            u_I=unit((a['images'] if level==0 else np.load(path(model,distribution,level))).astype(float))
            alpha=(u_I@r_I-g*(u_I@b_I))/(1-g*g);beta=(u_I@b_I-g*(u_I@r_I))/(1-g*g)
            margin=u_I@w.T;noise=beta[:,None]*(b_I@w.T);means=u_I.mean(0)@u_T.T
            rows.append(dict(model=model,distribution=distribution,level=level,noise_preference_agreement=np.mean((margin>0)==((b_I@w.T)>0)),margin_rms=np.sqrt(np.mean(margin**2)),noise_term_rms=np.sqrt(np.mean(noise**2)),noise_reference_concentration=np.linalg.norm(endpoint[:1000].mean(0))))
            order=np.argsort(-means,kind='stable');rank=np.empty(300,int);rank[order]=np.arange(1,301)
            for j,prompt in enumerate(a['prompts']):sentences.append(dict(model=model,distribution=distribution,level=level,prompt_id=j,prompt=str(prompt),mean_cosine=means[j],rank=rank[j]))
frame=pd.DataFrame(rows);frame.to_csv(OUT/'noise_metrics.csv',index=False)
table=frame.pivot(index='level',columns=['model','distribution'],values='noise_preference_agreement')*100
table=table.reindex(columns=pd.MultiIndex.from_product([['chexzero','biovil'],['uniform','gaussian']]))
table.to_csv(OUT/'table4.csv')
all_scores=pd.DataFrame(sentences);all_scores.to_csv(OUT/'sentence_scores.csv',index=False);top=all_scores[all_scores['rank']<=3];top.to_csv(OUT/'top3_sentences.csv',index=False)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
fig,axes=plt.subplots(1,2,figsize=(13,4.5),sharex=True,sharey=True)
for ax,model in zip(axes,['chexzero','biovil']):
    for dist,color in [('uniform','#1768AC'),('gaussian','#D55E00')]:
        v=frame[(frame.model==model)&(frame.distribution==dist)]
        ax.plot(v.level,100*v.noise_preference_agreement,'o-',label='1ch '+dist,color=color,ms=3)
    ax.set(title={'chexzero':'CheXzero','biovil':'BioViL'}[model],xlabel='Noise ratio',xticks=np.arange(21)/20,ylim=(0,103));ax.tick_params(axis='x',rotation=90);ax.grid(alpha=.2);ax.legend()
axes[0].set_ylabel('Agreement with noise preference (%)')
fig.suptitle('All 25,596 images; distribution-specific noise direction from 1,000 endpoints')
fig.tight_layout();fig.savefig(OUT/'noise_preference.png',bbox_inches='tight');plt.close(fig)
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
    fig.savefig(OUT/f'{model}_top3_sentences.png',bbox_inches='tight');plt.close(fig)
print(table.round(3).to_string());print('TOP3 ENDPOINT');print(top[top.level==1][['model','distribution','rank','prompt','mean_cosine']].to_string(index=False))
