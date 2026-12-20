"""Extend archived rankings using existing NIH embeddings only."""
from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root.parent/'main_v2'/'experiments'))
from paper_common import EmbeddingCache,NAMES,unit,norm,rms,angle,nih

def read(name):return pd.read_csv(root/'results'/f'{name}.csv')
def save(name,data):pd.DataFrame(data).to_csv(root/'results'/f'v3.6_{name}.csv',index=False)

scores=read('rankings')
metrics=read('metrics')
extra,pairs,summary,refs,ends=[],[],[],[],[]
for model,g in scores.groupby('model',sort=False):
    cache=EmbeddingCache(model)
    bank=cache.load('nih_test',{'image_ids':nih.ids(),'prompts':nih.prompts300()})
    x,t=[unit(bank[k].astype(float)) for k in ['images','texts']]
    h=unit((t[:150]-t[150:]).reshape(15,10,-1).mean(1))[:14]
    mu=x.mean(0)
    image=rms(unit(x-mu)@h.T)
    theta=angle(x@unit(mu))
    refs.append(dict(model=model,reference='NIH',R=norm(mu),mean_deg=theta.mean(),p95_deg=np.percentile(theta,95)))
    for key,b in [('brightness_increase','white'),('brightness_decrease','black')]:
        z=cache.image_noise('nih_test',key,1)
        ref=cache.image_only_noise(b)
        ends.append(dict(model=model,path=key,reference=b,endpoint_dtype=str(z.dtype),reference_dtype=str(ref.dtype),
            all_identical=np.all(z==z[0]),all_match_reference=np.all(z==ref),
            angle_deg=angle(unit(unit(z.astype(float)).mean(0))@unit(ref[0].astype(float)))))
    corr=g.pivot(index='item',columns='path',values='observed').corr(method='spearman')
    for a,b in combinations(g.path.unique(),2):
        pairs.append(dict(model=model,path_a=a,path_b=b,rho=corr.loc[a,b]))
    summary.append(dict(model=model,median_rho=np.median(corr.values[np.triu_indices(9,1)]),
        salt_contrast=corr.loc['salt_and_pepper','contrast_increase'],down_contrast=corr.loc['downscaling','contrast_decrease']))
    for path,d in g.groupby('path',sort=False):
        assert d.item.tolist()==NAMES[:14] and np.allclose(d['Clean Margin'],rms(x@h.T))
        y=d.observed.to_numpy()
        r,p=spearmanr(image,y)
        hit=len(set(np.argsort(-y)[:3])&set(np.argsort(-image)[:3]))/3
        extra.append(dict(model=model,path=path,method='Image Component',rho=r,p=p,overlap=hit))
        scores.loc[d.index,'Image Component']=image
scores['A']=scores['Image Component']**2
scores['B']=scores['Local Plane']**2-scores.A
assert scores.B.min()>=-1e-12
for col in ['observed','Local Plane','Image Component']:
    scores[col+'_rank']=scores.groupby(['model','path'])[col].rank(ascending=False)
save('rankings',scores)
save('metrics',pd.concat([metrics,pd.DataFrame(extra)],ignore_index=True))
save('cross_path',pairs)
save('cross_summary',summary)
save('concentration',pd.concat([read('concentration'),pd.DataFrame(refs)],ignore_index=True))
save('brightness_endpoints',ends)
both=metrics.query("method=='Local Plane'").merge(pd.DataFrame(extra),on=['model','path'],suffixes=('_local','_image'))
for k in ['rho','overlap']:both[k+'_diff']=both[k+'_local']-both[k+'_image']
save('paired',both[['model','path','rho_diff','overlap_diff']])
