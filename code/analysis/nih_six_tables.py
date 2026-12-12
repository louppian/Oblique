"""Tables 1,2,3,5,6; mean sample angles, never arccos of a mean cosine."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
from data import nih
from data.nih_cache import load
from utils.sample_geometry import unit,plane
threadpool_limits(8)
OUT=ROOT/'results/analysis/nih_noise_sweep005';OUT.mkdir(parents=True,exist_ok=True)
Y=nih.labels(nih.ids());tables={i:[] for i in [1,3,5,6]};details=[]
def angle(c):return np.degrees(np.arccos(np.clip(c,-1,1)))
for model in ['chexzero','biovil']:
    a=load(model);u_I=unit(a['images'].astype(float));u_T=unit(a['texts'].astype(float));n_I=unit(a['endpoint'][:1000].astype(float));n_T=unit(a['text_noise'].astype(float))
    tables[1].append(dict(model=model,**{name:np.linalg.norm(x.mean(0)) for name,x in [('image',u_I),('image_noise',n_I),('text',u_T),('text_noise',n_T)]}))
    mu_I=u_I.mean(0);r_I=unit(mu_I);r_T=unit(u_T.mean(0));b_I=unit(n_I.mean(0));b_T=unit(n_T.mean(0))
    q_I=np.stack([r_I,unit(b_I-(b_I@r_I)*r_I)],1);q_T=np.stack([r_T,unit(b_T-(b_T@r_T)*r_T)],1)
    v_I=u_I-(u_I@q_I)@q_I.T;v_T=u_T-(u_T@q_T)@q_T.T
    full=u_I@u_T.T;residual=unit(v_I)@unit(v_T).T
    tables[3].append(dict(model=model,original_mean=full.mean(),original_min=full.min(),residual_mean=residual.mean(),residual_min=residual.min()))
    w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1);dv=(v_T[:150]-v_T[150:]).reshape(15,10,-1).mean(1)
    pa,pb=plane(u_I,mu_I,b_I);energy=((pa@w.T)**2+(pb@w.T)**2)/(w*w).sum(1)
    scores={'original':angle(u_I@unit(w).T),'image_residual':angle(unit(v_I)@unit(w).T),'both_residual':angle(unit(v_I)@unit(dv).T)}
    means={}
    for name,values in scores.items():
        positive=np.array([values[Y[:,d],d].mean() for d in range(15)]);negative=np.array([values[~Y[:,d],d].mean() for d in range(15)])
        means[name]=(positive.mean(),negative.mean(),(negative-positive).mean())
        for d in range(15):details.append(dict(model=model,comparison=name,disease=(nih.NIH_CLASSES+['No Finding'])[d],positive_angle=positive[d],negative_angle=negative[d],separation_angle=negative[d]-positive[d]))
    tables[5].append(dict(model=model,plane_energy=energy.mean(),angle_to_sample_plane=angle(np.sqrt(np.clip(energy,0,1))).mean(),image_residual_positive=means['image_residual'][0],image_residual_negative=means['image_residual'][1],both_residual_positive=means['both_residual'][0],both_residual_negative=means['both_residual'][1]))
    tables[6].append(dict(model=model,**{name:values[2] for name,values in means.items()}))
for i,rows in tables.items():
    frame=pd.DataFrame(rows);frame.to_csv(OUT/f'table{i}.csv',index=False);print('TABLE',i,frame.to_string(index=False),sep='\n')
s=pd.read_csv(ROOT/'results/analysis/nih_base_sample_plane_gap300/summary.csv');s.query("mode=='ensemble' and level in [0,1]")[['model','level','sample_angle_min','sample_angle_max']].to_csv(OUT/'table2.csv',index=False)
pd.DataFrame(details).to_csv(OUT/'angles_per_disease.csv',index=False)
