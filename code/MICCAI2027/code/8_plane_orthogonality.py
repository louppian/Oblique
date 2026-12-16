from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'code'))
from utils.embedding_cache import load_cache,read_cache
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def plane(u,mu,b):
    a=unit(u-mu);z=u-b;z=z-(z*a).sum(1)[:,None]*a
    assert np.linalg.norm(z,axis=1).min()>1e-8
    return a,unit(z)
from data import nih
threadpool_limits(8)
OUT=Path(__file__).resolve().parents[1]/'outputs_common'/'8_plane_orthogonality';OUT.mkdir(parents=True,exist_ok=True)
def save(frame,name):frame.to_csv(OUT/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))

rows=[]
for model in ['chexzero','biovil']:
    a=load_cache(ROOT/'cache'/model/'nih_test', ('images','texts','prompts','text_noise','image_ids'), expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_I=unit(a['images'].astype(float));u_T=unit(a['texts'].astype(float));r=unit(u_I.mean(0));w=(u_T[:150]-u_T[150:]).reshape(15,10,-1).mean(1)
    for distribution in ['uniform','gaussian']:
        b=unit(unit(read_cache(ROOT/'cache'/model/'nih_test/noise'/f'{distribution}_reference.npy').astype(float)).mean(0));Q=np.stack([r,unit(b-(b@r)*r)],1)
        global_phi=angle(np.sqrt(np.clip(((w@Q)**2).sum(1)/(w*w).sum(1),0,1)))
        pa,pb=plane(u_I,u_I.mean(0),b);local_phi=angle(np.sqrt(np.clip(((pa@w.T)**2+(pb@w.T)**2)/(w*w).sum(1),0,1))).mean(0)
        for d,name in enumerate(nih.NIH_CLASSES+['No Finding']):rows.append(dict(model=model,distribution=distribution,disease=name,global_phi=global_phi[d],local_phi=local_phi[d]))
frame=pd.DataFrame(rows)
save(frame.groupby(['model','distribution'],sort=False)[['global_phi','local_phi']].mean().reset_index(),'8_table1_plane_orthogonality.csv')
for model,number in [('chexzero',2),('biovil',3)]:save(frame[frame.model==model],f'8_table{number}_{model}_angles.csv')
