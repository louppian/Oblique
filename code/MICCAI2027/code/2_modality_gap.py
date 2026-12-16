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
OUT=Path(__file__).resolve().parents[1]/'outputs_common'/'2_modality_gap';OUT.mkdir(parents=True,exist_ok=True)
def save(frame,name):frame.to_csv(OUT/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))

rows=[];global_rows=[]
for model in ['chexzero','biovil']:
    a=load_cache(ROOT/'cache'/model/'nih_test', ('images','texts','prompts','text_noise','image_ids'), expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_I=unit(a['images'].astype(float));u_T=unit(a['texts'].astype(float));endpoint=unit(read_cache(ROOT/'cache'/model/'nih_test/noise/uniform_1.00.npy').astype(float))
    b_I=unit(unit(read_cache(ROOT/'cache'/model/'nih_test/noise/uniform_reference.npy').astype(float)).mean(0));b_T=unit(unit(a['text_noise'].astype(float)).mean(0));ta,tb=plane(u_T,u_T.mean(0),b_T)
    r_I=unit(u_I.mean(0));r_T=unit(u_T.mean(0))
    Q_I=np.stack([r_I,unit(b_I-(b_I@r_I)*r_I)],1);Q_T=np.stack([r_T,unit(b_T-(b_T@r_T)*r_T)],1)
    theta=angle(np.linalg.svd(Q_I.T@Q_T,compute_uv=False))
    global_rows.append(dict(model=model,global_angle_min=theta[0],global_angle_max=theta[1]))
    for level,x in [(0,u_I),(1,endpoint)]:
        ia,ib=plane(x,u_I.mean(0),b_I);total=np.zeros(2)
        for start in range(0,len(x),1024):
            p,q=ia[start:start+1024],ib[start:start+1024]
            h=np.stack([p@ta.T,p@tb.T,q@ta.T,q@tb.T],-1).reshape(len(p),300,2,2)
            total+=angle(np.linalg.svd(h,compute_uv=False)).sum((0,1))
        rows.append(dict(model=model,level=level,angle_min=total[0]/len(x)/300,angle_max=total[1]/len(x)/300))
save(pd.DataFrame(rows),'2_table1_modality_gap.csv')

save(pd.DataFrame(global_rows),'2_table2_global_modality_gap.csv')
