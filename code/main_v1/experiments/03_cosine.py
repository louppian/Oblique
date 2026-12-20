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
def save(frame,name):frame.to_csv(TABLES/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))
rows=[]
for model in ['chexzero','biovil']:

    cache=EmbeddingCache(model)
    a=cache.load('nih_test',expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_I=unit(a['images'].astype(float));u_T=unit(a['texts'].astype(float))
    r_I=unit(u_I.mean(0));r_T=unit(u_T.mean(0));b_I=unit(unit(cache.image_only_noise('uniform').astype(float)).mean(0));b_T=unit(unit(a['text_noise'].astype(float)).mean(0))
    q_I=np.stack([r_I,unit(b_I-(b_I@r_I)*r_I)],1);q_T=np.stack([r_T,unit(b_T-(b_T@r_T)*r_T)],1)
    v_I=u_I-(u_I@q_I)@q_I.T;v_T=u_T-(u_T@q_T)@q_T.T

    original=u_I@u_T.T;residual=unit(v_I)@unit(v_T).T
    rows.append(dict(model=model,original_mean=original.mean(),original_min=original.min(),residual_mean=residual.mean(),residual_min=residual.min()))
save(pd.DataFrame(rows),'3_table1_cosine.csv')
