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
    a=cache.load('nih_test',expected={'image_ids':nih.ids(),'prompts':nih.prompts300()})
    rows.append(dict(model=model,**{k:np.linalg.norm(unit(v.astype(float)).mean(0)) for k,v in [('image',a['images']),('image_noise',cache.image_only_noise('uniform').astype(float)),('text',a['texts']),('text_noise',a['text_noise'])]}))
save(pd.DataFrame(rows),'1_table1_concentration.csv')
