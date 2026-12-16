from pathlib import Path
import sys
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT/'code'))
from utils.embedding_cache import load_cache,read_cache
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
from data import nih
threadpool_limits(8)
OUT=Path(__file__).resolve().parents[1]/'outputs_common'/'1_concentration';OUT.mkdir(parents=True,exist_ok=True)
def save(frame,name):frame.to_csv(OUT/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))

rows=[]
for model in ['chexzero','biovil']:
    a=load_cache(ROOT/'cache'/model/'nih_test', ('images','texts','prompts','text_noise','image_ids'), expected={'image_ids':nih.ids(),'prompts':nih.prompts300()})
    rows.append(dict(model=model,**{k:np.linalg.norm(unit(v.astype(float)).mean(0)) for k,v in [('image',a['images']),('image_noise',read_cache(ROOT/'cache'/model/'nih_test/noise/uniform_reference.npy').astype(float)),('text',a['texts']),('text_noise',a['text_noise'])]}))
save(pd.DataFrame(rows),'1_table1_concentration.csv')
