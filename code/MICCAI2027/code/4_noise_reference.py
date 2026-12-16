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
OUT=Path(__file__).resolve().parents[1]/'outputs_common'/'4_noise_reference';OUT.mkdir(parents=True,exist_ok=True)
def save(frame,name):frame.to_csv(OUT/name,index=False,float_format='%.4f')
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))

rows=[];angles=[]
for model in ['chexzero','biovil']:
    a=load_cache(ROOT/'cache'/model/'nih_test', ('images','texts','prompts','text_noise','image_ids'), expected={'image_ids':nih.ids(),'prompts':nih.prompts300()});u_T=unit(a['texts'].astype(float));b=unit(unit(read_cache(ROOT/'cache'/model/'nih_test/noise/uniform_reference.npy').astype(float)).mean(0));reference=b@u_T.T
    for distribution in ['uniform','gaussian']:
        endpoint=unit(read_cache(ROOT/'cache'/model/'nih_test/noise'/f'{distribution}_1.00.npy').astype(float));scores=endpoint.mean(0)@u_T.T
        rank=np.empty(300,int);rank[np.argsort(-reference,kind='stable')]=np.arange(1,301)
        for k,j in enumerate(np.argsort(-scores,kind='stable')[:3]):rows.append(dict(model=model,distribution=distribution,endpoint_rank=k+1,prompt=str(a['prompts'][j]),reference_rank=rank[j],reference_cosine=reference[j],endpoint_mean_cosine=scores[j]))
        angles.append(dict(model=model,distribution=distribution,reference_to_endpoint_deg=angle(b@unit(endpoint.mean(0)))))
save(pd.DataFrame(rows),'4_table1_top3_reference.csv');save(pd.DataFrame(angles),'4_table2_reference_angles.csv')
