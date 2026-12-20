from pathlib import Path
import sys,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from importlib import import_module
EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache
from utils.noise import REFERENCE,REFS,SCALES,levels
from utils.geometry import norm,unit,angle,rms,basis,components,movement
from dataloader import nih
threadpool_limits(4)

ROOT=Path(__file__).resolve().parents[1]/'outputs'
NAMES=nih.NIH_CLASSES+['No Finding']
MODELS=('chexzero','biovil','cxr-clip-r50','cxr-clip-swint','biovil-t')
GROUPS=["01_robustness","02_distributions","03_modality_gap","04_trajectories","05_preference","06_margin_stability","07_decisions"]

def save(group,name,rows):
    folder=ROOT/GROUPS[group-1]
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(folder/(name+'.csv'),index=False)

def load(model):
    cache=EmbeddingCache(model)
    bank=cache.load('nih_test',{'image_ids':nih.ids(),'prompts':nih.prompts300()})
    x,t=map(lambda a:unit(a.astype(float)),(bank['images'],bank['texts']))
    w=(t[:150]-t[150:]).reshape(15,10,-1).mean(1)
    means=np.array([unit(cache.image_only_noise(k).astype(float)).mean(0) for k in REFS])
    return cache,x,t,w,means,unit(unit(bank['text_noise'].astype(float)).mean(0))

def project(x,r,b):
    g=r@b
    beta=(x@b-g*(x@r))/(1-g*g)
    alpha=x@r-g*beta
    return alpha,beta,norm(x-alpha[:,None]*r-beta[:,None]*b)


def sweep(cache,model,path):
    for k,level in enumerate(levels(path)):
        u=unit(cache.image_noise('nih_test',path,level).astype(float))
        row=dict(model=model,path=path,k=k,level=level,reference=REFERENCE[path])
        if path=='contrast_increase':row['alpha_gain']=1/(1-level) if level<1 else np.inf
        yield row,u
