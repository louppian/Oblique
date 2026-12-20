from pathlib import Path
import sys,numpy as np,pandas as pd
from threadpoolctl import threadpool_limits
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from importlib import import_module
EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache
from utils.noise import REFERENCE,SCALES
from dataloader import nih
threadpool_limits(4)

ROOT=Path(__file__).resolve().parents[1]/'outputs'/'paper'
NAMES=nih.NIH_CLASSES+['No Finding']
REFS=list(dict.fromkeys(REFERENCE.values()))
TASKS='original references geometry global_gap local_gap global_local trajectories endpoints imageness preference agreement decomposition global_angles local_angles movement robustness correlations crossings ranks plane_comparison'.split()

def target(i,name):
    path=ROOT/f'{i:02d}_{TASKS[i-1]}'/name
    path.parent.mkdir(exist_ok=True,parents=True)
    return path

def write(i,name,rows):
    pd.DataFrame(rows).to_csv(target(i,name+'.csv'),index=False)

def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(norm(x)[...,None],1e-14)
def angle(c):return np.degrees(np.arccos(np.clip(c,-1,1)))
def rms(x):return np.sqrt((x*x).mean(0))

def basis(x,y):
    a=unit(x)
    z=y-(a*y).sum(-1,keepdims=True)*a
    assert norm(z).min()>1e-10
    return a,unit(z)

def load(model):
    cache=EmbeddingCache(model)
    bank=cache.load('nih_test',{'image_ids':nih.ids(),'prompts':nih.prompts300()})
    x,t=map(lambda a:unit(a.astype(float)),(bank['images'],bank['texts']))
    w=(t[:150]-t[150:]).reshape(15,10,-1).mean(1)
    means=np.array([unit(cache.image_only_noise(k).astype(float)).mean(0) for k in REFS])
    return cache,x,t,w,means,unit(unit(bank['text_noise'].astype(float)).mean(0))

def levels(path):return SCALES if path=='downscaling' else np.arange(21)/20

