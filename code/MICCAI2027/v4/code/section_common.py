# Shared cache traversal and CSV I/O for Results 5.1–5.7.
from dataset import ROOT, MODELS as models, CLASSES, TRAIN
from geometry import load, METHODS, PATHS as paths, unit, REFERENCE, REFS, levels, EmbeddingCache
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

def save(dataset,name,rows):
    folder=ROOT/'results'/dataset
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)

def evaluate(scores,y):
    ok=np.isfinite(y)
    scores,y=scores[ok],y[ok]
    if len(y)<3:return np.nan,np.nan,np.nan
    r,p=spearmanr(scores,y)
    hit=len(set(np.argsort(-scores)[:3]) & set(np.argsort(-y)[:3]))
    return r,p,hit/3

def banks(dataset):
    train=dataset==TRAIN
    target='mimic_test' if train else dataset
    ids=None
    for model in models:
        print(model,flush=True)
        cache=EmbeddingCache(model)
        frozen=load(cache)
        image=cache.root/'image'/dataset
        current=np.load(image/'image_ids.npy')
        if train:
            import hashlib
            if hashlib.sha256(current.tobytes()).hexdigest()!=frozen['train_ids_hash']:raise ValueError(model)
        if ids is None:ids=current
        if not np.array_equal(current,ids):raise ValueError(dataset)
        x=unit(cache.image(dataset).astype(float))
        w=frozen[target+'_h']
        b=frozen['directions'][:7]
        if len(ids)!=len(x):raise ValueError(dataset)
        yield model,cache,frozen,x,w,b

def stages(cache,dataset,path,x):
    for k,level in enumerate(levels(path)):
        z=x if not k else unit(cache.image_noise(dataset,path,level).astype(float))
        if z.shape!=x.shape:raise ValueError((model,path,k,z.shape))
        yield k,level,z

def summary(dataset,rows):
    steps=pd.concat(rows,ignore_index=True)
    save(dataset,'steps',steps)
    observed=steps.query('0<k<20').groupby(['model','path','item'],as_index=False).mean(numeric_only=True)
    save(dataset,'observed',observed)
    return steps,observed

def conditions(dataset,observed):
    names=CLASSES[dataset]
    for model in models:
        frozen=load(EmbeddingCache(model))
        for path in paths:
            j=REFS.index(REFERENCE[path])
            obs=observed[(observed.model==model)&(observed.path==path)].set_index('item').loc[names]
            scores=dict(zip(METHODS,frozen[dataset+'_scores'][:,j]))
            yield dict(model=model,path=path),j,frozen,scores,obs
