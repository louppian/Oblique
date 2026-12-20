"""Shared conventions for the v4.3 analysis. All embedding caches are read-only."""
from importlib import import_module
import json
import numpy as np
import pandas as pd

from dataset import ROOT, MODELS, CLASSES, TRAIN, prompts
from utils.geometry import unit,norm
from utils.noise import PATHS,REFS,REFERENCE,levels
from threadpoolctl import threadpool_limits

threadpool_limits(4)
METHODS=['Clean Margin','Clean Variance','Mean Covariance','Displacement Variance']
MIMIC,NIH=CLASSES
COMMON=[s for s in CLASSES[MIMIC] if s in ['Pleural Effusion' if n=='Effusion' else n for n in CLASSES[NIH]]]
ONLY=[s for s in CLASSES[NIH] if s not in COMMON and s!='Effusion']
assert len(COMMON)==len(ONLY)==7 and 'Emphysema' in ONLY
MAIN=ROOT/'outputs'
KEY=['study','source','target','cohort']
VERSION='v4.3'
embedding=import_module('utils.4_embedding_cache')
EmbeddingCache,checked=embedding.EmbeddingCache,embedding.checked
validation=import_module('utils.5_cache_validation')

def names(target):
    return ['Pleural Effusion' if s=='Effusion' else s for s in CLASSES[target]]

def save_report_inputs(folder):
    settings=dict(models=MODELS,methods=METHODS,paths=PATHS,references=REFERENCE,
                  train=TRAIN,mimic=MIMIC,nih=NIH)
    (folder/'report.json').write_text(json.dumps(settings,indent=2),encoding='utf8')

def save(folder,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/(name+'.csv')
    tmp=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False,na_rep='NA')
    tmp.replace(p)

def normals(cache):
    shared={}
    result={}
    for target in CLASSES:
        np.testing.assert_array_equal(np.load(cache.root/'text'/target/'prompts.npy'),prompts(target))
        t=unit(cache.text(target).astype(float)).reshape(2,len(CLASSES[target])+1,10,-1)
        h=unit((t[0]-t[1]).mean(1)[:-1])
        np.testing.assert_allclose(norm(h),1,atol=1e-10)
        for i,name in enumerate(names(target)):
            if name in shared:np.testing.assert_allclose(h[i],shared[name],atol=.002)
            h[i]=shared.setdefault(name,h[i].copy())
        result[target]=h
    return result
