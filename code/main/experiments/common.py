"""Shared conventions for the main analysis. All embedding caches are read-only."""
from importlib import import_module
from pathlib import Path
import sys
import json
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from dataloader.dataset import MODELS,CLASSES,TRAIN
from utils.geometry import unit
from utils.noise import PATHS,REFS,REFERENCE,levels

METHODS=['Clean Margin','Clean Variance','Mean Covariance','Displacement Variance']
MIMIC,NIH=CLASSES
COMMON=[s for s in CLASSES[MIMIC] if s in ['Pleural Effusion' if n=='Effusion' else n for n in CLASSES[NIH]]]
ONLY=[s for s in CLASSES[NIH] if s not in COMMON and s!='Effusion']
assert len(COMMON)==len(ONLY)==7 and 'Emphysema' in ONLY
MAIN=ROOT/'outputs'
KEY=['study','source','target','cohort']
PAIRS=[('downscaling','contrast_decrease'),('salt_and_pepper','contrast_increase')]
EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache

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
        t=unit(cache.text(target).astype(float)).reshape(2,len(CLASSES[target])+1,10,-1)
        h=unit((t[0]-t[1]).mean(1)[:-1])
        for i,name in enumerate(names(target)):
            h[i]=shared.setdefault(name,h[i].copy())
        result[target]=h
    return result
