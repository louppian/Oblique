"""Shared conventions for the main analysis. All embedding caches are read-only."""
from importlib import import_module
from pathlib import Path
from math import exp
import sys
import json
import pandas as pd
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from dataloader.dataset import MODELS,CLASSES,TRAIN
from utils.geometry import unit
from utils.noise import PATHS,REFS,REFERENCE,levels

METHODS=['Conditional Margin Variance','Conditional Flip Rate','Weighted AUROC Drop']
TRAIN_METHODS=['Train Margin Variance','Train Flip Rate','Train AUROC Drop']
OUTCOMES=['variance','flip','auc_drop']
LABELED='Clean-label AUROC Drop'
# v5 section 4.2. Preserve checkpoint logit_scale precision for both
# distributions. BioViL-T shares the assumed BioViL temperature (tau=0.5).
LOGIT_SCALE={'chexzero':exp(4.375216007232666),'biovil':2.,'biovil-t':2.,
             'cxr-clip-r50':exp(3.155982732772827),'cxr-clip-swint':exp(3.184577703475952)}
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
    settings=dict(outline='5',models=MODELS,methods=METHODS,train_methods=TRAIN_METHODS,
                  inputs={'1':TRAIN_METHODS,'2':METHODS,'3':[METHODS[0],METHODS[1],LABELED]},
                  diagnostic=dict(cohort='full',method=LABELED,labels='clean_test',outcome='auc_drop'),
                  intermediate_steps=len(levels(PATHS[0]))-2,
                  outcomes=OUTCOMES,logit_scale=LOGIT_SCALE,paths=PATHS,references=REFERENCE,
                  train=TRAIN,mimic=MIMIC,nih=NIH)
    (folder/'report.json').write_text(json.dumps(settings,indent=2),encoding='utf8')

def save(folder,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/(name+'.csv')
    tmp=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False,na_rep='NA')
    tmp.replace(p)

def auc(y,s):
    n=y.sum(0)
    return ((rankdata(s,axis=0)*y).sum(0)-n*(n+1)/2)/(n*(len(s)-n))

def prompt_vectors(cache):
    # Keep the norm of the prompt difference for soft AUROC weights.
    shared={}
    result={}
    for target in CLASSES:
        t=unit(cache.text(target).astype(float)).reshape(2,len(CLASSES[target])+1,10,-1)
        w=(t[0]-t[1]).mean(1)[:-1]
        for i,name in enumerate(names(target)):
            w[i]=shared.setdefault(name,w[i].copy())
        result[target]=w
    return result

def normals(cache):
    return {target:unit(w) for target,w in prompt_vectors(cache).items()}
