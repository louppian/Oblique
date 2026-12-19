"""Shared conventions for the v4.3 analysis. All embedding caches are read-only."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import pandas as pd

sys.path.insert(1,str(Path(__file__).resolve().parents[1]))
from dataset import ROOT, MODELS, CLASSES, TRAIN, prompts, nih
from geometry import PATHS, REFS, REFERENCE, levels, EmbeddingCache, unit, norm

sys.path.insert(0,str(Path(__file__).resolve().parent))
METHODS=['Clean Margin','Clean Variance','Mean Covariance','Displacement Variance']
MIMIC,NIH=CLASSES
COMMON=[s for s in CLASSES[MIMIC] if s in ['Pleural Effusion' if n=='Effusion' else n for n in CLASSES[NIH]]]
ONLY=[s for s in CLASSES[NIH] if s not in COMMON and s!='Effusion']
assert len(COMMON)==len(ONLY)==7 and 'Emphysema' in ONLY
BASE=ROOT/'results_v43'
MAIN=BASE/'main'
PILOT=BASE/'pilot'/'nih_test_to_mimic_test'
KEY=['study','source','target','cohort']
VERSION='v4.3'
SIZES={TRAIN:237972,MIMIC:3403,NIH:25596}

def names(target):
    return ['Pleural Effusion' if s=='Effusion' else s for s in CLASSES[target]]

def save(folder,name,rows):
    folder.mkdir(exist_ok=True,parents=True)
    p=folder/(name+'.csv')
    tmp=p.with_suffix('.tmp')
    pd.DataFrame(rows).to_csv(tmp,index=False,na_rep='NA')
    tmp.replace(p)

def npz(path,**arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays)
    tmp.replace(path)

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def checked(raw):
    x=raw.astype(np.float64)
    if not np.all(np.abs(norm(x)-1)<1e-3):
        raise ValueError('Incomplete or invalid embeddings')
    return unit(x)

def inputs(cache,dataset):
    folder=cache.root/'image'/dataset
    ids=np.load(folder/'image_ids.npy')
    labels=np.load(folder/'labels.npy')
    n=SIZES[dataset]
    if len(ids)!=n or len(np.unique(ids))!=n or labels.shape!=(n,len(CLASSES.get(dataset,CLASSES[MIMIC]))+1):
        raise ValueError(folder)
    if not np.isin(labels,[0,1]).all():raise ValueError(folder)
    if dataset==NIH:
        patient=np.array([int(i.split('_')[0]) for i in ids])
        if (nih.ROOT/'data/NIH/Data_Entry_2017.csv').exists():
            np.testing.assert_array_equal(ids,nih.ids())
            np.testing.assert_array_equal(patient,nih.metadata().loc[ids,'Patient ID'].values)
            np.testing.assert_array_equal(labels,nih.labels(ids))
    else:
        patient=np.load(folder/'patient_ids.npy')
        if len(patient)!=n or int(labels.sum())!={TRAIN:442664,MIMIC:7459}[dataset]:
            raise ValueError(folder)
    if len(patient)!=len(ids) or pd.isna(patient).any():raise ValueError(folder)
    return ids,patient,labels

def validate(cache,dataset,base):
    fields=inputs(cache,dataset)
    if dataset not in base:base[dataset]=fields
    for x,y in zip(fields,base[dataset]):np.testing.assert_array_equal(x,y)
    clean=cache.image(dataset)
    if clean.ndim!=2 or clean.shape[0]!=len(fields[0]):raise ValueError(dataset)
    signature=hashlib.sha256((VERSION+cache.model+dataset+digest(fields[0])+digest(fields[1])).encode())
    def register(a):
        if a.shape!=clean.shape or a.dtype!=np.float32:raise ValueError(a.filename)
        f=Path(a.filename)
        signature.update(repr((f.name,f.stat().st_mtime_ns,a.shape)).encode())
    register(clean)
    for path in PATHS:
        signature.update(path.encode())
        for level in levels(path)[1:]:
            register(cache.image_noise(dataset,path,level))
    return signature.hexdigest()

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
