"""Estimate on MIMIC Train only. Transfer the checksummed files to local analysis."""
import hashlib
import sys
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.stats import rankdata
from tqdm import tqdm

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'main'/'experiments'))
from common import (PATHS,levels,TRAIN,MIMIC,NIH,COMMON,ONLY,METHODS,VERSION,MODELS,CLASSES,
                    EmbeddingCache,checked,validation,names,normals)
from utils.geometry import unit,norm,project
from section56_stability import samples as patient_samples

def directory(cache):
    return cache.root.parent/'train_estimation'/cache.model

def npz(path,**arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**arrays)
    tmp.replace(path)

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()

def estimate(mu,clean,M,h):
    v=project(clean,h)
    s=project(M,h)
    fixed=lambda a:np.broadcast_to(a,s.shape)
    return np.stack([fixed(np.sqrt(np.maximum(v+(h@mu)**2,0))),fixed(v),fixed(s.mean(0)),s])

def stage(x,raw,h,sampler):
    # Uncentered second moments; reduce all blocks before subtracting the global means.
    n,p=x.shape
    zz=np.zeros((p,p))
    zx=np.zeros_like(zz)
    dd=np.zeros_like(zz)
    total=np.zeros(p)
    dm=np.empty((n,len(h)))
    for i in range(0,n,4096):
        sl=slice(i,i+4096)
        z=checked(raw[sl])
        delta=z-x[sl]
        total+=z.sum(0)
        zz+=z.T@z
        zx+=z.T@x[sl]
        dd+=delta.T@delta
        dm[sl]=delta@h.T
    mu=total/n
    origin=x.mean(0)
    c=zz/n-np.outer(mu,mu)
    cross=zx/n-np.outer(mu,origin)
    v=dd/n-np.outer(mu-origin,mu-origin)
    np.testing.assert_allclose(np.trace(c),1-mu@mu,atol=1e-10)
    np.testing.assert_allclose(project(v,h),dm.var(0),atol=1e-10)
    sample=sampler@(dm**2)-(sampler@dm)**2 if sampler is not None else None
    return mu,c,cross,v,dm.mean(0),dm.var(0),np.mean(dm**2,0),sample

def fit(cache,signature,ids,h,sampler):
    root=directory(cache)
    key=VERSION+digest(h)+digest(sampler.indices)+digest(sampler.indptr)+signature
    geometry=root/'geometry.npz'
    trajectories=root/'trajectories.npz'
    if geometry.exists() and trajectories.exists():
        with np.load(geometry) as g,np.load(trajectories) as t:
            if str(g['signature'])==signature and str(g['version'])==VERSION and str(t['key'])==key:
                return root
    x=checked(cache.image(TRAIN))
    mu=x.mean(0)
    clean=x.T@x/len(x)-np.outer(mu,mu)
    all_paths=[]
    for path in PATHS:
        part=root/'paths'/(path+'.npz')
        if part.exists():
            with np.load(part) as f:
                if str(f['key'])==key:
                    all_paths.append({k:f[k] for k in f.files if k!='key'})
                    continue
        stats=[]
        samples=0
        for k,l in enumerate(tqdm(levels(path)[1:],desc=cache.model+' '+path),1):
            row=stage(x,cache.image_noise(TRAIN,path,l),h,sampler if k<20 else None)
            _,c,cross,v,*_=row
            np.testing.assert_allclose(v,c+clean-cross-cross.T,atol=1e-10)
            if k<20:samples=samples+row[-1]/19
            stats.append(row[:-1])
        values=dict(zip(['center','cov','cross','delta','mean_change','variance','rms2'],
                        map(np.stack,zip(*stats))))
        directions=unit(np.vstack([mu,values['center']]))
        dot=(directions[:-1]*directions[1:]).sum(1)
        tangent=directions[1:]-dot[:,None]*directions[:-1]
        arc=np.where(norm(tangent)>1e-12,np.arccos(dot.clip(-1,1)),0)
        values.update(samples=samples,tangent=unit(tangent),arc=arc,directions=directions,
                      concentration=norm(np.vstack([mu,values['center']])))
        npz(part,key=key,**values)
        all_paths.append(values)
    data={k:np.stack([p[k] for p in all_paths]) for k in all_paths[0]}
    M=data['delta'][:,:19].mean(1)
    np.testing.assert_allclose(M,M.transpose(0,2,1),atol=1e-10)
    if np.linalg.eigvalsh(M).min() < -1e-9:raise ValueError('Indefinite path covariance')
    npz(trajectories,key=key,**data)
    npz(geometry,version=VERSION,signature=signature,train_ids_hash=digest(ids),model=cache.model,
        paths=PATHS,mu=mu,clean_cov=clean,path_cov=M,mean_cov=M.mean(0))
    return root

def freeze(root,bank):
    # Only the frozen matrices and a text bank enter the prediction.
    with np.load(root/'geometry.npz') as f:
        np.testing.assert_array_equal(f['paths'],PATHS)
        args=f['mu'],f['clean_cov'],f['path_cov']
        scores={}
        for target,h in bank.items():
            v=estimate(*args,h)
            npz(root/'scores'/(target+'.npz'),names=names(target),methods=METHODS,paths=PATHS,
                h=h,scores=v,ranks=rankdata(-v,axis=-1),signature=f['signature'],text_hash=digest(h))
            scores[target]=v
        def subset(t,items):return scores[t][:,:,[names(t).index(i) for i in items]]
        np.testing.assert_allclose(subset(MIMIC,COMMON),subset(NIH,COMMON),atol=1e-10)
        new=bank[NIH][[names(NIH).index(i) for i in ONLY]]
        np.testing.assert_allclose(estimate(*args,new),subset(NIH,ONLY),atol=1e-10)
    return scores

def files(root):
    # paths/ holds resumable intermediates. Only these final files need to travel.
    return [root/'geometry.npz',root/'trajectories.npz',root/'sampling.npz',
            *(root/'scores'/f'{target}.npz' for target in CLASSES)]

def directions(bank):
    return np.vstack([bank[MIMIC],bank[NIH][[names(NIH).index(n) for n in ONLY]]])

def load(cache,signature=None):
    """Read only frozen estimates. No Train images, labels or embeddings are needed."""
    root=directory(cache)
    validation.checksums(root,files(root),root/'SHA256SUMS.txt')
    with np.load(root/'geometry.npz') as g:
        np.testing.assert_array_equal(g['paths'],PATHS)
        if str(g['model'])!=cache.model or str(g['version'])!=VERSION:
            raise ValueError(f'Wrong model or version: {root}')
        if signature is not None and str(g['signature'])!=signature:
            raise ValueError(f'Train cache changed: {root}')
        signature=str(g['signature'])
        ids_hash=str(g['train_ids_hash'])
    with np.load(root/'sampling.npz') as meta:
        tag=list(zip(meta['sizes'].tolist(),meta['trials'].tolist()))
        patient=meta['patients']
        count=int(meta['count'])
        times=meta['times']
        if count!=validation.SIZES[TRAIN] or tag[-1]!=('all_images',0):
            raise ValueError(f'Invalid Train sample metadata: {root}')
    bank,scores={},{}
    for target in CLASSES:
        with np.load(root/'scores'/f'{target}.npz') as f:
            for name,value in [('paths',PATHS),('methods',METHODS),('names',names(target))]:
                np.testing.assert_array_equal(f[name],value)
            h=f['h']
            if str(f['signature'])!=signature or str(f['text_hash'])!=digest(h):
                raise ValueError(f'Incompatible Train or text cache: {cache.model} {target}')
            np.testing.assert_allclose(norm(h),1,atol=1e-10)
            bank[target]=h
            scores[target]=f['scores']
    return bank,scores,tag,patient,count,ids_hash,times

def main(models=MODELS):
    base={}
    sampler=None
    for model in models:
        cache=EmbeddingCache(model)
        print('Checking',model,TRAIN,flush=True)
        signature=validation.check_cache(cache,TRAIN,base)
        ids,patient,_=base[TRAIN]
        root=directory(cache)
        manifest=root/'SHA256SUMS.txt'
        if manifest.exists():
            load(cache,signature)
            print(model,'verified existing estimates',flush=True)
            continue
        bank=normals(cache)
        if sampler is None:
            tag,sampler=patient_samples(patient)
        start=perf_counter()
        root=fit(cache,signature,ids,directions(bank),sampler)
        fit_seconds=perf_counter()-start
        start=perf_counter()
        scores=freeze(root,bank)
        times=[fit_seconds,perf_counter()-start]
        with np.load(root/'trajectories.npz') as t:
            last=t['samples'][:,-1]
            items=list(dict.fromkeys(names(MIMIC)+names(NIH)))
            for target in CLASSES:
                np.testing.assert_allclose(last[:,[items.index(n) for n in names(target)]],
                                           scores[target][-1],atol=1e-10)
        sizes,trials=zip(*tag)
        npz(root/'sampling.npz',sizes=sizes,trials=trials,patients=np.unique(patient),count=len(ids),times=times)
        validation.checksums(root,files(root),manifest,create=True)
        print(model,'saved',root,flush=True)

if __name__=='__main__':
    main()
