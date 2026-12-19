"""One Train sweep, with independent geometry and a projected stability side calculation."""
import numpy as np
from scipy.stats import rankdata
from tqdm import tqdm
from common import (PATHS, levels, TRAIN, MIMIC, NIH, COMMON, ONLY, METHODS, VERSION,
                    checked, unit, norm, digest, npz, names)

def project(M,h):
    return np.einsum('di,...ij,dj->...d',h,M,h,optimize=True)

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
    root=cache.root/VERSION/TRAIN
    key=digest(h)+digest(sampler.indices)+digest(sampler.indptr)+signature
    geometry=root/'geometry.npz'
    trajectories=root/'trajectories.npz'
    if geometry.exists() and trajectories.exists():
        with np.load(geometry) as g,np.load(trajectories) as t:
            if str(g['signature'])==signature and str(t['key'])==key:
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
