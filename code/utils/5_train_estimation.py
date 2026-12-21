"""Estimate MIMIC Train geometry from paired images. Keep two portable NPZs per model."""
import sys
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from tqdm import tqdm

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataloader.dataset import MODELS,TRAIN
from utils.geometry import trajectory,unit
from utils.noise import PATHS,levels

embedding=import_module('utils.4_embedding_cache')


def directory(cache):
    return cache.root.parent/'train_estimation'/cache.model


def npz(path,**arrays):
    path.parent.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp=Path(folder)/'data.npz'
        np.savez(tmp,**arrays)
        tmp.replace(path)


def stage(x,raw,origin,clean):
    """Accumulate uncentered second moments, then center across all images."""
    n,p=x.shape
    zz=np.zeros((p,p))
    zx=np.zeros_like(zz)
    dd=np.zeros_like(zz)
    total=np.zeros(p)
    for i in range(0,n,4096):
        sl=slice(i,i+4096)
        z=unit(raw[sl].astype(np.float64))
        delta=z-x[sl]
        total+=z.sum(0)
        zz+=z.T@z
        zx+=z.T@x[sl]
        dd+=delta.T@delta
    mu=total/n
    cov=zz/n-np.outer(mu,mu)
    cross=zx/n-np.outer(mu,origin)
    displacement=dd/n-np.outer(mu-origin,mu-origin)
    np.testing.assert_allclose(np.trace(cov),1-mu@mu,atol=1e-10)
    np.testing.assert_allclose(displacement,cov+clean-cross-cross.T,atol=1e-10)
    return mu,cov,cross,displacement


def fit(cache):
    root=directory(cache)
    started=perf_counter()
    original=cache.image(TRAIN)
    x=unit(original.astype(np.float64))
    mu=x.mean(0)
    clean=x.T@x/len(x)-np.outer(mu,mu)
    np.testing.assert_allclose(np.trace(clean),1-mu@mu,atol=1e-10)
    parts=[]
    meta=dict(model=cache.model,paths=PATHS)
    for kind in PATHS:
        part=root/f'.fit-{kind}.npz'
        if not part.exists():
            rows=[]
            for level in tqdm(levels(kind)[1:],desc=cache.model+' '+kind):
                raw=cache.image_noise(TRAIN,kind,level)
                if raw.filename==original.filename:
                    rows.append((mu,clean,clean,np.zeros_like(clean)))
                else:
                    rows.append(stage(x,raw,mu,clean))
            data=dict(zip(('center','cov','cross','delta'),map(np.stack,zip(*rows))))
            data.update(trajectory(np.vstack([mu,data['center']])))
            npz(part,**data)
        parts.append(part)
    del x
    data={}
    for i,part in enumerate(parts):
        with np.load(part) as saved:
            for key in ('center','cov','cross','delta','directions','concentration','tangent','arc'):
                values=saved[key]
                if i==0:data[key]=np.empty((len(parts),*values.shape),dtype=np.float64)
                data[key][i]=values
    M=data['delta'][:,:19].mean(1)
    np.testing.assert_allclose(M,M.transpose(0,2,1),atol=1e-10)
    if np.linalg.eigvalsh(M).min() < -1e-9:raise ValueError('Indefinite path covariance')
    npz(root/'trajectories.npz',**meta,**data)
    npz(root/'geometry.npz',**meta,count=len(original),patients=np.unique(cache.patients(TRAIN)),
        fit_seconds=perf_counter()-started,mu=mu,clean_cov=clean,path_cov=M,mean_cov=M.mean(0))
    for part in parts:part.unlink()


def load(cache):
    root=directory(cache)
    with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
        return dict(g),dict(t)


def main(models=MODELS):
    for model in models:
        cache=embedding.EmbeddingCache(model)
        root=directory(cache)
        if (root/'geometry.npz').is_file() and (root/'trajectories.npz').is_file():
            print(model,'already saved',root,flush=True)
            continue
        fit(cache)
        print(model,'saved',root,flush=True)


if __name__=='__main__':
    main()
