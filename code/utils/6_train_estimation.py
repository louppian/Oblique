"""Estimate MIMIC Train geometry from paired images. Keep two portable NPZs per model."""
import sys
from hashlib import sha256
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np
from threadpoolctl import threadpool_limits
from tqdm import tqdm

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.geometry import trajectory
from utils.noise import PATHS,levels

embedding=import_module('utils.4_embedding_cache')
validation=import_module('utils.5_cache_validation')
TRAIN=embedding.TRAIN
VERSION='v4.3-geometry-1'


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
        z=embedding.checked(raw[sl])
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


def fit(cache,signature,ids,patients,entries):
    root=directory(cache)
    started=perf_counter()
    def read(a,shape):
        path=Path(a.filename)
        key=path.relative_to(cache.root).as_posix()
        if a.shape!=shape or a.dtype!=np.float32 or not a.flags.c_contiguous or a.offset+a.nbytes!=path.stat().st_size:
            raise ValueError(f'Invalid Train embedding: {path}')
        validation.verify({key:path},entries)
        return a

    from models.image_encoder import DIMS,canonical
    shape=(len(ids),DIMS[canonical(cache.model)])
    original=read(cache.image(TRAIN),shape)
    x=embedding.checked(original)
    mu=x.mean(0)
    clean=x.T@x/len(x)-np.outer(mu,mu)
    np.testing.assert_allclose(np.trace(clean),1-mu@mu,atol=1e-10)
    parts=[]
    meta=dict(version=VERSION,model=cache.model,signature=signature,paths=PATHS)
    for kind in PATHS:
        part=root/f'.fit-{signature[:16]}-{kind}.npz'
        if not part.exists():
            rows=[]
            for level in tqdm(levels(kind)[1:],desc=cache.model+' '+kind):
                raw=cache.image_noise(TRAIN,kind,level)
                if raw.filename==original.filename:
                    rows.append((mu,clean,clean,np.zeros_like(clean)))
                else:
                    rows.append(stage(x,read(raw,shape),mu,clean))
            data=dict(zip(('center','cov','cross','delta'),map(np.stack,zip(*rows))))
            data.update(trajectory(np.vstack([mu,data['center']])))
            npz(part,**meta,kind=kind,**data)
        parts.append(part)
    del x
    data={}
    for i,part in enumerate(parts):
        with np.load(part) as saved:
            if str(saved['kind'])!=PATHS[i] or any(not np.array_equal(saved[k],value) for k,value in meta.items()):
                raise ValueError(f'Incompatible checkpoint: {part}')
            for key in ('center','cov','cross','delta','directions','concentration','tangent','arc'):
                values=saved[key]
                if i==0:data[key]=np.empty((len(parts),*values.shape),dtype=np.float64)
                data[key][i]=values
    M=data['delta'][:,:19].mean(1)
    np.testing.assert_allclose(M,M.transpose(0,2,1),atol=1e-10)
    if np.linalg.eigvalsh(M).min() < -1e-9:raise ValueError('Indefinite path covariance')
    npz(root/'trajectories.npz',**meta,**data)
    npz(root/'geometry.npz',**meta,train_ids_hash=sha256(np.ascontiguousarray(ids).view(np.uint8)).hexdigest(),
        count=len(ids),patients=np.unique(patients),fit_seconds=perf_counter()-started,
        mu=mu,clean_cov=clean,path_cov=M,mean_cov=M.mean(0))
    return parts


def load(cache):
    """Verify portable estimates using the model's Train manifest, even without the image cache."""
    entries=validation.read_manifest(cache,TRAIN)
    _,signature=validation.train_inputs(cache,entries)
    results=validation.estimate_files(cache)
    validation.verify(results,entries)
    with np.load(directory(cache)/'geometry.npz') as g,np.load(directory(cache)/'trajectories.npz') as t:
        for f in (g,t):
            if str(f['model'])!=cache.model or str(f['version'])!=VERSION or str(f['signature'])!=signature:
                raise ValueError(f'Incompatible Train estimates: {cache.model}')
            np.testing.assert_array_equal(f['paths'],PATHS)
        if int(g['count'])!=validation.SIZES[TRAIN]:raise ValueError('Unexpected Train size')
        return dict(g),dict(t)


def main(models=embedding.MODELS):
    base=None
    with threadpool_limits(4):
        for model in models:
            cache=embedding.EmbeddingCache(model)
            entries=validation.read_manifest(cache,TRAIN)
            files,signature=validation.train_inputs(cache,entries)
            validation.verify({k:p for k,p in files.items() if p.name in ('image_ids.npy','patient_ids.npy')},entries)
            ids,patients=validation.image_ids(cache,TRAIN)
            if base is None:base=ids,patients
            np.testing.assert_array_equal(ids,base[0])
            np.testing.assert_array_equal(patients,base[1])
            if validation.estimate_files(cache).keys()<=entries.keys():
                load(cache)
                print(model,'verified existing estimates',flush=True)
                continue
            parts=fit(cache,signature,ids,patients,entries)
            validation.register_estimates(cache,entries)
            for part in parts:part.unlink()
            print(model,'saved',directory(cache),flush=True)


if __name__=='__main__':
    main()
