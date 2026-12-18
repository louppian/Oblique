"""Train-only estimates. No target images or corruption trajectories enter this module."""
from dataset import ROOT, TRAIN, MODELS, CLASSES, prompts, np
import sys, hashlib
from scipy.stats import rankdata
sys.path.insert(0,str(ROOT.parent/'experiments'))
from paper_common import unit,norm,rms,angle,REFERENCE,REFS,levels,EmbeddingCache

METHODS=['Clean Margin','Image Component','Reference Projection','Direct Displacement','Global Plane','Local Plane']
PATHS=['gaussian','uniform','salt_and_pepper','grid_pattern','downscaling','contrast_increase','contrast_decrease','brightness_increase','brightness_decrease']
INDEX=[REFS.index(REFERENCE[p]) for p in PATHS]

def estimate(x,b,h):
    """Return method x reference x finding, and Local scores for all controls."""
    mu=x.mean(0)
    r=unit(mu)
    u=unit(x-mu)
    clean=x@h.T
    first=u@h.T
    image=rms(first)
    refs=b[:7]
    endpoint=refs@h.T
    glob=np.hypot(r@h.T,unit(refs-(refs@r)[:,None]*r)@h.T)
    local=[]
    directions=unit(b-mu)
    dots=u@directions.T
    for v,d in zip(directions,dots.T):
        scale=np.sqrt(np.maximum(0,1-d*d))[:,None]
        second=np.divide(v@h.T-d[:,None]*first,scale,out=np.zeros_like(first),where=scale>1e-12)
        local.append(np.sqrt(image**2+np.mean(second**2,axis=0)))
    repeat=lambda z:np.broadcast_to(z,endpoint.shape)
    return np.stack([repeat(rms(clean)),repeat(image),abs(endpoint),
                     [rms(clean-t) for t in endpoint],glob,local[:7]]),np.array(local)

def location(cache):
    return cache.root/'v4.1'/TRAIN/'estimates.npz'

def load(cache):
    with np.load(location(cache),allow_pickle=False) as f:
        data=dict(f)
    if (str(data['model'])!=cache.model or data['refs'].tolist()!=REFS
            or data['methods'].tolist()!=METHODS):raise ValueError(location(cache))
    for target,names in CLASSES.items():
        if data[target+'_names'].tolist()!=names:raise ValueError(target)
    return data

def fit(cache,model):
    dest=location(cache)
    ids=np.load(cache.root/'image'/TRAIN/'image_ids.npy')
    x=cache.image(TRAIN)
    raw=[cache.image_only_noise(k) for k in REFS]
    digest=hashlib.sha256(repr((METHODS,REFS,CLASSES,model,'4.1')).encode())
    for a in [ids,x,*raw]:
        digest.update(np.ascontiguousarray(a).view(np.uint8))
    bank={}
    for target,names in CLASSES.items():
        words=np.load(cache.root/'text'/target/'prompts.npy')
        if not np.array_equal(words,prompts(target)):raise ValueError(target)
        t=unit(cache.text(target).astype(float)).reshape(2,len(names)+1,10,-1)
        digest.update(t.tobytes())
        bank[target]=unit((t[0]-t[1]).mean(1)[:-1])
    key=digest.hexdigest()
    if dest.exists():
        if load(cache)['signature']!=key:raise ValueError(f'Incompatible Train inputs: {dest}')
        return
    if len(ids)!=len(x) or not np.isfinite(x).all():raise ValueError(TRAIN)
    x=unit(x.astype(float))
    b=unit(np.stack([unit(v.astype(float)).mean(0) for v in raw]))
    rng=np.random.default_rng(np.random.SeedSequence(0,spawn_key=(MODELS.index(model),)))
    directions=np.vstack([b,unit(rng.normal(size=(100,x.shape[1])))])
    # Reuse each shared finding exactly once, even across different text batch sizes.
    unique={}
    indices={}
    for target,names in CLASSES.items():
        indices[target]=[]
        for name,h in zip(names,bank[target]):
            name='Effusion' if name=='Pleural Effusion' else name
            if name in unique and not np.allclose(unique[name],h,atol=.002):raise ValueError(name)
            unique.setdefault(name,h)
            indices[target].append(list(unique).index(name))
    h=np.stack(list(unique.values()))
    scores,local=estimate(x,directions,h)
    if not np.isfinite(scores).all() or np.any(norm(h)<.99):raise ValueError(model)
    mu=x.mean(0)
    r=unit(mu)
    # Local bases are recoverable from clean x, mu and b without duplicating x.
    data=dict(signature=key,mu=mu,directions=directions,methods=METHODS,refs=REFS,
              global_first=r,global_second=unit(b-(b@r)[:,None]*r),model=model,
              train_ids_hash=hashlib.sha256(ids.tobytes()).hexdigest())
    for target,ix in indices.items():
        z=scores[:,:,ix]
        for name,value in dict(names=CLASSES[target],h=h[ix],scores=z,local=local[:,ix],
                               ranks=rankdata(-z,axis=-1)).items():
            data[target+'_'+name]=value
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix('.partial.npz')
    np.savez(tmp,**data)
    tmp.replace(dest)

if __name__=='__main__':
    for model in MODELS:fit(EmbeddingCache(model),model)
