import numpy as np

def estimate(embeddings):
    values=np.asarray(embeddings,dtype=np.float64)
    lengths=np.linalg.norm(values,axis=1,keepdims=True)
    if not np.isfinite(values).all() or np.any(lengths<=1e-12): raise ValueError('Invalid noise embeddings')
    mean=(values/lengths).mean(0)
    concentration=np.linalg.norm(mean)
    if concentration<=1e-12: raise ValueError('Undefined noise mean direction')
    return dict(mean=mean,direction=mean/concentration,concentration=concentration,count=len(values))

def uniform(rng, shape, high=1.):
    """Uniform grayscale pixels at the original image resolution."""
    return rng.uniform(0,high,shape).astype(np.float32)

def gaussian(rng,shape,mean=.5,std=1/np.sqrt(12),high=1.):
    """Clipped Gaussian grayscale pixels; pre-clipping variance is 1/12."""
    return np.clip(rng.normal(mean,std,shape),0,1).astype(np.float32)*high

def draw_noise(row, distribution, seed, shape):
    rng = np.random.default_rng(np.random.SeedSequence([seed,int(row)]))
    sample = {'uniform': uniform, 'gaussian': gaussian}[distribution]
    return sample(rng,shape,high=255.)

def uniform_tokens(tokens,special_ids,vocabulary,seed=0,attention_mask=None,rng=None):
    """Replace body IDs uniformly; preserve token positions, special IDs and padding."""
    tokens=np.asarray(tokens);body=~np.isin(tokens,special_ids)
    if attention_mask is not None:body&=np.asarray(attention_mask).astype(bool)
    allowed=np.setdiff1d(np.asarray(vocabulary),special_ids)
    if not len(allowed):raise ValueError('Empty body-token vocabulary')
    random=tokens.copy();random[body]=(rng or np.random.default_rng(seed)).choice(allowed,int(body.sum()))
    return random,body.sum(1)

