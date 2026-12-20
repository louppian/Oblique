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

REFERENCE = dict(gaussian='gaussian',uniform='uniform',salt_and_pepper='salt_and_pepper',
                 contrast_increase='salt_and_pepper',grid_pattern='grid_pattern',downscaling='solid_gray',
                 contrast_decrease='solid_gray',brightness_increase='white',brightness_decrease='black')
DAMAGE_TYPES=tuple(REFERENCE)
SCALES=(1024,768,640,512,480,448,384,320,256,224,192,160,128,96,64,32,16,8,4,2,1)

REFS=list(dict.fromkeys(REFERENCE.values()))
# Keep the matrix and figure order independent of the cache generation order.
PATHS=['gaussian','uniform','salt_and_pepper','grid_pattern','downscaling','contrast_increase','contrast_decrease','brightness_increase','brightness_decrease']

def levels(path):return SCALES if path=='downscaling' else np.arange(21)/20

def intensity_map(kind,level,mean):
    x=np.arange(256,dtype=float)
    if kind=='contrast_increase':
        y=np.where(x==mean,mean,255*(x>mean)) if level==1 else (x-mean)/(1-level)+mean
    elif kind=='contrast_decrease': y=(1-level)*(x-mean)+mean
    elif kind=='brightness_increase': y=x+255*level
    elif kind=='brightness_decrease': y=x-255*level
    else: raise ValueError(kind)
    return np.clip(y,0,255).astype(np.uint8)


def grid_phases(row,seed):
    return np.random.default_rng([seed,int(row),3]).uniform(0,2*np.pi,2)


def draw_noise(row,distribution,seed,shape):
    """Draw once per row in the original 0..255 pixel scale. Salt returns A,B."""
    rng=np.random.default_rng([seed,int(row)])
    if distribution=='uniform': return uniform(rng,shape,255.)
    if distribution=='gaussian': return gaussian(rng,shape,high=255.)
    if distribution=='salt_and_pepper':
        return rng.random(shape,dtype=np.float32),rng.integers(2,size=shape,dtype=np.uint8)*255
    if distribution=='grid_pattern':
        px,py=grid_phases(row,seed)
        x=np.cos(2*np.pi*np.arange(shape[1])/32+px)
        y=np.cos(2*np.pi*np.arange(shape[0])/32+py)
        return 255*(.5+.25*(x+y[:,None]))
    if distribution.startswith(('contrast_','brightness_')): return None
    if distribution=='solid_gray': return np.random.default_rng([seed,int(row),4]).uniform(0,255)
    if distribution=='white': return 255.
    if distribution=='black': return 0.
    raise ValueError(distribution)


def mix_noise(raw,distribution,level,draw):
    if not 0<=level<=1: raise ValueError(level)
    if distribution=='salt_and_pepper':
        a,b=draw
        return np.where(a<level,b,raw)
    if distribution.startswith(('contrast_','brightness_')):
        return intensity_map(distribution,level,raw.mean() if draw is None else draw)[raw]
    if distribution not in ('gaussian','uniform','grid_pattern'): raise ValueError(distribution)
    if np.ndim(draw) and draw.shape!=raw.shape: raise ValueError('Noise and image shapes differ')
    return np.float32(1-level)*raw+np.float32(level)*draw


def uniform_tokens(tokens,special_ids,vocabulary,seed=0,attention_mask=None,rng=None):
    """Replace body IDs uniformly; preserve token positions, special IDs and padding."""
    tokens=np.asarray(tokens);body=~np.isin(tokens,special_ids)
    if attention_mask is not None:body&=np.asarray(attention_mask).astype(bool)
    allowed=np.setdiff1d(np.asarray(vocabulary),special_ids)
    if not len(allowed):raise ValueError('Empty body-token vocabulary')
    random=tokens.copy();random[body]=(rng or np.random.default_rng(seed)).choice(allowed,int(body.sum()))
    return random,body.sum(1)

