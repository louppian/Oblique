import numpy as np
from . import ROOT,nih


def noise_path(kind,distribution,level):
    previous=ROOT/f'results/analysis/nih_noise_path/{kind}_{level:g}.npy'
    current=ROOT/f'results/analysis/nih_noise_sweep005/{kind}_{distribution}_{level:.2f}.npy'
    return previous if distribution=='uniform' and previous.exists() else current

def load(kind):
    cache=ROOT/'cache'/kind/'nih_test'
    if kind=='biovil':
        images=np.load(cache/'images.npy',mmap_mode='r');image_ids=np.load(cache/'image_ids.npy')
        with np.load(cache/'text.npz') as z:bank=dict(z)
        texts,noise=bank['unit'],bank['noise']
    elif kind=='chexzero':
        with np.load(cache/'embeddings.npz') as z:images,image_ids=z['images'],z['image_ids']
        with np.load(cache/'templates300.npz') as z:bank=dict(z)
        texts,noise=bank['texts'],np.load(cache/'random_token_noise300.npy')
    else:raise ValueError(kind)
    assert np.array_equal(image_ids,nih.ids())
    assert np.array_equal(bank['prompts'],nih.prompts300())
    endpoint=np.load(ROOT/f'results/analysis/nih_noise_path/{kind}_1.npy',mmap_mode='r')
    assert endpoint.shape==images.shape
    return dict(images=images,image_ids=image_ids,texts=texts,text_noise=noise,prompts=bank['prompts'],endpoint=endpoint)
