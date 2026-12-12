from . import ROOT
import numpy as np


def uniform_tokens(tokens,special_ids,vocabulary,seed=0,attention_mask=None,rng=None):
    """Replace body IDs uniformly; preserve token positions, special IDs and padding."""
    tokens=np.asarray(tokens);body=~np.isin(tokens,special_ids)
    if attention_mask is not None:body&=np.asarray(attention_mask).astype(bool)
    allowed=np.setdiff1d(np.asarray(vocabulary),special_ids)
    if not len(allowed):raise ValueError('Empty body-token vocabulary')
    random=tokens.copy();random[body]=(rng or np.random.default_rng(seed)).choice(allowed,int(body.sum()))
    return random,body.sum(1)


def encoder_noise(encoder,texts,seed=0):
    tokens=encoder.tokenize(texts)
    random,lengths=uniform_tokens(tokens['input_ids'],encoder.special_ids,encoder.vocabulary,seed,tokens.get('attention_mask'))
    return dict(tokens, input_ids=random),lengths

def nih_paths():
    folder=ROOT/'cache/data/nih';folder.mkdir(parents=True,exist_ok=True)
    return folder/'clip_tokens300.npy',folder/'clip_token_lengths300.npy'

def coco_tokens():
    with np.load(ROOT/'cache/clip/coco/trainval_random_token_noise.npz') as z:
        return z['tokens'],z['lengths']
