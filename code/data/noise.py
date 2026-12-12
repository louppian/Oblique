import numpy as np

def channels(dataset):
    name=dataset.lower()
    if name.startswith(('nih','mimic','chexpert','padchest','openi','xray','x-ray')):return 1
    if name.startswith(('coco','cifar','imagenet','aokvqa','natural')):return 3
    raise ValueError(f'Unknown noise domain: {dataset}')

def uniform(rng, shape, dataset, high=1.):
    """H,W or N,H,W -> independent input channels; X-ray retains one channel."""
    return rng.uniform(0,high,(*shape,channels(dataset))).astype(np.float32)

def native_xray(shape, index, seed=0):
    return uniform(np.random.default_rng(np.random.SeedSequence([seed,int(index),2026])),shape,'nih',255.)[...,0]

def rgb(pixels):
    return np.repeat(pixels,3,axis=-1) if pixels.shape[-1]==1 else pixels


def gaussian(rng,shape,dataset,mean=.5,std=1/np.sqrt(12),high=1.):
    """Explicit comparison distribution; uniform remains the reference noise."""
    return np.clip(rng.normal(mean,std,(*shape,channels(dataset))),0,1).astype(np.float32)*high
