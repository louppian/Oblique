import numpy as np
from PIL import Image
from .noise import draw_noise, mix_noise
from models.image_encoder import SIZES, canonical


def read_batch(files, mode=None):
    batch = []
    for file in files:
        source = file.open_image() if hasattr(file, 'open_image') else Image.open(file)
        with source as im:
            batch.append(np.asarray(im.convert(mode or ('L' if im.mode=='L' else 'RGB'))))
    return batch

def pixels(raw, row, model, distribution='uniform', level=0, scale=None, seed=1, eps=None):
    if distribution=='downscaling':
        scale=int(level) if level else scale
    elif level:
        level = float(level)
        if eps is None:
            eps = draw_noise(row,distribution,seed,raw.shape)
        raw = mix_noise(raw,distribution,level,eps)
    im = Image.fromarray(raw.astype(np.uint8, copy=False))
    for side in (scale, SIZES[canonical(model)]):
        if side is not None and im.size != (side, side):
            im = im.resize((side, side), Image.Resampling.LANCZOS)
    return np.asarray(im)

def inputs(raw, start, model, distribution='uniform', level=0, scale=None, seed=1, maps=None, device='cuda'):
    batch = [pixels(im,start+j,model,distribution,level,scale,seed,None if maps is None else maps[j])
             for j,im in enumerate(raw)]
    import torch
    if any(im.ndim==3 for im in batch):
        batch = [im if im.ndim==3 else np.repeat(im[...,None],3,axis=2) for im in batch]
    x = torch.as_tensor(np.stack(batch), device=device).float().div_(255)
    return x.unsqueeze(1).expand(-1,3,-1,-1) if x.ndim==3 else x.permute(0,3,1,2)
