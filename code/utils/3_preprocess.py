"""Shared image decoding and pixel transforms for PNG files and Parquet image rows."""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from utils.noise import draw_noise, intensity_map, mix_noise

SOLID={'downscaling','contrast_decrease','brightness_increase','brightness_decrease'}


def read_batch(files,mode=None):
    batch=[]
    for file in files:
        source=file.open_image() if hasattr(file,'open_image') else Image.open(file)
        with source as im:
            batch.append(np.asarray(im.convert(mode or ('L' if im.mode=='L' else 'RGB'))))
    return batch


def resize(im,side):
    if side is None or im.size==(side,side):return im
    return im.resize((side,side),Image.Resampling.LANCZOS)


def variants(raw,row,kind,levels,seed=1,eps=None):
    """Share one draw per image and path across levels, models and input sizes."""
    base=Image.fromarray(raw.astype(np.uint8,copy=False))
    lut=kind.startswith(('contrast_','brightness_')) and raw.ndim==2
    if lut and eps is None:eps=raw.mean() if kind.startswith('contrast_') else 0
    for level in levels:
        if not level:yield base
        elif kind=='downscaling':yield resize(base,int(level))
        elif lut:yield base.point(intensity_map(kind,level,eps).tolist())
        else:
            if eps is None:eps=draw_noise(row,kind,seed,raw.shape)
            yield Image.fromarray(mix_noise(raw,kind,float(level),eps).astype(np.uint8,copy=False))


def pixels(raw,row,model,distribution='uniform',level=0,scale=None,seed=1,eps=None):
    from models.image_encoder import SIZES,canonical
    im=next(variants(raw,row,distribution,[level],seed,eps))
    if distribution!='downscaling' or not level:im=resize(im,scale)
    return np.asarray(resize(im,SIZES[canonical(model)]))


def transform(raw,row,kind,targets):
    """Fill preallocated grayscale views, with a single value for solid endpoints."""
    for level,im in zip(targets,variants(raw,row,kind,targets)):
        if level==1 and kind in SOLID:
            value=im.getpixel((0,0))
            for dest in targets[level].values():dest[:]=value
        else:
            for side,dest in targets[level].items():dest[:]=np.asarray(resize(im,side))


def inputs(raw,start,model,distribution='uniform',level=0,scale=None,seed=1,maps=None,device='cuda'):
    import torch
    batch=[pixels(im,start+j,model,distribution,level,scale,seed,None if maps is None else maps[j])
           for j,im in enumerate(raw)]
    if any(im.ndim==3 for im in batch):
        batch=[im if im.ndim==3 else np.repeat(im[...,None],3,axis=2) for im in batch]
    x=torch.as_tensor(np.stack(batch),device=device).float().div_(255)
    return x.unsqueeze(1).expand(-1,3,-1,-1) if x.ndim==3 else x.permute(0,3,1,2)
