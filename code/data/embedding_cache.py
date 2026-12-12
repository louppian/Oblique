"""Shared batch extraction and cache creation; called explicitly by experiment entry points."""
from pathlib import Path
from itertools import islice
import os,tempfile
import numpy as np
from .cache import save_arrays


def batches(items,size):
    iterator=iter(items)
    while batch:=list(islice(iterator,size)):yield batch


def as_array(value,normalize=False):
    if hasattr(value,'detach'):
        value=value.detach()
        if value.is_floating_point():value=value.float()
        if normalize:
            import torch.nn.functional as F
            value=F.normalize(value,dim=-1)
        value=value.cpu().numpy()
    else:
        value=np.asarray(value)
        if normalize:value=value/np.maximum(np.linalg.norm(value,axis=-1,keepdims=True),1e-12)
    if value.dtype.hasobject or not np.isfinite(value).all():raise ValueError('Expected finite numeric embedding batches')
    return value


def collect(items,encode,normalize=False):
    """Encode supplied batches in order. Mapping outputs keep labels/IDs alongside features."""
    parts=[]
    for batch in items:
        result=encode(batch)
        parts.append({k:as_array(v) for k,v in result.items()} if isinstance(result,dict) else as_array(result,normalize))
    if not parts:raise ValueError('Empty embedding input')
    if isinstance(parts[0],dict):return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return np.concatenate(parts)


def get_arrays(path,build):
    """The producer runs only when the requested NPZ is absent."""
    path=Path(path)
    if not path.exists():save_arrays(path,**build())
    with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}


def save_array(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.stem+'_',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:np.save(stream,value,allow_pickle=False)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def open_array(path,shape,dtype=np.float32,resume=False):
    """Shared disk allocation; a caller's progress marker determines resume."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if resume and path.exists():
        result=np.load(path,mmap_mode='r+',allow_pickle=False)
        if result.shape!=tuple(shape) or result.dtype!=np.dtype(dtype):raise ValueError(f'Cache shape/dtype mismatch: {path}')
        return result
    return np.lib.format.open_memmap(path,mode='w+',dtype=dtype,shape=shape)


def write_rows(destination,rows,value,normalize=False):
    values=as_array(value,normalize)
    if destination[rows].shape!=values.shape:raise ValueError('Encoder output rows/shape differ')
    destination[rows]=values


def get_array(path,count,dimension,encode,batch_size=256,normalize=True,order=None):
    """Shared indexed batch extraction, normalized NPY storage and reuse."""
    path=Path(path);shape=(count,dimension)
    if path.exists():
        result=np.load(path,mmap_mode='r',allow_pickle=False)
        if result.shape!=shape:raise ValueError(f'Cache shape mismatch: {path}')
        return result
    indices=np.arange(count) if order is None else np.asarray(order)
    if len(indices)!=count or not np.array_equal(np.sort(indices),np.arange(count)):raise ValueError('Expected a permutation of all input rows')
    temporary=path.with_name(path.stem+'.partial.npy');result=open_array(temporary,shape)
    for start in range(0,count,batch_size):
        rows=indices[start:start+batch_size].tolist();values=as_array(encode(rows),normalize)
        if values.shape!=(len(rows),dimension):raise ValueError('Encoder output shape differs')
        write_rows(result,rows,values)
    result.flush();del result;temporary.replace(path)
    return np.load(path,mmap_mode='r',allow_pickle=False)
