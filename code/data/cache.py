"""Atomic NumPy cache writes shared by all model/dataset producers."""
from pathlib import Path
import json, os, tempfile
import numpy as np


def save_arrays(path, *, compressed=False, **arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    arrays={k:np.asarray(v) for k,v in arrays.items()}
    if any(v.dtype.hasobject for v in arrays.values()):raise TypeError('Cache arrays must be numeric or Unicode')
    fd,tmp=tempfile.mkstemp(prefix=path.stem+'_',suffix='.partial',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:(np.savez_compressed if compressed else np.savez)(stream,**arrays)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)


def save_cache(path,metadata,**arrays):
    save_arrays(path,metadata=np.asarray(json.dumps(metadata,sort_keys=True,ensure_ascii=False)),**arrays)


def load_cache(path):
    with np.load(path,allow_pickle=False) as data:result={k:data[k] for k in data.files}
    if 'metadata' in result:result['metadata']=json.loads(str(result['metadata']))
    return result
