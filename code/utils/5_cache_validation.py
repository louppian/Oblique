"""SHA-256 baselines for the five models and three splits. Verification is read-only."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from main.experiments.dataset import MODELS,CLASSES,TRAIN,prompts,nih
from utils.noise import PATHS,REFS,levels

MIMIC,NIH=CLASSES
SIZES={TRAIN:237972,MIMIC:3403,NIH:25596}

def checksum(path,embedding=False):
    """Hash the header and the payload once. Check unit rows before trusting a new baseline."""
    before=path.stat()
    digest=sha256()
    with path.open('rb') as f:
        if embedding:
            a=np.load(path,mmap_mode='r',allow_pickle=False)
            if a.dtype!=np.float32 or a.ndim!=2 or not a.flags.c_contiguous or a.offset+a.nbytes!=before.st_size:
                raise ValueError(f'Invalid embedding file: {path}')
            digest.update(f.read(a.offset))
        size=(8<<20) if not embedding else max(1,(8<<20)//a.strides[0])*a.strides[0]
        while chunk:=f.read(size):
            digest.update(chunk)
            if embedding:
                x=np.frombuffer(chunk,dtype=np.float32).reshape(-1,a.shape[1])
                if not np.all(np.abs(np.linalg.norm(x,axis=1)-1)<1e-3):
                    raise ValueError(f'Incomplete or invalid embedding: {path}')
    after=path.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise RuntimeError(f'Changed while hashing: {path}')
    return digest.hexdigest()

def checksums(root,files,manifest,*,create=False,embeddings=()):
    """Verify exactly the expected relative paths. Never rebaseline an existing manifest."""
    keys=sorted(p.relative_to(root).as_posix() for p in files)
    if not keys or len(keys)!=len(set(keys)):
        raise ValueError(f'Invalid file set: {root}')
    expected={}
    if manifest.exists() or not create:
        for line in manifest.read_text(encoding='ascii').splitlines():
            value,key=line.split('  ',1)
            if key in expected or len(value)!=64:
                raise ValueError(f'Malformed SHA256 entry: {line}')
            expected[key]=value
        if set(keys)!=expected.keys():
            diff=sorted(set(keys)^expected.keys())
            raise ValueError(f'{manifest}: missing or unexpected files: {diff[:5]}')
    lines=[]
    for key in keys:
        path=root/key
        value=checksum(path,path in embeddings)
        if expected and value!=expected[key]:
            raise ValueError(f'SHA256 mismatch: {path}')
        lines.append(f'{value}  {key}\n')
    data=''.join(lines).encode('ascii')
    if not expected:
        from tempfile import TemporaryDirectory
        import os
        with TemporaryDirectory(dir=root) as folder:
            tmp=Path(folder)/manifest.name
            tmp.write_bytes(data)
            os.link(tmp,manifest)
    return sha256(data).hexdigest()

def inputs(cache,dataset):
    folder=cache.root/'image'/dataset
    ids=np.load(folder/'image_ids.npy',allow_pickle=False)
    labels=np.load(folder/'labels.npy',allow_pickle=False)
    n=SIZES[dataset]
    if ids.shape!=(n,) or len(np.unique(ids))!=n or labels.shape!=(n,len(CLASSES.get(dataset,CLASSES[MIMIC]))+1):
        raise ValueError(folder)
    if not np.isin(labels,[0,1]).all():
        raise ValueError(folder)
    if dataset==NIH:
        patient=np.array([int(i.split('_')[0]) for i in ids])
        if (nih.ROOT/'data/NIH/Data_Entry_2017.csv').exists():
            np.testing.assert_array_equal(ids,nih.ids())
            np.testing.assert_array_equal(patient,nih.metadata().loc[ids,'Patient ID'].values)
            np.testing.assert_array_equal(labels,nih.labels(ids))
    else:
        patient=np.load(folder/'patient_ids.npy',allow_pickle=False)
        if int(labels.sum())!={TRAIN:442664,MIMIC:7459}[dataset]:
            raise ValueError(folder)
    if patient.shape!=(n,) or not np.issubdtype(patient.dtype,np.integer) or np.any(patient<=0):
        raise ValueError(folder)
    return ids,patient,labels

def validate(cache,dataset,base):
    """Check header sizes, split identity and all nine paths without loading pixel data."""
    from models.image_encoder import DIMS,canonical
    fields=inputs(cache,dataset)
    for x,y in zip(fields,base.setdefault(dataset,fields)):
        np.testing.assert_array_equal(x,y)
    dim=DIMS[canonical(cache.model)]
    arrays=set()
    def register(a,n):
        path=Path(a.filename)
        if a.shape!=(n,dim) or a.dtype!=np.float32 or not a.flags.c_contiguous or a.offset+a.nbytes!=path.stat().st_size:
            raise ValueError(path)
        arrays.add(path)
    n=len(fields[0])
    register(cache.image(dataset),n)
    for kind in PATHS:
        for level in levels(kind)[1:]:
            register(cache.image_noise(dataset,kind,level),n)
    if len(arrays)!=180:
        raise ValueError(f'Expected clean + 179 physical images: {cache.model}/{dataset}')
    for kind in REFS:
        if kind not in ('white','black'):
            register(cache.image_only_noise(kind),1000)
    ref=cache.root/'image_only_noise'
    register(np.load(ref/'solid_gray/all_256.npy',mmap_mode='r'),256)
    for target in CLASSES if dataset==TRAIN else [dataset]:
        text=cache.root/'text'/target
        prompt=prompts(target)
        np.testing.assert_array_equal(np.load(text/'prompts.npy'),prompt)
        register(cache.text(target),len(prompt))
    if dataset==NIH and (cache.root/'text_only_noise'/NIH/'embeddings.npy').exists():
        register(cache.text_only_noise(NIH),len(prompts(NIH)))
    return arrays

def manifest_files(cache,dataset,arrays):
    root=cache.root
    folders=[root/'image'/dataset,root/'image_noise'/dataset,root/'image_only_noise']
    folders.extend(root/'text'/t for t in (CLASSES if dataset==TRAIN else [dataset]))
    if dataset==NIH:
        folders.append(root/'text_only_noise'/NIH)
    files={p for folder in folders for p in folder.rglob('*') if p.suffix in ('.npy','.npz','.json') and p.is_file()}
    for p in files:
        if '.partial.' in p.name or (p.suffix=='.npy' and 'image_noise' in p.parts and p not in arrays):
            raise ValueError(f'Unfinished or unexpected cache: {p}')
    if not arrays.issubset(files):
        raise ValueError(f'Missing embeddings: {arrays-files}')
    return files

def check_cache(cache,dataset,base,*,create=False):
    arrays=validate(cache,dataset,base)
    files=manifest_files(cache,dataset,arrays)
    manifest=cache.root/f'SHA256SUMS_{dataset}.txt'
    return checksums(cache.root,files,manifest,create=create,embeddings=arrays if create else ())

def write_manifest(model,dataset):
    cache=import_module('utils.4_embedding_cache').EmbeddingCache(model)
    return check_cache(cache,dataset,{},create=True)

def main(datasets=tuple(SIZES),models=MODELS):
    EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache
    base={}
    for model in models:
        for dataset in datasets:
            digest=check_cache(EmbeddingCache(model),dataset,base)
            print(model,dataset,'SHA256 OK',digest,flush=True)
    if TRAIN in base and MIMIC in base and np.intersect1d(base[TRAIN][1],base[MIMIC][1]).size:
        raise ValueError('Train/Test patient overlap')

if __name__=='__main__':
    main()
