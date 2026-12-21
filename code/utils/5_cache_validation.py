"""SHA-256 baselines for the five models and three splits. Verification is read-only."""
from hashlib import sha256
from importlib import import_module
from pathlib import Path
import re
import sys
import numpy as np

if __package__ in (None, ''):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tqdm import tqdm
from utils.noise import PATHS,REFS,levels

embedding=import_module('utils.4_embedding_cache')
MODELS,TRAIN=embedding.MODELS,embedding.TRAIN
MIMIC,NIH=embedding.TESTS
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

def manifest_path(cache,dataset):
    return cache.root/f'SHA256SUMS_{dataset}.txt'


def estimate_files(cache):
    root=cache.root.parent/'train_estimation'/cache.model
    return {f'../train_estimation/{cache.model}/{name}':root/name
            for name in ('geometry.npz','trajectories.npz')}


def read_manifest(cache,dataset):
    path=manifest_path(cache,dataset)
    entries={}
    for line in path.read_text(encoding='ascii').splitlines():
        value,sep,key=line.partition('  ')
        if not sep or not key or key in entries or not re.fullmatch('[0-9a-f]{64}',value):
            raise ValueError(f'Malformed SHA256 entry in {path}: {line}')
        entries[key]=value
    if not entries:raise ValueError(f'Empty manifest: {path}')
    if dataset==TRAIN:
        # Earlier Train lists included both Test text banks. Keep the original image digests.
        entries={k:v for k,v in entries.items() if not k.startswith(('text/mimic_test/','text/nih_test/'))}
        results=set(estimate_files(cache))
        if entries.keys() & results and not results<=entries.keys():
            raise ValueError(f'Incomplete estimate checksums: {path}')
    return entries


def manifest_bytes(entries):
    return ''.join(f'{entries[k]}  {k}\n' for k in sorted(entries)).encode('ascii')


def save_manifest(path,entries,replace=False):
    from tempfile import TemporaryDirectory
    import os
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp=Path(folder)/path.name
        tmp.write_bytes(manifest_bytes(entries))
        if replace:tmp.replace(path)
        elif os.name=='nt':tmp.rename(path)  # Windows rename fails if the destination exists.
        else:os.link(tmp,path)


def verify(files,entries):
    # Open only paths derived from the expected layout, including the two sibling NPZs.
    for key,path in tqdm(files.items(),desc='SHA256',unit='file',disable=len(files)<10):
        if key not in entries or checksum(path)!=entries[key]:
            raise ValueError(f'SHA256 mismatch or missing entry: {path}')


def train_manifest(cache,*,prepare=False):
    """Initialize or verify Train inputs for step 6. Portable loading only reads the list."""
    folder=cache.root/'image'/TRAIN
    images={p for _,p,_,_ in embedding.mimic_files([cache],TRAIN)}
    paths=images | {folder/'image_ids.npy',folder/'patient_ids.npy'}
    files={p.relative_to(cache.root).as_posix():p for p in paths}
    if prepare and not manifest_path(cache,TRAIN).exists():
        from models.image_encoder import DIMS,canonical
        shape=(SIZES[TRAIN],DIMS[canonical(cache.model)])
        for p in images:embedding.check_array(p,shape)
        entries=create_manifest(cache,TRAIN,images)
    else:
        entries=read_manifest(cache,TRAIN)
        missing=files.keys()-entries.keys()
        if missing:raise ValueError(f'Missing Train checksums: {sorted(missing)[:5]}')
        if prepare:verify(files,entries)
    signature=sha256(manifest_bytes({k:entries[k] for k in files})).hexdigest()
    return entries,signature


def register_estimates(cache,entries):
    """Append the two verified outputs without changing the input signature."""
    results=estimate_files(cache)
    hashes={key:checksum(p) for key,p in results.items()}
    if entries.keys() & results.keys() or read_manifest(cache,TRAIN)!=entries:
        raise RuntimeError(f'Train manifest changed: {cache.model}')
    save_manifest(manifest_path(cache,TRAIN),{**entries,**hashes},replace=True)


def image_ids(cache,dataset):
    folder=cache.root/'image'/dataset
    ids=np.load(folder/'image_ids.npy',allow_pickle=False)
    n=SIZES[dataset]
    if ids.shape!=(n,) or len(np.unique(ids))!=n:raise ValueError(folder)
    patient=(np.array([int(i.split('_')[0]) for i in ids]) if dataset==NIH
             else np.load(folder/'patient_ids.npy',allow_pickle=False))
    if patient.shape!=(n,) or not np.issubdtype(patient.dtype,np.integer) or np.any(patient<=0):
        raise ValueError(folder)
    return ids,patient


def inputs(cache,dataset):
    folder=cache.root/'image'/dataset
    ids,patient=image_ids(cache,dataset)
    labels=np.load(folder/'labels.npy',allow_pickle=False)
    if labels.shape!=(len(ids),15 if dataset==NIH else 14) or not np.isin(labels,[0,1]).all():
        raise ValueError(folder)
    if dataset==NIH:
        from dataloader import nih
        if (nih.ROOT/'data/NIH/Data_Entry_2017.csv').exists():
            np.testing.assert_array_equal(ids,nih.ids())
            np.testing.assert_array_equal(patient,nih.metadata().loc[ids,'Patient ID'].values)
            np.testing.assert_array_equal(labels,nih.labels(ids))
    elif int(labels.sum())!={TRAIN:442664,MIMIC:7459}[dataset]:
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
    if dataset!=TRAIN:
        prompt=embedding.prompts(dataset)
        np.testing.assert_array_equal(np.load(cache.root/'text'/dataset/'prompts.npy'),prompt)
        register(cache.text(dataset),len(prompt))
        if dataset==NIH and (cache.root/'text_only_noise'/NIH/'embeddings.npy').exists():
            register(cache.text_only_noise(NIH),len(prompt))
    return arrays

def manifest_files(cache,dataset,arrays):
    root=cache.root
    folders=[root/'image'/dataset,root/'image_noise'/dataset,root/'image_only_noise']
    if dataset!=TRAIN:folders.append(root/'text'/dataset)
    if dataset==NIH:
        folders.append(root/'text_only_noise'/NIH)
    files={p for folder in folders for p in folder.rglob('*') if p.suffix in ('.npy','.npz','.json') and p.is_file()}
    for p in files:
        if '.partial.' in p.name or (p.suffix=='.npy' and 'image_noise' in p.parts and p not in arrays):
            raise ValueError(f'Unfinished or unexpected cache: {p}')
    if not arrays.issubset(files):
        raise ValueError(f'Missing embeddings: {arrays-files}')
    return files

def create_manifest(cache,dataset,arrays):
    files=sorted(manifest_files(cache,dataset,arrays))
    entries={p.relative_to(cache.root).as_posix():checksum(p,p in arrays)
             for p in tqdm(files,desc=f'{cache.model} {dataset} SHA256',unit='file')}
    save_manifest(manifest_path(cache,dataset),entries)
    return entries


def check_cache(cache,dataset,base,*,create=False):
    arrays=validate(cache,dataset,base)
    path=manifest_path(cache,dataset)
    if create and not path.exists():
        entries=create_manifest(cache,dataset,arrays)
    else:
        entries=read_manifest(cache,dataset)
        files={p.relative_to(cache.root).as_posix():p for p in manifest_files(cache,dataset,arrays)}
        if dataset==TRAIN:
            results=estimate_files(cache)
            if results.keys()<=entries.keys():files.update(results)
        diff=files.keys()^entries.keys()
        if diff:raise ValueError(f'{path}: missing or unexpected files: {sorted(diff)[:5]}')
        verify(files,entries)
    return sha256(manifest_bytes(entries)).hexdigest()


def main(datasets=tuple(SIZES),models=MODELS):
    base={}
    for model in models:
        for dataset in datasets:
            digest=check_cache(embedding.EmbeddingCache(model),dataset,base)
            print(model,dataset,'SHA256 OK',digest,flush=True)
    if TRAIN in base and MIMIC in base and np.intersect1d(base[TRAIN][1],base[MIMIC][1]).size:
        raise ValueError('Train/Test patient overlap')


if __name__=='__main__':
    main()
