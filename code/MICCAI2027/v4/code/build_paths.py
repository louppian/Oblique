"""Build MIMIC only. Reuse existing embeddings and freeze Train scores before evaluating targets."""
from concurrent.futures import ThreadPoolExecutor
from dataset import mimic_cxr, MODELS, cohort, prompts, np, patients, TRAIN
from utils.noise import REFERENCE, SCALES, draw_noise, mix_noise
from utils.embedding_cache import EmbeddingCache,build_texts

def schedule(cache,dataset,size):
    yield cache.root/'image'/dataset/'embeddings.npy','uniform',0
    for kind in REFERENCE:
        for level in (SCALES[1:] if kind=='downscaling' else np.arange(1,21)/20):
            if kind=='downscaling' and level==size:continue
            name=str(level) if kind=='downscaling' else f'{level:.2f}'
            yield cache.root/'image_noise'/dataset/kind/(name+'.npy'),kind,level

BATCH=64

def transform(raw,row,kind,targets):
    """Generate each noisy image once, then fan out to distinct input sizes."""
    from PIL import Image
    resize=Image.Resampling.LANCZOS
    if kind in ('clean','downscaling'):
        base=Image.fromarray(raw)
    else:
        eps=draw_noise(row,kind,1,raw.shape)
        if eps is None:eps=raw.mean()
    for level,sizes in targets.items():
        if kind=='clean':im=base
        elif kind=='downscaling':im=base.resize((level,level),resize)
        else:im=Image.fromarray(mix_noise(raw,kind,level,eps).astype(np.uint8,copy=False))
        for side,dest in sizes.items():
            dest[:]=np.asarray(im if im.width==side else im.resize((side,side),resize))

def batches(rows,groups):
    import torch
    from utils.preprocess import read_batch
    def decode(row):return read_batch([row],'L')[0]
    with ThreadPoolExecutor(8) as pool:
        for start in range(0,len(rows),BATCH):
            raw=list(pool.map(decode,rows[start:start+BATCH]))
            for kind,levels in groups.items():
                host={k:{side:torch.empty((len(raw),side,side),dtype=torch.uint8,pin_memory=True)
                         for side in sizes} for k,sizes in levels.items()}
                jobs=[]
                for i,im in enumerate(raw):
                    views={k:{side:t[i].numpy() for side,t in sizes.items()} for k,sizes in host.items()}
                    jobs.append(pool.submit(transform,im,start+i,kind,views))
                for job in jobs:job.result()
                yield start,kind,host

def write_batch(start,outputs,events):
    for event in events:event.synchronize()
    for buf,tensor in outputs:
        values=tensor.numpy()
        if not np.isfinite(values).all():raise ValueError(buf.filename)
        buf[start:start+len(values)]=values

def infer(rows,groups,models,dataset):
    import torch
    from models.image_encoder import load_encoder
    nets={m:load_encoder(m) for m in models}
    streams={m:torch.cuda.Stream() for m in models}
    default=torch.cuda.current_stream()
    print(dataset,'CUDA streams:',list(nets),'batch',BATCH,flush=True)
    pending=None
    with torch.inference_mode(),ThreadPoolExecutor(1) as writer:
        for start,kind,host in batches(rows,groups):
            outputs=[]
            for level,sizes in host.items():
                for side,tensor in sizes.items():
                    # One upload for all models of this size. The allocator must
                    # keep the input alive until every consumer has finished.
                    x=tensor.to('cuda',non_blocking=True).float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)
                    for model,buf in groups[kind][level][side].items():
                        stream=streams[model]
                        stream.wait_stream(default)
                        x.record_stream(stream)
                        with torch.cuda.stream(stream):
                            z=nets[model](x)
                            cpu=torch.empty_like(z,device='cpu',pin_memory=True)
                            cpu.copy_(z,non_blocking=True)
                            outputs.append((buf,cpu))
            events=[stream.record_event() for stream in streams.values()]
            if pending is not None:pending.result()
            pending=writer.submit(write_batch,start,outputs,events)
            if kind==next(reversed(groups)):
                print(dataset,'queued',min(start+BATCH,len(rows)),len(rows),flush=True)
        pending.result()

def build(models,dataset,ids,y,rows,patient_ids,clean_only=False):
    from models.image_encoder import canonical,SIZES,DIMS
    groups={}
    files=[]
    for model in models:
        cache=EmbeddingCache(model)
        image=cache.root/'image'/dataset
        image.mkdir(parents=True,exist_ok=True)
        for key,v in [('image_ids',ids),('labels',y),('patient_ids',patient_ids)]:
            path=image/(key+'.npy')
            if path.exists():
                if not np.array_equal(np.load(path),v):raise ValueError(f'Stale metadata: {path}')
            else:np.save(path,v)
        size=SIZES[canonical(model)]
        shape=(len(ids),DIMS[canonical(model)])
        for target,kind,level in schedule(cache,dataset,size):
            if clean_only and level:continue
            if target.exists():
                if np.load(target,mmap_mode='r').shape!=shape:raise ValueError(target)
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_suffix('.partial.npy')
            buf=np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=shape)
            levels=groups.setdefault(kind if level else 'clean',{})
            levels.setdefault(level,{}).setdefault(size,{})[model]=buf
            files.append((model,tmp,target,buf))
    if not files:return
    active=list(dict.fromkeys(m for m,*_ in files))
    infer(rows,groups,active,dataset)
    for _,tmp,target,buf in files:
        buf.flush()
        buf._mmap.close()
        tmp.replace(target)
    print(dataset,'completed',len(files),'files',flush=True)

def prepare(model):
    """Fill missing reference/text inputs, then freeze Train estimates."""
    from geometry import fit,REFS
    cache=EmbeddingCache(model)
    try:
        for k in REFS:cache.image_only_noise(k)
    except FileNotFoundError:
        cache.build_references()
    for target in ('mimic_test','nih_test'):
        text=cache.root/'text'/target
        text.mkdir(parents=True,exist_ok=True)
        if not (text/'prompts.npy').exists():
            if (text/'embeddings.npy').exists():raise ValueError(f'Missing prompt order: {text}')
            np.save(text/'prompts.npy',prompts(target))
        if not (text/'embeddings.npy').exists():build_texts(model,prompts(target),text/'embeddings.npy')
    fit(cache,model)

def complete(model,dataset):
    from models.image_encoder import canonical,SIZES,DIMS
    c=EmbeddingCache(model)
    folder=c.root/'image'/dataset
    if not all((folder/name).exists() for name in ('image_ids.npy','labels.npy')):return False
    ids=np.load(folder/'image_ids.npy')
    shape=(237972 if dataset==TRAIN else 3403,DIMS[canonical(model)])
    if len(ids)!=shape[0] or np.load(folder/'labels.npy',mmap_mode='r').shape!=(len(ids),14):
        raise ValueError(folder)
    for path,_,_ in schedule(c,dataset,SIZES[canonical(model)]):
        if not path.exists():return False
        if np.load(path,mmap_mode='r').shape!=shape:raise ValueError(path)
    return True

def main():
    index=None
    train_ids=None
    for dataset in (TRAIN,'mimic_test'):
        missing=[m for m in MODELS if not complete(m,dataset)]
        if missing:
            if index is None:index=mimic_cxr.index()
            data=cohort(dataset,index)
            pid=patients(data[0])
        if dataset==TRAIN:
            if missing:build(missing,dataset,*data,pid,clean_only=True)
            for model in MODELS:
                folder=EmbeddingCache(model).root/'image'/TRAIN
                current=np.load(folder/'image_ids.npy')
                if train_ids is None:train_ids=current
                elif not np.array_equal(train_ids,current):raise ValueError(f'Train ID mismatch: {model}')
                print(model,'Train estimates',flush=True)
                prepare(model)
        if missing:build(missing,dataset,*data,pid)

if __name__=='__main__':main()
