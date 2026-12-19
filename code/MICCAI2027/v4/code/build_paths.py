"""Build MIMIC only. Reuse existing embeddings and freeze Train scores before evaluating targets."""
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm
from dataset import mimic_cxr, MODELS, cohort, prompts, np, patients, TRAIN
from utils.noise import REFERENCE, SCALES, draw_noise, mix_noise, intensity_map
from utils.embedding_cache import EmbeddingCache,build_texts

def schedule(cache,dataset,size):
    yield cache.root/'image'/dataset/'embeddings.npy','uniform',0
    for kind in REFERENCE:
        for level in (SCALES[1:] if kind=='downscaling' else np.arange(1,21)/20):
            if kind=='downscaling' and level==size:continue
            name=str(level) if kind=='downscaling' else f'{level:.2f}'
            yield cache.root/'image_noise'/dataset/kind/(name+'.npy'),kind,level

BATCH=64
SOLID={'downscaling','contrast_decrease','brightness_increase','brightness_decrease'}
SPLIT={
    'a40':('gaussian','uniform','salt_and_pepper','grid_pattern'),
    'a6000':('downscaling','contrast_increase','contrast_decrease','brightness_increase','brightness_decrease')
}

def valid_rows(x):
    return np.abs(np.einsum('ij,ij->i',x,x)-1)<1e-4

def resume(tmp,shape):
    if not tmp.exists():
        return np.lib.format.open_memmap(tmp,mode='w+',dtype='float32',shape=shape),0
    buf=np.load(tmp,mmap_mode='r',allow_pickle=False)
    if buf.shape!=shape or buf.dtype!=np.float32 or not buf.flags.c_contiguous:
        raise ValueError(f'Incompatible partial: {tmp}')
    buf._mmap.close()
    buf=np.load(tmp,mmap_mode='r+',allow_pickle=False)
    return buf,first_missing(buf)

def first_missing(buf):
    # Old runs allocated the full file up front. Only a contiguous unit-norm prefix counts.
    for i in range(0,len(buf),2048):
        bad=np.flatnonzero(~valid_rows(buf[i:i+2048]))
        if bad.size:return i+int(bad[0])
    return len(buf)

def transform(raw,row,kind,targets):
    """Generate each noisy image once, then fan out to distinct input sizes."""
    from PIL import Image
    resize=Image.Resampling.LANCZOS
    lut=kind.startswith(('contrast_','brightness_'))
    if lut or kind in ('clean','downscaling'):
        base=Image.fromarray(raw)
        if lut:mean=raw.mean() if kind.startswith('contrast_') else 0
    else:
        eps=draw_noise(row,kind,1,raw.shape)
    for level,sizes in targets.items():
        if level==1 and kind in SOLID:
            if kind=='downscaling':value=base.resize((1,1),resize).getpixel((0,0))
            elif kind=='contrast_decrease':value=int(mean)
            else:value=255 if kind=='brightness_increase' else 0
            for dest in sizes.values():dest[:]=value
            continue
        if kind=='clean':im=base
        elif lut:im=base.point(intensity_map(kind,level,mean).tolist())
        elif kind=='downscaling':im=base.resize((level,level),resize)
        else:im=Image.fromarray(mix_noise(raw,kind,level,eps).astype(np.uint8,copy=False))
        for side,dest in sizes.items():
            dest[:]=np.asarray(im if im.width==side else im.resize((side,side),resize))

def batches(rows,groups,first,stop,batch):
    import torch
    from utils.preprocess import read_batch
    def decode(row):return read_batch([row],'L')[0]
    with ThreadPoolExecutor(9) as pool:
        for start in range(first,stop,batch):
            raw=list(pool.map(decode,rows[start:min(start+batch,stop)]))
            for kind,levels in groups.items():
                host={k:{side:torch.empty((len(raw),1,1) if k==1 and kind in SOLID else (len(raw),side,side),dtype=torch.uint8,pin_memory=True)
                         for side in sizes} for k,sizes in levels.items()}
                arrays={k:{side:t.numpy() for side,t in sizes.items()} for k,sizes in host.items()}
                jobs=[]
                for i,im in enumerate(raw):
                    views={k:{side:t[i] for side,t in sizes.items()} for k,sizes in arrays.items()}
                    jobs.append(pool.submit(transform,im,start+i,kind,views))
                for job in jobs:job.result()
                yield start,kind,host

def prefetch(source):
    # Prepare one group ahead while the main thread launches CUDA work.
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(next,source,None)
        while (item:=future.result()) is not None:
            future=pool.submit(next,source,None)
            yield item

def write_batch(start,outputs,events,progress,kind,last):
    for event in events:event.synchronize()
    for buf,tensor in outputs:
        values=tensor.numpy()
        if not valid_rows(values).all():raise ValueError(buf.filename)
        buf[start:start+len(values)]=values
    progress.set_postfix_str(f'{kind} saved through {start+len(values)}',refresh=False)
    if last:progress.update(start+len(values)-progress.n)
    else:progress.refresh()

def gray_table(net,side,batch):
    import torch
    # Match the strides and batch size of ordinary inference.
    values=torch.arange(256,device='cuda',dtype=torch.float32).div_(255)
    gray=values.repeat(2)[:((255+batch)//batch)*batch]
    return torch.cat([net(v[:,None,None].expand(-1,side,side).contiguous()[:,None].expand(-1,3,-1,-1))
                      for v in gray.split(batch)])[:256]

def infer(rows,plans,models,dataset,batch):
    import torch
    from models.image_encoder import load_encoder
    nets={m:load_encoder(m) for m in models}
    streams={m:torch.cuda.Stream() for m in models}
    default=torch.cuda.current_stream()
    print(dataset,'CUDA streams:',list(nets),'batch',batch,flush=True)
    def work():
        starts=sorted(plans)
        for first,stop in zip(starts,starts[1:]+[len(rows)]):
            groups={}
            for kind,level,size,model,buf in (entry for k in starts if k<=first for entry in plans[k]):
                levels=groups.setdefault(kind,{})
                levels.setdefault(level,{}).setdefault(size,{})[model]=buf
            for start,kind,host in batches(rows,groups,first,stop,batch):
                yield start,kind,groups[kind],host,kind==next(reversed(groups))
    phase='clean' if plans[min(plans)][0][0]=='clean' else 'noise'
    label=f'{torch.cuda.get_device_name()} {dataset} {phase} B{batch}'
    pending=None
    tables={}
    # The single writer completes every preceding group before advancing the image count.
    with torch.inference_mode(), tqdm(total=len(rows),initial=min(plans),desc=label,
            unit='img',miniters=1,mininterval=1,bar_format='{l_bar}{bar:20}| {n_fmt}/{total_fmt} '
            '[{elapsed} elapsed, ETA {remaining}, {rate_fmt}]{postfix}') as progress, ThreadPoolExecutor(1) as writer:
        for start,kind,targets,host,last in prefetch(work()):
            outputs=[]
            for level,sizes in host.items():
                for side,tensor in sizes.items():
                    # One upload for all models of this size. The allocator must
                    # keep the input alive until every consumer has finished.
                    solid=level==1 and kind in SOLID and len(tensor)==batch
                    x=tensor.to('cuda',non_blocking=True)
                    if solid:x=x.view(-1).long()
                    else:x=x.expand(-1,side,side).contiguous().float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)
                    for model,buf in targets[level][side].items():
                        stream=streams[model]
                        stream.wait_stream(default)
                        x.record_stream(stream)
                        with torch.cuda.stream(stream):
                            if solid:
                                if model not in tables:tables[model]=gray_table(nets[model],side,batch)
                                z=tables[model].index_select(0,x)
                            else:z=nets[model](x)
                            cpu=torch.empty_like(z,device='cpu',pin_memory=True)
                            cpu.copy_(z,non_blocking=True)
                            outputs.append((buf,cpu))
            events=[stream.record_event() for stream in streams.values()]
            if pending is not None:pending.result()
            pending=writer.submit(write_batch,start,outputs,events,progress,kind,last)
        pending.result()

def build(models,dataset,ids,y,rows,patient_ids,clean_only=False,kinds=None):
    from models.image_encoder import canonical,SIZES,DIMS
    plans={}
    files=[]
    for model in models:
        cache=EmbeddingCache(model)
        image=cache.root/'image'/dataset
        image.mkdir(parents=True,exist_ok=True)
        if not (image/'image_ids.npy').exists() and (any(image.glob('*.partial.npy')) or
                any((cache.root/'image_noise'/dataset).glob('*/*.partial.npy'))):
            raise ValueError(f'Missing original image order: {image}')
        for key,v in [('image_ids',ids),('labels',y),('patient_ids',patient_ids)]:
            path=image/(key+'.npy')
            if path.exists():
                if not np.array_equal(np.load(path),v):raise ValueError(f'Stale metadata: {path}')
            else:np.save(path,v)
        size=SIZES[canonical(model)]
        shape=(len(ids),DIMS[canonical(model)])
        for target,kind,level in schedule(cache,dataset,size):
            if clean_only and level:continue
            if kinds is not None and (not level or kind not in kinds):continue
            if target.exists():
                if np.load(target,mmap_mode='r').shape!=shape:raise ValueError(target)
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            tmp=target.with_suffix('.partial.npy')
            buf,first=resume(tmp,shape)
            if first<len(ids):
                plans.setdefault(first,[]).append((kind if level else 'clean',level,size,model,buf))
            files.append((model,tmp,target,buf))
    if not files:return
    if plans:
        import torch
        for batch in (BATCH,32):
            if not plans:break
            active=list(dict.fromkeys(entry[3] for group in plans.values() for entry in group))
            print(dataset,'resume rows -> files',{k:len(v) for k,v in plans.items()},flush=True)
            try:
                infer(rows,plans,active,dataset,batch)
                break
            except torch.cuda.OutOfMemoryError:
                if batch<=32:raise
                print('CUDA OOM: rescanning partials before smaller batch',flush=True)
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            entries=[e for group in plans.values() for e in group]
            plans={}
            for entry in entries:
                first=first_missing(entry[-1])
                if first<len(ids):plans.setdefault(first,[]).append(entry)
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

def complete(model,dataset,kinds):
    from models.image_encoder import canonical,SIZES,DIMS
    c=EmbeddingCache(model)
    folder=c.root/'image'/dataset
    if not all((folder/name).exists() for name in ('image_ids.npy','labels.npy')):return False
    ids=np.load(folder/'image_ids.npy')
    shape=(237972 if dataset==TRAIN else 3403,DIMS[canonical(model)])
    if len(ids)!=shape[0] or np.load(folder/'labels.npy',mmap_mode='r').shape!=(len(ids),14):
        raise ValueError(folder)
    for path,kind,level in schedule(c,dataset,SIZES[canonical(model)]):
        if level and kind not in kinds:continue
        if not path.exists():return False
        if np.load(path,mmap_mode='r').shape!=shape:raise ValueError(path)
    return True

def run(kinds,root):
    import fcntl
    index=None
    train_ids=None
    for dataset in (TRAIN,'mimic_test'):
        missing=[m for m in MODELS if not complete(m,dataset,kinds)]
        if missing:
            if index is None:index=mimic_cxr.index()
            data=cohort(dataset,index)
            pid=patients(data[0])
        # Both hosts share the same cache. Serialize clean inputs, metadata and estimates only.
        with (root/'.mimic-common.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if missing:build(missing,dataset,*data,pid,clean_only=True)
            if dataset==TRAIN:
                for model in MODELS:
                    folder=EmbeddingCache(model).root/'image'/TRAIN
                    current=np.load(folder/'image_ids.npy')
                    if train_ids is None:train_ids=current
                    elif not np.array_equal(train_ids,current):raise ValueError(f'Train ID mismatch: {model}')
                    print(model,'Train estimates',flush=True)
                    prepare(model)
        if missing:build(missing,dataset,*data,pid,kinds=kinds)

def main():
    import sys
    if len(sys.argv)!=2 or sys.argv[1] not in SPLIT:
        raise SystemExit('Usage: python build_paths.py a40|a6000')
    import fcntl,torch
    role=sys.argv[1]
    devices=[i for i in range(torch.cuda.device_count())
             if role in torch.cuda.get_device_name(i).lower().split()]
    if len(devices)!=1:raise SystemExit(f'Expected one visible {role}, found {devices}')
    torch.cuda.set_device(devices[0])
    root=EmbeddingCache(MODELS[0]).root.parent
    root.mkdir(parents=True,exist_ok=True)
    with (root/f'.mimic-{role}.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit(f'{role} already running')
        print(torch.cuda.get_device_name(devices[0]),SPLIT[role],flush=True)
        run(SPLIT[role],root)

if __name__=='__main__':main()
