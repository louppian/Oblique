"""Build clean, reference, perturbed and text embeddings."""
import sys
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from pathlib import Path
import numpy as np

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dataloader.dataset import CLASSES,MODELS,TRAIN,prompts
from utils.noise import PATHS, levels, grid_phases, uniform_tokens
preprocess=import_module('utils.3_preprocess')

TESTS=tuple(CLASSES)


def save_metadata(path,value):
    if path.is_file():return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,value,allow_pickle=False)
    tmp.replace(path)


def read_cache(path):
    return np.load(path,mmap_mode='r',allow_pickle=False)


class EmbeddingCache:
    def __init__(self,model):
        self.model=model
        self.root=Path(__file__).resolve().parents[2]/'cache'/model.lower()

    def image(self,dataset):
        return read_cache(self.root/'image'/dataset/'embeddings.npy')

    def patients(self,dataset):
        folder=self.root/'image'/dataset
        if dataset=='nih_test':
            return np.array([int(i.split('_')[0]) for i in read_cache(folder/'image_ids.npy')])
        return read_cache(folder/'patient_ids.npy')

    def labels(self,dataset):
        return read_cache(self.root/'image'/dataset/'labels.npy')

    def text(self,dataset):
        return read_cache(self.root/'text'/dataset/'embeddings.npy')

    def text_only_noise(self,dataset):
        return read_cache(self.root/'text_only_noise'/dataset/'embeddings.npy')

    def image_only_noise(self,kind):
        folder=self.root/'image_only_noise'
        if kind in ('white','black'):
            gray=read_cache(folder/'solid_gray/all_256.npy')
            return gray[255:256] if kind=='white' else gray[:1]
        return read_cache(folder/kind/'embeddings.npy')

    def image_noise(self,dataset,kind,level):
        if kind=='downscaling':
            from models.image_encoder import SIZES,canonical
            if level in (1024,SIZES[canonical(self.model)]):return self.image(dataset)
            return read_cache(self.root/'image_noise'/dataset/kind/f'{level}.npy')
        if level==0: return self.image(dataset)
        return read_cache(self.root/'image_noise'/dataset/kind/f'{level:.2f}.npy')

    def load(self,dataset,expected=None):
        result=dict(images=self.image(dataset),image_ids=read_cache(self.root/'image'/dataset/'image_ids.npy'))
        if dataset in TESTS:
            result.update(texts=self.text(dataset),prompts=read_cache(self.root/'text'/dataset/'prompts.npy'))
        if dataset in TESTS and (self.root/'text_only_noise'/dataset/'embeddings.npy').is_file():
            result['text_noise']=self.text_only_noise(dataset)
        return result

    def build_sweep(self,dataset,paths,kind):
        build_image_sweep(self.model,paths,self.root/'image_noise'/dataset,kind,levels(kind)[1:],
                          batch_size=64 if kind=='downscaling' else 32)

    def build_references(self):
        folder=self.root/'image_only_noise'
        conditions=[(folder/k/'embeddings.npy',k,1,None,0,1000) for k in ('gaussian','uniform','salt_and_pepper','grid_pattern')]
        gray=folder/'solid_gray'
        conditions.append((gray/'all_256.npy','all_256',1,None,0,256))
        build_images(self.model,None,conditions,batch_size=4,workers=4)
        save_metadata(folder/'grid_pattern/phases.npy',[grid_phases(i,0) for i in range(1000)])
        self.build_gray_reference()

    def build_gray_reference(self):
        gray=self.root/'image_only_noise/solid_gray'
        brightness=np.random.default_rng(0).integers(0,256,size=1000,dtype=np.uint8)
        save_metadata(gray/'brightness.npy',brightness)
        save_metadata(gray/'embeddings.npy',read_cache(gray/'all_256.npy')[brightness])


def first_missing(buf):
    # Only partial files have unwritten rows. Completed files are skipped by name.
    for start in range(0,len(buf),4096):
        x=buf[start:start+4096]
        written=np.abs(np.einsum('ij,ij->i',x,x)-1)<1e-4
        if not written.all():return start+int(written.argmin())
    return len(buf)


def resume(path,shape):
    if path.exists():
        buf=np.load(path,mmap_mode='r+',allow_pickle=False)
        if buf.shape!=shape or buf.dtype!=np.float32:raise ValueError(f'Cannot resume {path}')
        return buf,first_missing(buf)
    path.parent.mkdir(parents=True,exist_ok=True)
    return np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=shape),0


def build_images(model, paths, conditions, mode=None, batch_size=32, workers=8):
    pixels,read_batch=preprocess.pixels,preprocess.read_batch
    from models.image_encoder import DIMS, load_encoder, canonical
    import torch
    encode = None
    with torch.inference_mode():
        for target, distribution, level, scale, seed, count in conditions:
            if paths is not None and count > len(paths): raise ValueError('Fewer images than requested')
            target=Path(target)
            if target.exists():continue
            if encode is None: encode=load_encoder(model)
            from collections import deque
            from time import monotonic
            def read(row):
                if paths is None:
                    raw=np.zeros((1024,1024),dtype=np.uint8)
                    if distribution=='all_256':
                        raw.fill(row)
                        return np.repeat(pixels(raw,row,model)[...,None],3,axis=2)
                else:
                    raw=read_batch([paths[row]],mode)[0]
                image=pixels(raw,row,model,distribution,level,scale,seed)
                return np.repeat(image[...,None],3,axis=2) if image.ndim==2 else image
            temporary=target.with_suffix('.partial.npy')
            result,first=resume(temporary,(count,DIMS[canonical(model)]))
            started=monotonic();last_report=started;pending=None
            def write(start,value,event):
                event.synchronize()
                result[start:start+len(value)]=value.numpy()
            with ThreadPoolExecutor(workers) as readers,ThreadPoolExecutor(1) as writer:
                queue=deque()
                def submit(start): return [readers.submit(read,i) for i in range(start,min(start+batch_size,count))]
                for start in range(first,min(count,first+2*batch_size),batch_size): queue.append((start,submit(start)))
                while queue:
                    start,futures=queue.popleft()
                    host=torch.from_numpy(np.stack([f.result() for f in futures])).pin_memory()
                    next_start=start+2*batch_size
                    if next_start<count: queue.append((next_start,submit(next_start)))
                    x=host.to('cuda',non_blocking=True).permute(0,3,1,2).contiguous().float().div_(255)
                    features=encode(x)
                    output=torch.empty(features.shape,dtype=torch.float32,pin_memory=True)
                    output.copy_(features,non_blocking=True)
                    event=torch.cuda.Event();event.record()
                    if pending is not None: pending.result()
                    pending=writer.submit(write,start,output,event)
                    completed=start+len(output)
                    if monotonic()-last_report>=30 or completed==count:
                        pending.result();last_report=monotonic()
                        print(f'{model} {target.stem}: {completed}/{count} images, {(completed-first)/(last_report-started):.1f} images/s',flush=True)
                if pending is not None: pending.result()
            result.flush();del result;temporary.replace(target)


def host_batch(pool,raw,start,kind,levels):
    import torch
    host={k:{side:torch.empty((len(raw),1,1) if k==1 and kind in preprocess.SOLID else (len(raw),side,side),dtype=torch.uint8,pin_memory=True)
             for side in sizes} for k,sizes in levels.items()}
    arrays={k:{side:t.numpy() for side,t in sizes.items()} for k,sizes in host.items()}
    jobs=[]
    for i,im in enumerate(raw):
        views={k:{side:t[i] for side,t in sizes.items()} for k,sizes in arrays.items()}
        jobs.append(pool.submit(preprocess.transform,im,start+i,kind,views))
    for job in jobs:job.result()
    return host

def batches(rows,groups,first,stop,batch,workers):
    def decode(row):return preprocess.read_batch([row],'L')[0]
    with ThreadPoolExecutor(workers) as pool:
        for start in range(first,stop,batch):
            raw=list(pool.map(decode,rows[start:min(start+batch,stop)]))
            for kind,levels in groups.items():
                yield start,kind,host_batch(pool,raw,start,kind,levels)

def prefetch(source):
    # Prepare one group ahead while the main thread launches CUDA work.
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(next,source,None)
        while (item:=future.result()) is not None:
            future=pool.submit(next,source,None)
            yield item

def write_batch(start,outputs,events):
    for event in events:event.synchronize()
    for buf,tensor in outputs:
        buf[start:start+len(tensor)]=tensor.numpy()
    return start+len(tensor)


def gray_table(net,side,batch):
    import torch
    # Match the strides and batch size of ordinary inference.
    values=torch.arange(256,device='cuda',dtype=torch.float32).div_(255)
    gray=values.repeat(2)[:((255+batch)//batch)*batch]
    return torch.cat([net(v[:,None,None].expand(-1,side,side).contiguous()[:,None].expand(-1,3,-1,-1))
                      for v in gray.split(batch)])[:256]

def infer(rows,plans,dataset,batch,workers):
    import torch
    from tqdm import tqdm
    from models.image_encoder import load_encoder
    models=dict.fromkeys(e[3] for entries in plans.values() for e in entries)
    nets={m:load_encoder(m) for m in models}
    streams={m:torch.cuda.Stream() for m in models}
    default=torch.cuda.current_stream()
    tables={}
    if dataset=='nih_test' and any(e[0]=='downscaling' for entries in plans.values() for e in entries):
        for model in models:
            path=EmbeddingCache(model).root/'image_only_noise/solid_gray/all_256.npy'
            if path.exists():tables[model]=torch.tensor(np.load(path),device='cuda')
    def work():
        starts=sorted(plans)
        for first,stop in zip(starts,starts[1:]+[len(rows)]):
            # Prefetch may enter a new resume interval before the previous batch finishes.
            groups={}
            for kind,level,size,model,buf in (e for start in starts if start<=first for e in plans[start]):
                groups.setdefault(kind,{}).setdefault(level,{}).setdefault(size,{})[model]=buf
            for start,kind,host in batches(rows,groups,first,stop,batch,workers):
                yield start,kind,groups[kind],host,kind==next(reversed(groups))
    label=f'{dataset} {",".join(models)} B{batch}'
    pending=None
    with torch.inference_mode(),tqdm(total=len(rows),initial=min(plans),desc=label,unit='img') as progress,ThreadPoolExecutor(1) as writer:
        for start,kind,targets,host,last in prefetch(work()):
            outputs=[]
            for level,sizes in host.items():
                for side,tensor in sizes.items():
                    solid=level==1 and (kind=='downscaling' if dataset=='nih_test'
                                         else kind in preprocess.SOLID and len(tensor)==batch)
                    x=tensor.to('cuda',non_blocking=True)
                    if solid:x=x.view(-1).long()
                    else:
                        x=x.expand(-1,side,side).contiguous().float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)
                        if dataset=='nih_test' and kind!='downscaling':x=x.contiguous()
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
            if pending is not None:
                end=pending.result()
                if previous_last:progress.update(end-progress.n)
            pending=writer.submit(write_batch,start,outputs,events)
            previous_last=last
        if pending is not None:progress.update(pending.result()-progress.n)


def sweep_files(model,folder,kind,steps):
    from models.image_encoder import canonical,SIZES
    size=SIZES[canonical(model)]
    for level in steps:
        if kind=='downscaling':
            if level in (1024,size):continue
            name=str(int(level))
        elif kind in PATHS:
            if not level:continue
            name=f'{level:.2f}'
        else:raise ValueError(kind)
        yield model,Path(folder)/kind/(name+'.npy'),kind,level


def build_files(rows,tasks,dataset,batch,workers):
    from models.image_encoder import canonical,SIZES,DIMS
    plans={}
    files=[]
    try:
        for model,target,kind,level in tasks:
            shape=(len(rows),DIMS[canonical(model)])
            if target.exists():continue
            tmp=target.with_suffix('.partial.npy')
            buf,first=resume(tmp,shape)
            files.append((tmp,target,buf))
            if first<len(rows):
                plans.setdefault(first,[]).append((kind,level,SIZES[canonical(model)],model,buf))
        if plans:
            import torch
            try:
                infer(rows,plans,dataset,batch,workers)
            except torch.cuda.OutOfMemoryError:
                if batch<=32:raise
                print('CUDA OOM: rescanning partials before batch 32',flush=True)
            else:
                plans.clear()
            if plans:
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                entries=[e for group in plans.values() for e in group]
                plans.clear()
                for entry in entries:
                    first=first_missing(entry[-1])
                    if first<len(rows):plans.setdefault(first,[]).append(entry)
                if plans:infer(rows,plans,dataset,32,workers)
    finally:
        for _,_,buf in files:
            buf.flush()
            buf._mmap.close()
    for tmp,target,_ in files:tmp.replace(target)


def build_image_sweep(model,paths,folder,distribution,levels,batch_size=32,workers=8):
    tasks=sweep_files(model,folder,distribution,levels)
    build_files(paths,tasks,Path(folder).name,batch_size,workers)


def build_texts(model,prompts,target,batch_size=64,noise=False):
    import torch
    from models import CheXzero,BioViL,BioViL_T,CXR_CLIP
    from models.image_encoder import canonical,DIMS
    model=canonical(model)
    target=Path(target)
    if target.exists():return
    def randomize(tokens,special_ids,vocabulary,mask):
        original=tokens.cpu().numpy()
        random,lengths=uniform_tokens(original,special_ids,vocabulary,seed=0,attention_mask=mask)
        body=mask.astype(bool)&~np.isin(original,special_ids)
        if not np.array_equal(random[~body],original[~body]) or not np.array_equal(body.sum(1),lengths): raise ValueError('Noise token positions changed')
        if np.isin(random[body],special_ids).any(): raise ValueError('Special token sampled in body')
        target_path=target
        target_path.parent.mkdir(parents=True,exist_ok=True)
        token_file='tokens.npz' if target_path.name=='embeddings.npy' else target_path.stem+'_tokens.npz'
        np.savez(target_path.with_name(token_file),input_ids=original,noise_ids=random,attention_mask=mask,body_lengths=lengths,prompts=np.asarray(prompts),special_ids=np.asarray(special_ids),seed=np.array(0))
        return torch.from_numpy(random).pin_memory()
    if model=='CheXzero':
        net=CheXzero.load().float().eval().requires_grad_(False)
        tokens=CheXzero.tokenize(prompts).pin_memory()
        if noise: tokens=randomize(tokens,[0,49406,49407],np.arange(49408),(tokens.numpy()!=0).astype(np.int64))
        def encode(rows): return net.encode_text(tokens[rows].to('cuda',non_blocking=True))
    elif model in ('BioViL','BioViL-T') or model in CXR_CLIP.FILES:
        adapter={'BioViL':BioViL,'BioViL-T':BioViL_T}.get(model,CXR_CLIP)
        kwargs={'variant':model} if adapter is CXR_CLIP else {}
        net=adapter.load_text(**kwargs).float().eval().requires_grad_(False)
        tokens={k:v.pin_memory() for k,v in adapter.tokenize(prompts).items()}
        if noise:
            from transformers import BertTokenizer
            folder=adapter.TEXT if adapter is not BioViL else BioViL.ROOT/'ckpt/BioViL'
            tokenizer=BertTokenizer.from_pretrained(str(folder),local_files_only=True)
            tokens['input_ids']=randomize(tokens['input_ids'],tokenizer.all_special_ids,np.arange(len(tokenizer)),tokens['attention_mask'].numpy())
        def encode(rows):
            batch={k:v[rows].to('cuda',non_blocking=True) for k,v in tokens.items()}
            return net.get_projected_text_embeddings(batch['input_ids'],batch['attention_mask'])
    else: raise ValueError(f'Text loader required: {model}')
    temporary=target.with_suffix('.partial.npy')
    result,first=resume(temporary,(len(prompts),DIMS[model]))
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        for start in range(first,len(prompts),batch_size):
            rows=slice(start,start+batch_size)
            result[rows]=torch.nn.functional.normalize(encode(rows).float(),dim=-1).cpu().numpy()
    result.flush()
    del result
    temporary.replace(target)


def prepare_text(cache,dataset):
    words=prompts(dataset)
    folder=cache.root/'text'/dataset
    save_metadata(folder/'prompts.npy',words)
    build_texts(cache.model,words,folder/'embeddings.npy')


def prepare_images(cache,dataset,ids,labels,patients):
    folder=cache.root/'image'/dataset
    save_metadata(folder/'image_ids.npy',ids)
    save_metadata(folder/'labels.npy',labels)
    if dataset!='nih_test':save_metadata(folder/'patient_ids.npy',patients)


def mimic_files(caches,dataset):
    for cache in caches:
        yield cache.model,cache.root/'image'/dataset/'embeddings.npy','clean',0
        for kind in PATHS:
            yield from sweep_files(cache.model,cache.root/'image_noise'/dataset,kind,levels(kind)[1:])


def build(datasets=(TRAIN,*TESTS)):
    """One writer per cache. Also respect active Linux A40/A6000 partial writers."""
    from contextlib import ExitStack
    root=Path(__file__).resolve().parents[2]/'cache'
    root.mkdir(parents=True,exist_ok=True)
    with ExitStack() as locks:
        lock=locks.enter_context((root/'.mimic-common.lock').open('a+b'))
        if sys.platform=='win32':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if 'mimic_train' in datasets or 'mimic_test' in datasets:
                for role in ('a40','a6000'):
                    old=locks.enter_context((root/f'.mimic-{role}.lock').open('a'))
                    fcntl.flock(old,fcntl.LOCK_EX|fcntl.LOCK_NB)
        _build(datasets)

def _build(datasets):
    from dataloader import mimic_cxr
    cohort=import_module('utils.2_data_validation').cohort
    caches=[EmbeddingCache(m) for m in MODELS]
    for cache in caches:cache.build_references()
    index=None
    for dataset in datasets:
        if dataset not in (TRAIN,*TESTS):raise ValueError(dataset)
        if dataset!='nih_test' and index is None:index=mimic_cxr.index()
        ids,rows,labels,patients=cohort(dataset,index)
        for cache in caches:
            prepare_images(cache,dataset,ids,labels,patients)
            if dataset in TESTS:prepare_text(cache,dataset)
        # Decode each MIMIC batch once for the five concurrent image encoders.
        if dataset!='nih_test':
            build_files(rows,mimic_files(caches,dataset),dataset,64,9)
            continue
        for cache in caches:
            clean=cache.root/'image'/dataset/'embeddings.npy'
            build_images(cache.model,rows,[(clean,'uniform',0,None,0,len(rows))],mode='L')
            for kind in PATHS:cache.build_sweep(dataset,rows,kind)


if __name__=='__main__':build()
