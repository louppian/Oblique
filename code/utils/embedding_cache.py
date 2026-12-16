"""Shared batch extraction and cache creation; called explicitly by experiment entry points."""
from pathlib import Path
import numpy as np


def read_cache(path):
    """Read a NPY array or NPZ bundle from an explicit path."""
    value=np.load(path,mmap_mode='r',allow_pickle=False)
    if isinstance(value,np.lib.npyio.NpzFile):
        with value: return {name:value[name] for name in value.files}
    return value


def load_cache(folder,names,expected=None):
    """Read named NPY arrays; ordering expectations belong to the caller."""
    result={name:read_cache(Path(folder)/f'{name}.npy') for name in names}
    for name,values in (expected or {}).items():
        if not np.array_equal(result[name],values): raise ValueError(f'Cache order mismatch: {name}')
    return result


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


def build_images(model, paths, conditions, mode=None, batch_size=32, workers=8):
    from .preprocess import pixels, read_batch
    from models.image_encoder import DIMS, load_encoder, canonical
    import torch
    encode = None
    with torch.inference_mode():
        for target, distribution, level, scale, seed, count in conditions:
            if count > len(paths): raise ValueError('Fewer images than requested')
            target=Path(target)
            if target.exists():
                result=np.load(target,mmap_mode='r')
                if result.shape!=(count,DIMS[canonical(model)]): raise ValueError(f'Cache shape mismatch: {target}')
                del result
                continue
            if encode is None: encode=load_encoder(model)
            from concurrent.futures import ThreadPoolExecutor
            from collections import deque
            from time import monotonic
            def read(row):
                raw=read_batch([paths[row]],mode)[0]
                image=pixels(raw,row,model,distribution,level,scale,seed)
                return np.repeat(image[...,None],3,axis=2) if image.ndim==2 else image
            temporary=target.with_name(target.stem+'.partial.npy')
            result=open_array(temporary,(count,DIMS[canonical(model)]))
            started=monotonic();last_report=started;pending=None
            def write(start,value,event):
                event.synchronize()
                write_rows(result,slice(start,start+len(value)),value.numpy())
            with ThreadPoolExecutor(workers) as readers,ThreadPoolExecutor(1) as writer:
                queue=deque()
                def submit(start): return [readers.submit(read,i) for i in range(start,min(start+batch_size,count))]
                for start in range(0,min(count,2*batch_size),batch_size): queue.append((start,submit(start)))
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
                        print(f'{model} {target.stem}: {completed}/{count} images, {completed/(last_report-started):.1f} images/s',flush=True)
                if pending is not None: pending.result()
            result.flush();del result;temporary.replace(target)


def build_image_sweep(model,paths,folder,distribution,levels,batch_size=32,workers=8):
    """Read each image and draw its noise once for all requested levels."""
    from concurrent.futures import ThreadPoolExecutor
    from collections import deque
    from time import monotonic
    import torch
    from models.image_encoder import load_encoder,DIMS,canonical
    from .preprocess import read_batch,pixels
    from .noise import draw_noise
    folder=Path(folder)
    levels=[float(level) for level in levels if not (folder/f'{distribution}_{level:.2f}.npy').exists()]
    if not levels: return
    targets=[folder/f'{distribution}_{level:.2f}.npy' for level in levels]
    temporary=[p.with_name(p.stem+'.partial.npy') for p in targets]
    outputs=[open_array(p,(len(paths),DIMS[canonical(model)])) for p in temporary]
    def read(row):
        raw=read_batch([paths[row]],'L')[0];eps=draw_noise(row,distribution,1,raw.shape)
        return np.stack([pixels(raw,row,model,distribution,level,eps=eps) for level in levels])
    def write(start,values,event):
        event.synchronize()
        for destination,value in zip(outputs,values): write_rows(destination,slice(start,start+len(value)),value.numpy())
    started=monotonic();last=started;pending=None
    encode=load_encoder(model)
    with torch.inference_mode(),ThreadPoolExecutor(workers) as readers,ThreadPoolExecutor(1) as writer:
        queue=deque()
        def submit(start): return [readers.submit(read,i) for i in range(start,min(start+batch_size,len(paths)))]
        for start in range(0,min(len(paths),2*batch_size),batch_size): queue.append((start,submit(start)))
        while queue:
            start,futures=queue.popleft()
            host=torch.from_numpy(np.stack([f.result() for f in futures],axis=1)).pin_memory()
            following=start+2*batch_size
            if following<len(paths): queue.append((following,submit(following)))
            values=torch.empty((len(levels),host.shape[1],DIMS[canonical(model)]),dtype=torch.float32,pin_memory=True)
            for j in range(len(levels)):
                x=host[j].to('cuda',non_blocking=True).float().div_(255).unsqueeze(1).expand(-1,3,-1,-1).contiguous()
                values[j].copy_(encode(x),non_blocking=True)
            event=torch.cuda.Event();event.record()
            if pending is not None: pending.result()
            pending=writer.submit(write,start,values,event)
            completed=start+host.shape[1]
            if monotonic()-last>=30 or completed==len(paths):
                pending.result();last=monotonic()
                print(f'{model} {distribution}: {completed}/{len(paths)} rows x {len(levels)} levels; {completed*len(levels)/(last-started):.1f} embeddings/s',flush=True)
        if pending is not None: pending.result()
    for output in outputs: output.flush()
    del output
    outputs.clear()
    for source,target in zip(temporary,targets): source.replace(target)


def build_texts(model,prompts,target,batch_size=64,noise=False):
    import torch
    from models import CheXzero,BioViL
    from models.image_encoder import canonical,DIMS
    model=canonical(model)
    from .noise import uniform_tokens
    def randomize(tokens,special_ids,vocabulary,mask):
        original=tokens.cpu().numpy()
        random,lengths=uniform_tokens(original,special_ids,vocabulary,seed=0,attention_mask=mask)
        body=mask.astype(bool)&~np.isin(original,special_ids)
        if not np.array_equal(random[~body],original[~body]) or not np.array_equal(body.sum(1),lengths): raise ValueError('Noise token positions changed')
        if np.isin(random[body],special_ids).any(): raise ValueError('Special token sampled in body')
        target_path=Path(target);target_path.parent.mkdir(parents=True,exist_ok=True)
        np.savez(target_path.with_name(target_path.stem+'_tokens.npz'),input_ids=original,noise_ids=random,attention_mask=mask,body_lengths=lengths,prompts=np.asarray(prompts),special_ids=np.asarray(special_ids),seed=np.array(0))
        return torch.from_numpy(random).pin_memory()
    if model=='CheXzero':
        net=CheXzero.load().float().eval().requires_grad_(False)
        tokens=CheXzero.tokenize(prompts).pin_memory()
        if noise: tokens=randomize(tokens,[0,49406,49407],np.arange(49408),(tokens.numpy()!=0).astype(np.int64))
        def encode(rows): return net.encode_text(tokens[rows].to('cuda',non_blocking=True))
    elif model=='BioViL':
        net=BioViL.load_text().float().eval().requires_grad_(False)
        tokens={k:v.pin_memory() for k,v in BioViL.tokenize(prompts).items()}
        if noise:
            from transformers import BertTokenizer
            tokenizer=BertTokenizer.from_pretrained(str(BioViL.ROOT/'ckpt/BioViL'),local_files_only=True)
            tokens['input_ids']=randomize(tokens['input_ids'],tokenizer.all_special_ids,np.arange(len(tokenizer)),tokens['attention_mask'].numpy())
        def encode(rows):
            batch={k:v[rows].to('cuda',non_blocking=True) for k,v in tokens.items()}
            return net.get_projected_text_embeddings(batch['input_ids'],batch['attention_mask'])
    else: raise ValueError(f'Text loader required: {model}')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
        return get_array(target,len(prompts),DIMS[model],encode,batch_size)
