"""Build MIMIC only. Existing NIH and independent reference caches are read-only."""
from concurrent.futures import ThreadPoolExecutor
from dataset import mimic_cxr, MODELS, cohort, prompts, np
from utils.noise import REFERENCE, SCALES, draw_noise
from utils.embedding_cache import EmbeddingCache,build_texts

def cache_for(model,dataset):
    return EmbeddingCache(model)

def schedule(cache,dataset,size):
    yield cache.root/'image'/dataset/'embeddings.npy','uniform',0
    for kind in REFERENCE:
        for level in (SCALES[1:] if kind=='downscaling' else np.arange(1,21)/20):
            if kind=='downscaling' and level==size:continue
            name=str(level) if kind=='downscaling' else f'{level:.2f}'
            yield cache.root/'image_noise'/dataset/kind/(name+'.npy'),kind,level

def build(model,dataset,ids,y,rows):
    import torch
    from models.image_encoder import canonical,SIZES,DIMS,load_encoder
    from utils.preprocess import pixels,read_batch
    cache=cache_for(model,dataset)
    words=prompts('mimic_test')
    text=cache.root/'text'/'mimic_test'
    image=cache.root/'image'/dataset
    for folder,key,v in [(text,'prompts',words),(image,'image_ids',ids),(image,'labels',y)]:
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(key+'.npy')
        if path.exists():
            if not np.array_equal(np.load(path),v):raise ValueError(f'Stale metadata: {path}')
        else:np.save(path,v)
    if not (text/'embeddings.npy').exists():build_texts(model,words,text/'embeddings.npy')
    size,dim=SIZES[canonical(model)],DIMS[canonical(model)]
    pending=[]
    for target,kind,level in schedule(cache,dataset,size):
        if target.exists():
            if np.load(target,mmap_mode='r').shape!=(len(ids),dim):raise ValueError(target)
            continue
        target.parent.mkdir(parents=True,exist_ok=True)
        pending.append((target,kind,level))
    if not pending:return
    encode=load_encoder(model)
    buffers=[np.lib.format.open_memmap(p.with_suffix('.partial.npy'),mode='w+',dtype='float32',
             shape=(len(ids),dim)) for p,_,_ in pending]
    with torch.inference_mode(),ThreadPoolExecutor(6) as pool:
        for start in range(0,len(rows),16):
            batch=rows[start:start+16]
            if len(batch)!=min(16,len(rows)-start):raise ValueError('Incomplete image batch')
            def transform(pair):
                i,row=pair
                raw=read_batch([row],'L')[0]
                result=[]
                last=None
                for _,kind,level in pending:
                    if kind!=last:
                        eps=None if kind=='downscaling' else draw_noise(i,kind,1,raw.shape)
                        if eps is None:eps=raw.mean()
                        last=kind
                    result.append(pixels(raw,i,model,kind,level,eps=eps))
                return np.stack(result)
            host=np.stack(list(pool.map(transform,enumerate(batch,start))),axis=1)
            features=[]
            for frames in host:
                x=torch.as_tensor(frames,device='cuda').float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)
                features.append(encode(x))
            values=torch.stack(features).cpu().numpy()
            if not np.isfinite(values).all():raise ValueError(f'{model}: nonfinite embeddings')
            for j,z in enumerate(values):buffers[j][start:start+len(batch)]=z
            if start%256==0:print(model,start+len(batch),len(ids),flush=True)
    while buffers:
        buf=buffers.pop()
        buf.flush()
        del buf
    for path,_,_ in pending:path.with_suffix('.partial.npy').replace(path)

if __name__=='__main__':
    from imagecodecs import jpegxl_decode  # Check JXL support before building any cache.
    index=mimic_cxr.index()
    for dataset in ('mimic_train','mimic_test'):
        data=cohort(dataset,index)
        for model in MODELS:build(model,dataset,*data)
