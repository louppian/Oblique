from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dataloader import nih
from importlib import import_module
embedding=import_module('utils.4_embedding_cache')
EmbeddingCache,build_images,build_texts=embedding.EmbeddingCache,embedding.build_images,embedding.build_texts
from utils.noise import DAMAGE_TYPES
from utils.noise import SCALES
from models.image_encoder import SIZES as MODEL_SIZES,canonical,load_encoder
from PIL import Image
import torch

NEW_MODELS=('cxr-clip-r50','cxr-clip-swint','biovil-t')

def tensor(batch,device):
    return torch.as_tensor(np.stack(batch),device=device).float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)

@torch.inference_mode()
def resolution_cache(cache,paths,images):
    from concurrent.futures import ThreadPoolExecutor
    folder=cache.root/'image_noise/nih_test/downscaling'
    folder.mkdir(parents=True,exist_ok=True)
    size=MODEL_SIZES[canonical(cache.model)]
    files={v:folder/f'{v}.npy' for v in SCALES[1:] if v!=size}
    pending={v:np.lib.format.open_memmap(f.with_suffix('.partial.npy'),mode='w+',shape=images.shape,dtype=np.float32)
             for v,f in files.items() if not f.exists()}
    if pending:
        net=load_encoder(cache.model)
        gray=np.load(cache.root/'image_only_noise/solid_gray/all_256.npy')
        def resize(path):
            with Image.open(path) as src:
                im=src.convert('L')
            return {v:np.asarray(im.resize((v,v),Image.Resampling.LANCZOS).resize((size,size),Image.Resampling.LANCZOS))
                    if v!=1 else im.resize((1,1),Image.Resampling.LANCZOS).getpixel((0,0)) for v in pending}
        with ThreadPoolExecutor(10) as pool:
            batch=64
            tasks=[pool.submit(resize,path) for path in paths[:batch]]
            for i in range(0,len(paths),batch):
                raw=[task.result() for task in tasks]
                tasks=[pool.submit(resize,path) for path in paths[i+batch:i+2*batch]]
                features=[net(tensor([a[v] for a in raw],'cuda')) for v in pending if v!=1]
                if features:
                    values=torch.stack(features).cpu().numpy()
                    for v,x in zip((v for v in pending if v!=1),values):
                        pending[v][i:i+batch]=x
                if 1 in pending:pending[1][i:i+batch]=gray[[a[1] for a in raw]]
                if i%1024==0: print(cache.model,i+len(raw),len(paths),flush=True)
        for v in list(pending):
            data=pending.pop(v)
            data.flush()
            del data
            files[v].with_suffix('.partial.npy').replace(files[v])
    return {size:images,**{v:np.load(f,mmap_mode='r') for v,f in files.items()}}


def prepare(cache,ids,paths):
    import json
    model=cache.model
    dataset='nih_test'
    image=cache.root/'image'/dataset
    prompts=np.asarray(nih.prompts300())
    for folder,name,values in [(image,'image_ids',ids),(image,'labels',nih.labels(ids)),
                               (cache.root/'text'/dataset,'prompts',prompts)]:
        folder.mkdir(parents=True,exist_ok=True)
        file=folder/(name+'.npy')
        if file.exists():
            assert np.array_equal(np.load(file),values)
        else:
            np.save(file,values)
    for kind in ('text','text_only_noise'):
        build_texts(model,prompts,cache.root/kind/dataset/'embeddings.npy',noise=kind=='text_only_noise')
    cache.build_references()
    build_images(model,paths,[(image/'embeddings.npy','uniform',0,None,0,len(ids))],mode='L')
    bank=cache.load(dataset,{'image_ids':ids,'prompts':prompts})
    meta=dict(model=canonical(model),dataset='NIH',split='test',images=len(ids),texts=len(prompts),
              dimension=bank['images'].shape[1],resize=MODEL_SIZES[canonical(model)],seed_reference=0,seed_evaluation=1)
    for kind in ('image','image_noise','text','text_only_noise','image_only_noise'):
        folder=cache.root/kind
        if kind!='image_only_noise':folder=folder/dataset
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf8')

def run(models):
    ids=nih.ids()
    files=nih.paths()
    paths=[files[i] for i in ids]
    for model in models:
        cache=EmbeddingCache(model)
        print(model,'prepare',len(ids),flush=True)
        if model in NEW_MODELS:prepare(cache,ids,paths)
        for kind in DAMAGE_TYPES:
            print(model,kind,'start',flush=True)
            assert np.array_equal(np.load(cache.root/'image/nih_test/image_ids.npy'),ids)
            if kind=='downscaling':
                resolution_cache(cache,paths,cache.image('nih_test'))
            else:
                cache.build_sweep('nih_test',paths,kind)
            for level in (SCALES if kind=='downscaling' else np.arange(21)/20):
                x=cache.image_noise('nih_test',kind,level)
                assert x.shape==cache.image('nih_test').shape and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
            del x
            print(model,kind,'21 levels verified',flush=True)

if __name__=='__main__':
    run(('chexzero','biovil'))
