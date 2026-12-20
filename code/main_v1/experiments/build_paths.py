from pathlib import Path
import sys,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dataloader import nih
from importlib import import_module
EmbeddingCache=import_module('utils.4_embedding_cache').EmbeddingCache
from utils.noise import DAMAGE_TYPES
from utils.noise import SCALES
from models.image_encoder import SIZES as MODEL_SIZES,canonical,load_encoder
from PIL import Image
import torch

SIZES={m:MODEL_SIZES[canonical(m)] for m in ('chexzero','biovil')}

def tensor(batch,device):
    return torch.as_tensor(np.stack(batch),device=device).float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)

@torch.inference_mode()
def resolution_cache(cache,paths,images):
    from concurrent.futures import ThreadPoolExecutor
    folder=cache.root/'image_noise/nih_test/downscaling'
    folder.mkdir(parents=True,exist_ok=True)
    files={v:folder/f'{v}.npy' for v in SCALES[1:] if v!=SIZES[cache.model]}
    pending={v:np.lib.format.open_memmap(f.with_suffix('.partial.npy'),mode='w+',shape=images.shape,dtype=np.float32)
             for v,f in files.items() if not f.exists()}
    if pending:
        net=load_encoder(cache.model)
        gray=np.load(cache.root/'image_only_noise/solid_gray/all_256.npy')
        def resize(path):
            with Image.open(path) as src:
                im=src.convert('L')
            size=SIZES[cache.model]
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
    return {SIZES[cache.model]:images,**{v:np.load(f,mmap_mode='r') for v,f in files.items()}}


if __name__=='__main__':
    ids=nih.ids()
    files=nih.paths()
    paths=[files[i] for i in ids]
    for kind in DAMAGE_TYPES:
        for model in ('chexzero','biovil'):
            cache=EmbeddingCache(model)
            assert np.array_equal(np.load(cache.root/'image/nih_test/image_ids.npy'),ids)
            if kind=='downscaling':
                resolution_cache(cache,paths,cache.image('nih_test'))
            else:
                cache.build_sweep('nih_test',paths,kind)
