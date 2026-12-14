"""NIH MICCAI image bank: direct full-field Lanczos, shared intensity scale."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code'))
from data import nih, noise

CACHE = ROOT / 'cache/MICCAI2027/direct_lanczos_uint8_v2'
SIZES = {'chexzero': 224, 'biovil': 480}
DIMS = {'chexzero': 512, 'biovil': 128}
SCALES = (1024,896,768,640,512,480,448,384,320,256,224,192,160,128,96,64,32)

def path(model, distribution, level):
    return CACHE / model / ('clean.npy' if level == 0 else f'{distribution}_{level:.2f}.npy')

def reference(model, distribution):
    return np.load(CACHE/model/f'{distribution}_reference.npy').astype(float)

def draw_noise(row, distribution, stream):
    if distribution == 'uniform':
        return noise.native_xray((1024,1024),row,seed=stream)
    if distribution != 'gaussian':
        raise ValueError(distribution)
    rng = np.random.default_rng(np.random.SeedSequence([stream,row,2026]))
    return noise.gaussian(rng,(1024,1024),'nih',high=255)[...,0]

def pixels(raw, row, model, distribution='uniform', level=0, scale=1024, stream=1):
    if raw.shape != (1024, 1024):
        raise ValueError(f'Unexpected NIH shape: {raw.shape}')
    if level:
        eps = draw_noise(row,distribution,stream)
        raw = (1-level)*raw.astype(np.float32) + level*eps
    im = Image.fromarray(raw.astype(np.uint8, copy=False))
    for side in (scale, SIZES[model]):
        if im.size != (side, side):
            im = im.resize((side, side), Image.Resampling.LANCZOS)
    return np.asarray(im)

def tensor(batch, device):
    import torch
    return torch.as_tensor(np.stack(batch), device=device).float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)

def build():
    import torch
    import torch.nn.functional as F
    from models import chexzero, biovil
    ids, files = nih.ids(), nih.paths()
    with torch.inference_mode():
        for model in SIZES:
            folder = CACHE / model
            folder.mkdir(parents=True, exist_ok=True)
            conditions = [(path(model,'uniform',0),'uniform',0,1024)]
            conditions += [(path(model,d,i/20),d,i/20,1024) for d in ('uniform','gaussian') for i in range(1,21)]
            conditions += [(folder/f'scale_{s}.npy','uniform',0,s) for s in SCALES[1:]]
            conditions += [(folder/f'{d}_reference.npy',d,1,1024) for d in ('uniform','gaussian')]
            remaining = [c for c in conditions if not c[0].exists()]
            if not remaining:
                continue
            net = (chexzero.load() if model == 'chexzero' else biovil.load_image()).float().eval()
            for target, dist, level, scale in remaining:
                ref = target.stem.endswith("_reference")
                count = 1000 if ref else len(ids)
                with TemporaryDirectory(dir=folder) as tmp:
                    staging = Path(tmp)/target.name
                    out = np.lib.format.open_memmap(staging, mode='w+', dtype='float32', shape=(count,DIMS[model]))
                    for start in range(0,count,32):
                        batch = []
                        for row in range(start,min(start+32,count)):
                            with Image.open(files[ids[row]]) as im:
                                batch.append(pixels(np.asarray(im.convert('L')),row,model,dist,level,scale,stream=0 if ref else 1))
                        x = tensor(batch,'cuda')
                        features = net.encode_image(x) if model == 'chexzero' else net(x).projected_global_embedding
                        out[start:start+len(batch)] = F.normalize(features.float(),dim=-1).cpu().numpy()
                    out.flush()
                    del out
                    staging.replace(target)

def load(model):
    clean = path(model,'uniform',0)
    if not clean.exists():
        raise FileNotFoundError(f'{clean}: generate common inputs with common_inputs.py')
    images = np.load(clean,mmap_mode='r')
    endpoint = np.load(path(model,'uniform',1),mmap_mode='r')
    folder = ROOT/'cache'/model/'nih_test'
    if model == 'chexzero':
        with np.load(folder/'templates300.npz') as bank:
            texts,prompts = bank['texts'],bank['prompts']
        text_noise = np.load(folder/'random_token_noise300.npy')
    else:
        with np.load(folder/'text.npz') as bank:
            texts,prompts,text_noise = bank['unit'],bank['prompts'],bank['noise']
    if not np.array_equal(prompts,nih.prompts300()) or images.shape != endpoint.shape or images.shape != (len(nih.ids()),DIMS[model]):
        raise ValueError('NIH common cache mismatch')
    return dict(images=images,endpoint=endpoint,texts=texts,text_noise=text_noise,prompts=prompts)

if __name__ == '__main__':
    build()
