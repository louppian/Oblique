"""Frozen encoders; all NIH test images; matched native 1ch noise, step .05."""
from pathlib import Path
import sys,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF,InterpolationMode
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'code'))
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.embedding_cache import open_array,save_array,write_rows
from data import nih
from data.noise import native_xray,gaussian as gaussian_noise
from models import chexzero,biovil
from data.nih_cache import load

OUT=ROOT/'results/analysis/nih_noise_sweep005';OUT.mkdir(parents=True,exist_ok=True)
IDS=nih.ids();PATHS=nih.paths();LEVELS=np.arange(21)/20
torch.set_num_threads(1);threadpool_limits(1);torch.backends.cudnn.benchmark=True

def prepare(item):
    index,jobs,kind=item
    with Image.open(PATHS[IDS[index]]) as im:raw=np.asarray(im.convert('L'),dtype=np.float32)
    uniform=native_xray(raw.shape,index)
    gaussian=gaussian_noise(np.random.default_rng(np.random.SeedSequence([0,int(index),2026])),raw.shape,'nih',high=255)[...,0]
    return [prepare_pixels((1-level)*raw+level*(uniform if distribution=='uniform' else gaussian),kind) for distribution,level in jobs]

def prepare_pixels(raw,kind):
    return {'chexzero':chexzero,'biovil':biovil}[kind].sweep_pixels(raw)

def model_input(x,kind):
    x=x.float()
    return x.expand(-1,3,-1,-1)

def run(kind):
    data=load(kind)
    def encode(x):
        x=model_input(x,kind)
        if kind=='biovil':x=x.contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda',enabled=kind=='biovil'):
            return F.normalize((model(x).projected_global_embedding if kind=='biovil' else model.encode_image(x)).float(),dim=-1)
    jobs=[]
    for distribution in ['uniform','gaussian']:
        for level in LEVELS[1:]:
            target=OUT/f'{kind}_{distribution}_{level:.2f}.npy'
            previous=ROOT/f'results/analysis/nih_noise_path/{kind}_{level:g}.npy'
            if target.exists() or (distribution=='uniform' and previous.exists()):continue
            jobs.append((distribution,float(level)))
    if not jobs:return
    model=(biovil.load_image().to(memory_format=torch.channels_last) if kind=='biovil' else chexzero.load()).requires_grad_(False)
    start=time.monotonic();parts=[[] for _ in jobs]
    progress=OUT/f'{kind}_progress.json'
    resume=json.loads(progress.read_text())['count'] if progress.exists() else 0
    if resume==len(IDS):
        for distribution,level in jobs:(OUT/f'{kind}_{distribution}_{level:.2f}.partial.npy').replace(OUT/f'{kind}_{distribution}_{level:.2f}.npy')
        return
    arrays=[open_array(OUT / f'{kind}_{dist}_{level:.2f}.partial.npy',data['images'].shape,dtype=np.float32,resume=('r+' if resume else 'w+')=='r+') for dist,level in jobs]
    with torch.inference_mode(),ThreadPoolExecutor(8) as pool,ThreadPoolExecutor(1) as producer:
        check=torch.stack(list(pool.map(lambda i:prepare((i,[('uniform',0.)],kind))[0],range(8)))).cuda()
        actual=encode(check).cpu().numpy();expected=data['images'][:8]
        parity=np.sum(actual*expected,1)/(np.linalg.norm(actual,axis=1)*np.linalg.norm(expected,axis=1))
        assert parity.min()>.9999
        print(kind,'clean parity',float(parity.min()),'jobs',len(jobs),flush=True)
        def prepare_batch(start_i):return list(pool.map(prepare,[(i,jobs,kind) for i in range(start_i,min(start_i+16,len(IDS)))]))
        future=producer.submit(prepare_batch,resume);saved=resume
        for start_i in range(resume,len(IDS),16):
            batch=future.result()
            if start_i+16<len(IDS):future=producer.submit(prepare_batch,start_i+16)
            flat=[sample[j] for j in range(len(jobs)) for sample in batch]
            outputs=[]
            for k in range(0,len(flat),64):
                x=torch.stack(flat[k:k+64]).pin_memory().cuda(non_blocking=True);outputs.append(encode(x))
            outputs=torch.cat(outputs).reshape(len(jobs),len(batch),-1)
            for j in range(len(jobs)):parts[j].append(outputs[j])
            del flat,outputs
            del batch,x
            count=min(start_i+16,len(IDS))
            if count%256==0 or count==len(IDS):
                block=torch.stack([torch.cat(part) for part in parts]).cpu().numpy()
                for a,values in zip(arrays,block):write_rows(a,slice(saved,count),values);a.flush()
                progress.write_text(json.dumps(dict(count=count,jobs=jobs)));saved=count;parts=[[] for _ in jobs]
            if start_i==resume or count%256==0:
                print(kind,min(start_i+16,len(IDS)),'/',len(IDS),'seconds',round(time.monotonic()-start),flush=True)
        del a,arrays
        for distribution,level in jobs:(OUT/f'{kind}_{distribution}_{level:.2f}.partial.npy').replace(OUT/f'{kind}_{distribution}_{level:.2f}.npy')
    print(kind,'COMPLETE',round(time.monotonic()-start),flush=True)

if __name__=='__main__':
    (OUT/'protocol.json').write_text(json.dumps(dict(images=len(IDS),noise_reference_n=1000,levels=LEVELS.tolist(),uniform='native 1ch U(0,255)',gaussian='native 1ch clip(N(0.5,1/12),0,1)*255',seed='SeedSequence([0,official_test_row,2026]); same realization across levels and models',mix='(1-level)*original+level*noise before existing model preprocessing',text_noise='corrected raw-prompt tokenizer uniform noise, seed0, 300',weights='frozen original CheXzero and BioViL'),indent=2))
    for kind in ['chexzero','biovil']:run(kind)
