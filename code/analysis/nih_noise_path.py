from pathlib import Path
import sys,time,json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.embedding_cache import save_array,collect
sys.path.insert(0,str(ROOT/'code'))
from data import nih
from data.noise import native_xray
from models import chexzero,biovil
from health_multimodal.image.model.model import ImageModel
torch.set_num_threads(8);threadpool_limits(8);torch.backends.cudnn.benchmark=True
OUT=ROOT/'results/analysis/nih_noise_path';OUT.mkdir(parents=True,exist_ok=True)
IDS=nih.ids()
PATHS=nih.paths()
LEVELS=[0,.25,.5,.75,.9,.99,1.]


def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)

def prepare(item):
    index,level,kind=item
    with Image.open(PATHS[IDS[index]]) as im:raw=np.array(im.convert('L'),dtype=np.float32)
    noise=native_xray(raw.shape,index)
    if isinstance(level,list):return [transform((1-l)*raw+l*noise,kind) for l in level]
    return transform((1-level)*raw+level*noise,kind)

def transform(raw,kind):
    return (biovil if kind=='biovil' else chexzero).preprocess(raw)

def run(kind):
    cache=ROOT/'cache'/kind/'nih_test';prompts=np.load(cache/'biovil_prompt14.npz');assert np.array_equal(prompts['image_ids'],IDS)
    clean=np.load(cache/'images.npy') if kind=='biovil' else np.load(cache/'embeddings.npz')['images']
    model=(biovil.load_image() if kind=='biovil' else chexzero.load()).requires_grad_(False)
    def encode(x):
        with torch.autocast('cuda',enabled=kind=='biovil'):
            return F.normalize((model(x).projected_global_embedding if kind=='biovil' else model.encode_image(x)).float(),dim=-1)
    start=time.monotonic()
    with torch.inference_mode(),ThreadPoolExecutor(8) as pool:
        x=torch.stack(list(pool.map(prepare,[(i,0,kind) for i in range(8)]))).cuda()
        check=encode(x).cpu().numpy();cos=(unit(check)*unit(clean[:8])).sum(1)
        print(kind,'CLEAN_CACHE_MIN_COS',cos.min(),flush=True);assert cos.min()>.9999
        levels=[l for l in LEVELS[1:] if not (OUT/f'{kind}_{l:g}.npy').exists()];parts=[[] for l in levels]
        if levels:
            for s in range(0,len(IDS),32):
                batches=list(pool.map(prepare,[(i,levels,kind) for i in range(s,min(s+32,len(IDS)))]))
                for j,level in enumerate(levels):
                    x=torch.stack([sample[j] for sample in batches]).pin_memory().cuda(non_blocking=True);parts[j].append(encode(x))
                if (s+32)%1024==0:print(kind,'ALL_LEVELS',levels,min(s+32,len(IDS)),round(time.monotonic()-start),flush=True)
            for level,part in zip(levels,parts):save_array(OUT/f'{kind}_{level:g}.npy',torch.cat(part).cpu().numpy())
            print(kind,'DONE_ALL_LEVELS',round(time.monotonic()-start),flush=True)
        if kind=='biovil':noise=np.load(cache/'image_noise.npy')
        else:
            from data.noise import uniform
            raw=(uniform(np.random.default_rng(0),(1000,224,224),'nih')[...,0]*255).astype(np.uint8);parts=[]
            for s in range(0,1000,64):
                x=torch.from_numpy(raw[s:s+64]).float().unsqueeze(1).expand(-1,3,-1,-1).cuda();parts.append(encode((x-101.48761)/83.43944))
            noise=torch.cat(parts).cpu().numpy()
    r=unit(unit(clean.astype(float)).mean(0));b=unit(unit(noise.astype(float)).mean(0));g=r@b
    np.savez(OUT/f'{kind}_fixed.npz',r=r,b=b,image_ids=IDS,levels=LEVELS)
    text=unit(prompts['texts'].astype(float));delta=text[:14]-text[14:];y=prompts['labels'];base=unit(clean.astype(float))@delta.T
    end=unit(np.load(OUT/f'{kind}_1.npy').astype(float));rows=[]
    basis=np.stack([r,(b-g*r)/np.sqrt(1-g*g)],axis=1)
    boundary=(np.linalg.norm(delta@basis,axis=1)/np.linalg.norm(delta,axis=1))**2
    for level in LEVELS:
        u=unit((clean if level==0 else np.load(OUT/f'{kind}_{level:g}.npy')).astype(float));c=u@r;n=u@b
        alpha=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g);v=u-alpha[:,None]*r-beta[:,None]*b;length=np.linalg.norm(v,axis=1)
        terms=np.stack([alpha[:,None]*(r@delta.T),beta[:,None]*(b@delta.T),v@delta.T]);score=u@delta.T
        assert np.max(abs(terms.sum(0)-score))<1e-10
        row=dict(level=level,cos_noise=n.mean(),cos_own_endpoint=np.einsum('ij,ij->i',u,end).mean(),alpha_mean=alpha.mean(),beta_mean=beta.mean(),residual_mean=length.mean(),macro_auc=roc_auc_score(y,score,average='macro'),sign_keep=((score>=0)==(base>=0)).mean(),score_rms=np.sqrt(np.mean(score**2)))
        for j,name in enumerate(['mean','noise','residual']):row[name+'_term_mean']=terms[j].mean();row[name+'_term_rms']=np.sqrt(np.mean(terms[j]**2))
        rows.append(row)
        np.savez(OUT/f'{kind}_coordinates_{level:g}.npz',alpha=alpha,beta=beta,residual_norm=length,score_terms=terms)
    info=dict(model=kind,noise_R=float(np.linalg.norm(unit(noise.astype(float)).mean(0))),gamma=float(g),endpoint_R=float(np.linalg.norm(end.mean(0))),endpoint_mean_cos_fixed_noise=float(unit(end.mean(0))@b),boundary_plane_energy=boundary.tolist(),rows=rows)
    (OUT/f'{kind}_summary.json').write_text(json.dumps(info,indent=2));print(json.dumps(info),flush=True)

if __name__=='__main__':
    for kind in ['chexzero','biovil']:run(kind)
