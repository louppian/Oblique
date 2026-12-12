"""Independent uniform input noise, separated by domain and encoder protocol."""
from pathlib import Path
import sys,json
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.embedding_cache import save_array,collect
sys.path.insert(0,str(ROOT/'code'))
from data.noise import uniform,rgb,channels

def clip_noise_path(model,dataset):
    suffix='_gray' if channels(dataset)==1 else ''
    return ROOT/'cache/clip'/('decomposition_noise_'+model.lower()+suffix)/'image_noise.npy'

def clip_noise(model_name,dataset):
    import torch
    from models.clip import load
    path=clip_noise_path(model_name,dataset)
    if path.exists():return np.load(path)
    model_name={'vit-l-14':'ViT-L-14','vit-b-16':'ViT-B-16','vit-b-16-siglip':'ViT-B-16-SigLIP'}.get(model_name,model_name)
    model,_,_=load(model_name);model.requires_grad_(False)
    mean=[.5]*3 if 'SigLIP' in model_name else [.48145466,.4578275,.40821073]
    std=[.5]*3 if 'SigLIP' in model_name else [.26862954,.26130258,.27577711]
    mean=torch.tensor(mean,device='cuda')[None,:,None,None];std=torch.tensor(std,device='cuda')[None,:,None,None]
    rng=np.random.default_rng(np.random.SeedSequence([0,1101]))
    def encode(start):
        pixels=rgb(uniform(rng,(min(32,1000-start),224,224),dataset))
        x=torch.from_numpy(pixels).permute(0,3,1,2).cuda()
        return model.encode_image((x-mean)/std,normalize=True)
    with torch.inference_mode(),torch.autocast('cuda'):result=collect(range(0,1000,32),encode)
    save_array(path,result)
    path.with_suffix('.json').write_text(json.dumps(dict(model=model_name,noise='uniform',channels=channels(dataset),seed=[0,1101],size=[224,224],count=1000),indent=2))
    return result
