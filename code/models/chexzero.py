import sys
import numpy as np
from PIL import Image
from . import ROOT

def load(device='cuda'):
    import torch
    from importlib.util import spec_from_file_location,module_from_spec
    path=ROOT/'third_party/CheXzero/model.py'
    spec=spec_from_file_location('oblique_chexzero_model',path);module=module_from_spec(spec);spec.loader.exec_module(module)
    return module.build_model(torch.load(ROOT/'ckpt/CheXzero/best_64_0.0001_original_35000_0.864.pt',map_location='cpu',weights_only=True)).to(device).eval()

def tokenize(prompts,context_length=77):
    import torch
    sys.path.insert(0,str(ROOT/'third_party/CheXzero'))
    from simple_tokenizer import SimpleTokenizer
    tokenizer=SimpleTokenizer();tokens=torch.zeros(len(prompts),context_length,dtype=torch.long)
    for i,p in enumerate(prompts):
        ids=[tokenizer.encoder['<|startoftext|>']]+tokenizer.encode(str(p))+[tokenizer.encoder['<|endoftext|>']]
        tokens[i,:len(ids)]=torch.tensor(ids)
    return tokens

def preprocess(raw,resolution=224):
    import torch
    from torchvision.transforms.functional import resize
    from torchvision.transforms import InterpolationMode
    im=Image.fromarray(raw.astype(np.uint8));ratio=320/max(im.size);size=tuple(int(s*ratio) for s in im.size)
    im=im.resize(size,Image.Resampling.LANCZOS);pad=Image.new('L',(320,320));pad.paste(im,((320-size[0])//2,(320-size[1])//2))
    x=torch.from_numpy(np.array(pad,dtype=np.float32)).unsqueeze(0).expand(3,-1,-1)
    x=(x-101.48761)/83.43944
    return resize(x,[resolution,resolution],InterpolationMode.BICUBIC,antialias=True) if resolution!=320 else x


def sweep_pixels(raw):
    import torch
    from torchvision.transforms import functional as TF,InterpolationMode
    im=Image.fromarray(raw.astype(np.uint8));ratio=320/max(im.size)
    im=im.resize(tuple(int(s*ratio) for s in im.size),Image.Resampling.LANCZOS)
    pad=Image.new('L',(320,320));pad.paste(im,((320-im.width)//2,(320-im.height)//2))
    x=torch.from_numpy(np.array(pad)).unsqueeze(0).float()
    return TF.resize((x-101.48761)/83.43944,[224,224],InterpolationMode.BICUBIC,antialias=True)
