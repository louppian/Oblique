import sys
from . import ROOT

def load_image(device='cuda'):
    return load(device).visual.float().eval().requires_grad_(False)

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
        ids=[tokenizer.encoder['<|startoftext|>']]+tokenizer.encode(str(p))[:context_length-2]+[tokenizer.encoder['<|endoftext|>']]
        tokens[i,:len(ids)]=torch.tensor(ids)
    return tokens
