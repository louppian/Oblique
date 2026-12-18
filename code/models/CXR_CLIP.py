import torch
from torch import nn
from . import ROOT

DIR=ROOT/'ckpt/CXR-CLIP'
TEXT=DIR/'Bio_ClinicalBERT'
FILES={'CXR-CLIP-R50':'r50_m.tar','CXR-CLIP-SwinT':'swint_m.tar'}

def checkpoint(variant):
    path=DIR/FILES[variant]
    from omegaconf import DictConfig,ListConfig
    from omegaconf.nodes import AnyNode
    from omegaconf.base import ContainerMetadata,Metadata
    from collections import defaultdict
    from typing import Any
    with torch.serialization.safe_globals([DictConfig,ListConfig,AnyNode,ContainerMetadata,Metadata,defaultdict,Any,int,list,dict]):
        return torch.load(path,map_location='cpu',weights_only=True,mmap=True)["model"]

def branch(state,prefix):
    return {k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}

def projection(state,modality):
    weights=branch(state,modality+'_projection.projection.')
    layer=nn.Linear(weights['weight'].shape[1],512)
    layer.load_state_dict(weights)
    return layer

class ImageEncoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        state=checkpoint(variant)
        self.swin=variant=='CXR-CLIP-SwinT'
        if self.swin:
            from transformers import SwinConfig,SwinModel
            self.net=SwinModel(SwinConfig.from_json_file(str(DIR/'swin-tiny-patch4-window7-224/config.json')))
            self.net.load_state_dict(branch(state,'image_encoder.image_encoder.'))
            mean,std=[.5]*3,[.5]*3
        else:
            from torchvision.models import resnet50
            self.net=resnet50(weights=None)
            self.net.load_state_dict(branch(state,'image_encoder.resnet.'))
            self.net.fc=nn.Identity()
            mean,std=[.485,.456,.406],[.229,.224,.225]
        self.register_buffer('mean',torch.tensor(mean).view(1,3,1,1))
        self.register_buffer('std',torch.tensor(std).view(1,3,1,1))
        self.proj=projection(state,'image')

    def forward(self,x):
        features=self.net((x-self.mean)/self.std)
        # Official CXR-CLIP encode_image selects token zero for Swin.
        return self.proj(features.last_hidden_state[:,0] if self.swin else features)

class TextEncoder(nn.Module):
    def __init__(self,variant):
        super().__init__()
        from transformers import BertConfig,BertModel
        state=checkpoint(variant)
        self.net=BertModel(BertConfig.from_json_file(str(TEXT/'config.json')))
        weights=branch(state,'text_encoder.text_encoder.')
        weights.pop('embeddings.position_ids',None)
        self.net.load_state_dict(weights)
        self.proj=projection(state,'text')

    def get_projected_text_embeddings(self,input_ids,attention_mask):
        hidden=self.net(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        eos=attention_mask.sum(1)-1
        return nn.functional.normalize(self.proj(hidden[torch.arange(len(eos),device=eos.device),eos]).float(),dim=-1)

def load_image(device='cuda',variant='CXR-CLIP-R50'):
    return ImageEncoder(variant).to(device).eval()

def load_text(device='cuda',variant='CXR-CLIP-R50'):
    return TextEncoder(variant).to(device).eval()

def tokenize(prompts):
    from transformers import BertTokenizer
    tokenizer=BertTokenizer.from_pretrained(str(TEXT),local_files_only=True)
    return tokenizer(list(map(str,prompts)),padding=True,truncation=True,max_length=256,return_tensors='pt')
