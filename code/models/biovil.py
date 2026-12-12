import sys
from functools import lru_cache
from PIL import Image
from . import ROOT
sys.path.insert(0,str(ROOT/'third_party/biovil_runtime'))

def load_image(device='cuda'):
    from health_multimodal.image.model.model import ImageModel
    return ImageModel('resnet50',128,pretrained_model_path=ROOT/'ckpt/BioViL/biovil_image_resnet50_proj_size_128.pt').to(device).eval()

def load_text(device='cuda'):
    from health_multimodal.text.model.modelling_cxrbert import CXRBertModel
    return CXRBertModel.from_pretrained(str(ROOT/'ckpt/BioViL'),local_files_only=True).to(device).eval()

def tokenize(prompts):
    from transformers import BertTokenizer
    return BertTokenizer.from_pretrained(str(ROOT/'ckpt/BioViL'),local_files_only=True)(list(map(str,prompts)),padding=True,return_tensors='pt')

@lru_cache(maxsize=1)
def transform():
    from health_multimodal.image.data.transforms import create_chest_xray_transform_for_inference
    return create_chest_xray_transform_for_inference(512,480)

def preprocess(raw):
    from health_multimodal.image.data.io import remap_to_uint8
    return transform()(Image.fromarray(remap_to_uint8(raw)).convert('L'))


def sweep_pixels(raw):
    import numpy as np,torch
    from torchvision.transforms import functional as TF
    from health_multimodal.image.data.io import remap_to_uint8
    im=TF.center_crop(TF.resize(Image.fromarray(remap_to_uint8(raw)).convert('L'),512),480)
    return torch.from_numpy(np.array(im)).unsqueeze(0).float().div(255)
