import sys
from . import ROOT
sys.path.insert(0,str(ROOT/'third_party/BioViL'))

def load_image(device='cuda'):
    from health_multimodal.image.model.model import ImageModel
    return ImageModel('resnet50',128,pretrained_model_path=ROOT/'ckpt/BioViL/biovil_image_resnet50_proj_size_128.pt').to(device).eval()

def load_text(device='cuda'):
    from health_multimodal.text.model.modelling_cxrbert import CXRBertModel
    return CXRBertModel.from_pretrained(str(ROOT/'ckpt/BioViL'),local_files_only=True).to(device).eval()

def tokenize(prompts):
    from transformers import BertTokenizer
    return BertTokenizer.from_pretrained(str(ROOT/'ckpt/BioViL'),local_files_only=True)(list(map(str,prompts)),padding=True,truncation=True,max_length=512,return_tensors='pt')
