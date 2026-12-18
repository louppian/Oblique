from . import BioViL,ROOT

TEXT=ROOT/'ckpt/BioViL-T'

def load_image(device='cuda'):
    from health_multimodal.image.model.model import ImageModel
    return ImageModel('resnet50_multi_image',128,pretrained_model_path=TEXT/'biovil_t_image_model_proj_size_128.pt').to(device).eval()

def load_text(device='cuda'):
    from health_multimodal.text.model.modelling_cxrbert import CXRBertModel
    net,info=CXRBertModel.from_pretrained(str(TEXT),local_files_only=True,output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys']:
        raise ValueError(info)
    return net.to(device).eval()

def tokenize(prompts):
    from transformers import BertTokenizer
    return BertTokenizer.from_pretrained(str(TEXT),local_files_only=True)(list(map(str,prompts)),padding=True,truncation=True,max_length=512,return_tensors='pt')
