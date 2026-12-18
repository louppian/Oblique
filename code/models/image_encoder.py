from functools import partial
from . import BioViL_T, CXR_CLIP
from . import CheXzero, BioViL, CLIP, SigLIP, CARZero, BI_MCQ, Bi_EDL, MedKLIP

MODELS = {
    'CheXzero': (224, 512, CheXzero.load_image),
    'BioViL': (480, 128, BioViL.load_image),
    'BioViL-T': (448, 128, BioViL_T.load_image),
    'CXR-CLIP-R50': (224, 512, partial(CXR_CLIP.load_image,variant='CXR-CLIP-R50')),
    'CXR-CLIP-SwinT': (224, 512, partial(CXR_CLIP.load_image,variant='CXR-CLIP-SwinT')),
    'CLIP': (224, 512, CLIP.load_image),
    'CLIP-ViT-B-16': (224, 512, partial(CLIP.load_image, variant='ViT-B-16')),
    'CLIP-ViT-B-32': (224, 512, CLIP.load_image),
    'CLIP-ViT-L-14': (224, 768, partial(CLIP.load_image, variant='ViT-L-14')),
    'CLIP-ViT-L-14-336px': (336, 768, partial(CLIP.load_image, variant='ViT-L-14-336px')),
    'CLIP-OpenCLIP-ViT-B-32': (224, 512, CLIP.load_openclip),
    'SigLIP': (224, 768, SigLIP.load_image),
    'CARZero': (224, 768, CARZero.load_image),
    'BI_MCQ': (224, 768, BI_MCQ.load_image),
    'Bi-EDL': (224, 768, Bi_EDL.load_image),
    'MedKLIP': (224, 256, MedKLIP.load_image),
}
SIZES = {name: spec[0] for name, spec in MODELS.items()}
DIMS = {name: spec[1] for name, spec in MODELS.items()}


def canonical(model):
    for name in MODELS:
        if name.lower() == model.lower(): return name
    raise ValueError(f'Unknown image encoder: {model}')

def load_encoder(model, device='cuda'):
    model = canonical(model)
    net = MODELS[model][2](device=device).float().eval().requires_grad_(False)
    def encode(x):
        from torch.nn.functional import normalize
        import torch
        with torch.autocast(x.device.type,dtype=torch.float16,enabled=x.is_cuda):
            features = net(x)
        if model in ('BioViL','BioViL-T'): features = features.projected_global_embedding
        elif model in ('CARZero', 'BI_MCQ', 'Bi-EDL'): features = features[0]
        if features.ndim != 2 or features.shape[1] != DIMS[model]:
            raise ValueError(f'{model}: unexpected embedding shape {features.shape}')
        return normalize(features.float(),dim=-1)
    return encode
