from . import ROOT


def load_image(device='cuda'):
    import open_clip
    model = open_clip.create_model('ViT-B-16-SigLIP', pretrained=str(ROOT/'ckpt/SigLIP/ViT-B-16-SigLIP/open_clip_pytorch_model.bin'), device=device)
    return model.visual.float().eval().requires_grad_(False)
