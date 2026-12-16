from . import ROOT


def load_image(device='cuda', variant='ViT-B-32'):
    import clip
    model, _ = clip.load(str(ROOT/'ckpt/CLIP'/f'{variant}.pt'), device=device, jit=False)
    return model.visual.float().eval().requires_grad_(False)


def load_openclip(device='cuda'):
    import open_clip
    folder = ROOT/'ckpt/CLIP/models--timm--vit_base_patch32_clip_224.openai'
    revision = (folder/'refs/main').read_text().strip()
    model = open_clip.create_model('ViT-B-32-quickgelu', pretrained=str(folder/'snapshots'/revision/'open_clip_model.safetensors'), device=device)
    return model.visual.float().eval().requires_grad_(False)
