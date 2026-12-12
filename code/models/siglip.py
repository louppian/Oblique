from . import ROOT

def load(model_name='ViT-B-16-SigLIP',device='cuda',**kwargs):
    import open_clip
    from open_clip.tokenizer import HFTokenizer
    folder=ROOT/'ckpt'/model_name
    model,_,transform=open_clip.create_model_and_transforms(model_name,pretrained=str(folder/'open_clip_pytorch_model.bin'),device=device,**kwargs)
    return model.eval(),transform,HFTokenizer(str(folder),context_length=64,clean='canonicalize')
