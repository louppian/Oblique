from . import ROOT

def load(model_name, device='cuda', **kwargs):
    import open_clip
    if 'SigLIP' in model_name:
        from .siglip import load
        return load(model_name,device,**kwargs)
    weight=kwargs.pop('pretrained',str(ROOT/'ckpt'/f'{model_name}.pt'))
    model,_,transform=open_clip.create_model_and_transforms(model_name,pretrained=weight,device=device,force_quick_gelu=True,load_weights_only=False,**kwargs)
    return model.eval(),transform,open_clip.get_tokenizer(model_name)


def load_openai(checkpoint,device='cuda'):
    import clip
    model,transform=clip.load(str(checkpoint),device=device,jit=False)
    return model.eval(),transform,clip.tokenize
