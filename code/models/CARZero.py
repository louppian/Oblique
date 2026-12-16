from . import ROOT


def load_backbone(source, checkpoint, device):
    import torch
    from importlib.util import spec_from_file_location, module_from_spec
    spec = spec_from_file_location('_oblique_'+source.replace('/', '_').replace('-', '_'), ROOT/'third_party'/source/'models/transformer_backbones.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    # The complete image weights below replace the source's M3AE initialization.
    module.load_weight = lambda model, path: model
    model = module.mrm_vit_b16()
    state = torch.load(ROOT/'ckpt'/checkpoint, map_location='cpu', weights_only=False, mmap=True)
    cfg = state['hyper_parameters']['model']['vision']
    if cfg['base'] != 'transformer' or cfg['model_name'] != 'vit_b_16':
        raise ValueError(f'Unexpected image backbone: {cfg}')
    weights = {k.split('img_encoder.model.', 1)[1]: v for k, v in state['state_dict'].items() if 'img_encoder.model.' in k}
    model.load_state_dict(weights, strict=True)
    return model.float().to(device).eval().requires_grad_(False)


def load_image(device='cuda'):
    return load_backbone('CARZero', 'CARZero/CARZero_best_model.ckpt', device)
