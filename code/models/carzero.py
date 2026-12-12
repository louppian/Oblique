"""CARZero checkpoint loading shared by global and cross-attention encoders."""
import sys,os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from . import ROOT
def load_configured(cfg,device,initialize_backbone=True,strict=False):
    """1_extract_embeddings.py의 load_zeroshot_model과 같은 절차."""
    import torch
    import pandas as pd
    from easydict import EasyDict
    from pathlib import Path
    repo = next((p for p in [cfg.carzero_project, cfg.carzero_project / 'Bi-MCQ'] if (p / 'CARZero/CARZero.py').is_file()), None)
    if repo is None:
        raise FileNotFoundError('CARZero source not found under carzero_project.')
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from CARZero import builder
    from CARZero.models import transformer_backbones
    original_load_weight = transformer_backbones.load_weight

    def load_pretrain(model, path):
        resolved = cfg.carzero_weight_root / Path(path).name
        weights = torch.load(str(resolved if resolved.is_file() else path), map_location='cpu', weights_only=False)
        model.load_state_dict(transformer_backbones.update_weights(model, weights['state_dict']))
        return model
    prev = Path.cwd()
    try:
        os.chdir(cfg.carzero_weight_root)
        ckpt = torch.load(str(cfg.carzero_weight_root / cfg.carzero_ckpt), map_location='cpu', weights_only=False)
        transformer_backbones.load_weight = load_pretrain if initialize_backbone else lambda model,path:model
        try:
            model = builder.build_CARZero_dqn_wo_self_atten_mlp_gl_model(EasyDict(ckpt['hyper_parameters']))
        finally:
            transformer_backbones.load_weight = original_load_weight
        expected = model.state_dict()
        fixed = {}
        for (k, v) in ckpt['state_dict'].items():
            new_key = k
            for prefix in ['CARZero_model.', 'CARZero.']:
                if k.startswith(prefix):
                    new_key = k[len(prefix):]
                    break
            if new_key in expected:
                fixed[new_key] = v
        missing = set(expected) - set(fixed)
        if missing:
            groups = pd.Series(['.'.join(k.split('.')[:2]) for k in missing]).value_counts()
            print(f'  [WARN] CARZero: {len(missing)} keys missing (strict=False): ' + ', '.join((f'{g} ({n})' for (g, n) in groups.items())))
        model.load_state_dict(fixed, strict=strict or not missing)
    finally:
        os.chdir(prev)
    return model.to(device).eval()

def load_model(device='cuda'):
    from .encoders import Config
    from dataclasses import replace
    cfg=replace(Config(),carzero_project=ROOT/'third_party',carzero_ckpt='CARZero_best_model.ckpt')
    return load_configured(cfg,device,initialize_backbone=False,strict=True).requires_grad_(False)
