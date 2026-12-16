from .CARZero import load_backbone


def load_image(device='cuda'):
    return load_backbone('Bi-EDL/CARZero', 'Bi-EDL/Bi-EDL_best_model.ckpt', device)
