from .CARZero import load_backbone


def load_image(device='cuda'):
    return load_backbone('BI_MCQ/CARZero', 'BI_MCQ/BiMCQ_CARZero_best_model.ckpt', device)
