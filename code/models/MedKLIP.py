from . import ROOT


def load_image(device='cuda'):
    import torch
    from torchvision.models import resnet50

    class ImageEncoder(torch.nn.Module):
        # Official image_encoder: res_features -> res_l1 -> ReLU -> res_l2.
        def __init__(self):
            super().__init__()
            self.res_features = torch.nn.Sequential(*list(resnet50(weights=None).children())[:-3])
            self.res_l1 = torch.nn.Linear(1024, 1024)
            self.res_l2 = torch.nn.Linear(1024, 256)

        def forward(self, x):
            x = self.res_features(x).flatten(2).transpose(1, 2)
            return self.res_l2(self.res_l1(x).relu()).mean(1)

    model = ImageEncoder()
    state = torch.load(ROOT/'ckpt/MedKLIP/checkpoint_final.pth', map_location='cpu', weights_only=True, mmap=True)['model']
    weights = {k.removeprefix('module.'): v for k, v in state.items() if k.removeprefix('module.').startswith(('res_features.', 'res_l1.', 'res_l2.'))}
    model.load_state_dict(weights, strict=True)
    return model.float().to(device).eval().requires_grad_(False)
