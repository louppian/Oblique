from . import ROOT

def validation(transform):
    from torchvision.datasets import ImageFolder
    data=ImageFolder(ROOT/'data/imagenet/val',transform=transform)
    assert len(data)==50000 and len(data.classes)==1000
    assert all(c.startswith('n') and c[1:].isdigit() for c in data.classes) or data.classes==[f'{i:04d}' for i in range(1000)]
    return data
