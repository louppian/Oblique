from . import ROOT

def validation(transform=None):
    from torchvision.datasets import ImageFolder
    path=ROOT/'data/imagenet/val'
    if not path.is_dir(): raise FileNotFoundError(path)
    data=ImageFolder(path,transform=transform)
    if len(data)!=50000 or len(data.classes)!=1000: raise ValueError('Expected ImageNet validation: 50,000 images, 1,000 classes')
    return data
