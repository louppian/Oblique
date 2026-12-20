import json
from io import BytesIO
from PIL import Image
from torch.utils.data import Dataset
from . import ROOT

class CifarParquet(Dataset):
    def __init__(self,path,transform=None):
        import pyarrow.parquet as pq
        table=pq.read_table(path)
        self.data,self.transform=table.to_pydict(),transform
        self.label='fine_label' if 'fine_label' in self.data else 'label'
        self.classes=json.loads(table.schema.metadata[b'huggingface'])['info']['features'][self.label]['names']
        self.classes=['crab' if c=='cra' else c for c in self.classes]

    def __len__(self): return len(self.data[self.label])

    def __getitem__(self,i):
        image=Image.open(BytesIO(self.data['img'][i]['bytes'])).convert('RGB')
        return (self.transform(image) if self.transform else image),self.data[self.label][i]

def load(name='cifar10',transform=None):
    if name not in ('cifar10','cifar100'): raise ValueError(name)
    return CifarParquet(ROOT/f'data/cifar/{name}_test.parquet',transform)
