import json
from torch.utils.data import Dataset

class CifarParquet(Dataset):
    def __init__(self, path, transform):
        import pyarrow.parquet as pq
        table = pq.read_table(path)
        self.data, self.transform = table.to_pydict(), transform
        self.label = 'fine_label' if 'fine_label' in self.data else 'label'
        metadata = json.loads(table.schema.metadata[b'huggingface'])
        self.classes = metadata['info']['features'][self.label]['names']
        self.classes = ['crab' if c == 'cra' else c for c in self.classes]
    def __len__(self): return len(self.data[self.label])
    def __getitem__(self, i):
        from PIL import Image
        from io import BytesIO
        image_key = 'img' if 'img' in self.data else 'image'
        image = Image.open(BytesIO(self.data[image_key][i]['bytes'])).convert('RGB')
        return self.transform(image), self.data[self.label][i]
