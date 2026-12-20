from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import NamedTuple
from io import BytesIO
from zipfile import ZipFile
from . import ROOT

DIRECTORY=ROOT/'data'/'mimic-cxr-jpg-2.1.0-archives'
if not DIRECTORY.is_dir() and (ROOT.parent/DIRECTORY.name).is_dir():
    DIRECTORY=ROOT.parent/DIRECTORY.name
COLUMNS=('subject_id','study_id','dicom_id','image_path','report','split','metadata')

_group_lock=Lock()

@lru_cache(maxsize=2)
def _group(path,group):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as file:
        return file.read_row_group(group,columns=['dicom_id','jxl'])

class ImageRow(NamedTuple):
    path: Path
    group: int
    row: int
    dicom_id: str

    def open_image(self):
        """Provide a grayscale 1024-square source for utils.3_preprocess.read_batch."""
        import imagecodecs
        from PIL import Image
        with _group_lock:
            data=_group(self.path,self.group)
        if data['dicom_id'][self.row].as_py()!=self.dicom_id:
            raise ValueError(f'MIMIC image index mismatch at {self.path.name}/{self.group}/{self.row}')
        raw=imagecodecs.jpegxl_decode(data['jxl'][self.row].as_py())
        im=Image.fromarray(raw).convert('L')
        return im if im.size==(1024,1024) else im.resize((1024,1024),Image.Resampling.LANCZOS)

def index():
    """Read only metadata, preserving physical row positions for JXL retrieval."""
    import json
    import pyarrow.parquet as pq
    result={key:{} for key in ('train','validate','test')}
    for part in range(10,20):
        path=DIRECTORY/f'p{part}-jxl.parquet'
        with pq.ParquetFile(path) as file:
            offsets=[0]
            for g in range(file.num_row_groups):
                offsets.append(offsets[-1]+file.metadata.row_group(g).num_rows)
            pos=g=0
            for batch in file.iter_batches(columns=['split','metadata'],batch_size=4096):
                for split,meta in zip(*[c.to_pylist() for c in batch.columns]):
                    while pos>=offsets[g+1]: g+=1
                    row=pos-offsets[g]
                    pos+=1
                    m=json.loads(meta)
                    if m.get('ViewPosition') not in ('AP','PA'):continue
                    uid=m['dicom_id']
                    if uid in result[split]:raise ValueError('Duplicate MIMIC dicom_id')
                    result[split][uid]=(ImageRow(path,g,row,uid),int(m['study_id']))
    return result

def paths(split):
    return {uid:r for uid,(r,_) in index()[split].items()}

def labels():
    import pandas as pd
    with ZipFile(DIRECTORY/'metadata.zip') as archive:
        with archive.open('jpg/mimic-cxr-jpg-2.1.0/mimic-cxr-2.0.0-chexpert.csv.gz') as f:
            return pd.read_csv(f,compression='gzip',index_col='study_id').eq(1)

def batches(split=None,columns=COLUMNS):
    """Stream stored rows; request jxl explicitly to include encoded images."""
    import pyarrow.parquet as pq
    import pyarrow.compute as pc
    if split not in (None,'train','validate','test'): raise ValueError(split)
    selected=list(dict.fromkeys([*columns,*(['split'] if split else [])]))
    for path in sorted(DIRECTORY.glob('p*-jxl.parquet')):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64,columns=selected):
            if split: batch=batch.filter(pc.equal(batch.column('split'),split))
            if batch.num_rows: yield batch.select(list(columns))

def image(part,row):
    """Decode one physical parquet row; part is p10 through p19."""
    import pyarrow.parquet as pq
    import imagecodecs
    from PIL import Image
    if part not in {f'p{i}' for i in range(10,20)}: raise ValueError(part)
    file=pq.ParquetFile(DIRECTORY/f'{part}-jxl.parquet')
    if row<0 or row>=file.metadata.num_rows: raise IndexError(row)
    for group in range(file.num_row_groups):
        size=file.metadata.row_group(group).num_rows
        if row<size:
            encoded=file.read_row_group(group,columns=['jxl']).column('jxl')[row].as_py()
            return Image.fromarray(imagecodecs.jpegxl_decode(encoded))
        row-=size

def official_split():
    import pandas as pd
    with ZipFile(DIRECTORY/'metadata.zip') as archive:
        return pd.read_csv(BytesIO(archive.read('jpg/mimic-cxr-jpg-2.1.0/mimic-cxr-2.0.0-split.csv.gz')),compression='gzip')
