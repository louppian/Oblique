from io import BytesIO
from zipfile import ZipFile
from . import ROOT

DIRECTORY=ROOT/'data/mimic-cxr-jpg-2.1.0-archives'
COLUMNS=('subject_id','study_id','dicom_id','image_path','report','split','metadata')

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
