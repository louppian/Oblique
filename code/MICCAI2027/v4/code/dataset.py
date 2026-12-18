"""V4 cohorts. Image order is fixed by archive, row group and row."""
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent.parent))
from data import nih, mimic_cxr

MODELS=['chexzero','biovil','biovil-t','cxr-clip-r50','cxr-clip-swint']
MIMIC=['Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
       'Fracture','Lung Lesion','Lung Opacity','Pleural Effusion','Pleural Other',
       'Pneumonia','Pneumothorax','Support Devices']
CLASSES={'mimic_test':MIMIC,'nih_test':nih.NIH_CLASSES}
DISPLAY={'mimic_test':'MIMIC-CXR','nih_test':'NIH'}

def prompts(dataset):
    if dataset=='nih_test':return nih.prompts300()
    terms=dict(zip(nih.NIH_CLASSES,nih.TERMS300))
    terms['Pleural Other']='other pleural abnormality'
    result=[]
    for polarity,templates in enumerate((nih.POS,nih.NEG)):
        for name in CLASSES[dataset]:
            term=terms.get(name,name.lower())
            result.extend(t.format(x=term,X=term.capitalize()) for t in templates)
        result.extend(nih.NO_FINDING[10*polarity:10*(polarity+1)])
    return result

def cohort(dataset,index=None):
    if dataset=='nih_test':
        ids=nih.ids()
        return ids,nih.labels(ids).astype(bool),None
    if dataset not in ('mimic_train','mimic_test'):raise ValueError(dataset)
    records=(index or mimic_cxr.index())[dataset.split('_')[1]]
    rows,studies=zip(*records.values())
    labels=mimic_cxr.labels()[MIMIC+['No Finding']].reindex(studies,fill_value=False).to_numpy()
    expected=(237972,442664) if dataset=='mimic_train' else (3403,7459)
    if (len(rows),labels.sum())!=expected:raise ValueError(f'Check {dataset} cohort and labels')
    return np.array(list(records)),labels,rows


TRAIN='mimic_train'
DISPLAY[TRAIN]='MIMIC Train'

def patients(ids):
    from zipfile import ZipFile
    import pandas as pd
    with ZipFile(mimic_cxr.DIRECTORY/'metadata.zip') as archive:
        with archive.open('jpg/mimic-cxr-jpg-2.1.0/mimic-cxr-2.0.0-split.csv.gz') as f:
            table=pd.read_csv(f,compression='gzip',usecols=['dicom_id','subject_id'],index_col='dicom_id')
    return table.loc[ids,'subject_id'].to_numpy()
