import numpy as np
from . import ROOT

NIH_CLASSES = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia']


def ids(split='test'):
    return np.array((ROOT/f'data/NIH/{split}_list.txt').read_text().splitlines())

def paths(root=None):
    return {p.name:p for p in (root or ROOT/'data/NIH').glob('images_*/images/*.png')}

def metadata(root=None):
    import pandas as pd
    table=pd.read_csv((root or ROOT/'data/NIH')/'Data_Entry_2017.csv')
    table['Image Index']=table['Image Index'].astype(str).str.strip()
    return table.set_index('Image Index')


def labels(image_ids,include_no_finding=True,root=None):
    rows=metadata(root).loc[image_ids,'Finding Labels']
    names=NIH_CLASSES+(['No Finding'] if include_no_finding else [])
    return np.array([[name in s.replace('_',' ').split('|') for name in names] for s in rows])


TERMS300=['atelectasis', 'cardiomegaly', 'pleural effusion', 'infiltration', 'lung mass', 'lung nodule', 'pneumonia', 'pneumothorax', 'pulmonary consolidation', 'pulmonary edema', 'pulmonary emphysema', 'fibrosis', 'pleural thickening', 'hernia']

POS=['There is {x}.', 'There is evidence of {x}.', 'The image shows {x}.', '{X} is present.', 'The image shows evidence of {x}.', 'Signs of {x} are observed.', 'An image with {x}.', '{X} is seen in the image.', 'The image is positive for {x}.', '{X} is detected in the image.']
NEG=['There is no {x}.', 'There is no evidence of {x}.', 'The image shows no {x}.', 'No {x} is present.', 'The image shows no evidence of {x}.', 'No signs of {x} are observed.', 'An image without {x}.', 'No {x} is seen in the image.', 'The image is negative for {x}.', '{X} is not detected in the image.']
NO_FINDING=['There is no finding.', 'There is no evidence of abnormal findings.', 'The image shows no abnormal findings.', 'No abnormal findings is present.', 'The image shows no evidence of abnormal findings.', 'No signs of abnormal findings are observed.', 'An image without abnormal findings.', 'No abnormal findings is seen in the image.', 'The image is negative for abnormal findings.', 'Abnormal findings is not detected in the image.', 'There is a finding.', 'There is evidence of abnormal findings.', 'The image shows abnormal findings.', 'Abnormal findings is present.', 'The image shows evidence of abnormal findings.', 'Signs of abnormal findings are observed.', 'An image with abnormal findings.', 'Abnormal findings is seen in the image.', 'The image is positive for abnormal findings.', 'Abnormal findings is detected in the image.']

def prompts300():
    result=[]
    for polarity,templates in enumerate((POS,NEG)):
        result.extend(template.format(x=term,X=term.capitalize()) for term in TERMS300 for template in templates)
        result.extend(NO_FINDING[polarity*10:(polarity+1)*10])
    return result
