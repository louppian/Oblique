import numpy as np
from . import ROOT

NIH_CLASSES = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia']

NIH_TERMS = ['Atelectasis', 'Cardiomegaly', 'Pleural Effusion', 'Pulmonary Infiltration', 'Pulmonary Mass', 'Lung Nodule', 'Pneumonia', 'Pneumothorax', 'Pulmonary Consolidation', 'Pulmonary Edema', 'Pulmonary Emphysema', 'Fibrosis', 'Pleural Thickening', 'Hernia']

TEMPLATES = [('There is {x}.', 'There is no {x}.'), ('{X} is present.', 'No {x} is present.'), ('An image with {x}.', 'An image without {x}.'), ('There is evidence of {x}.', 'There is no evidence of {x}.'), ('The image shows {x}.', 'The image shows no {x}.'), ('{X} is seen in the image.', 'No {x} is seen in the image.'), ('Signs of {x} are observed.', 'No signs of {x} are observed.'), ('The image shows evidence of {x}.', 'The image shows no evidence of {x}.'), ('{X} is detected in the image.', '{X} is not detected in the image.'), ('The image is positive for {x}.', 'The image is negative for {x}.')]

def sentence(template: str, term: str) -> str:
    x = term.lower()
    return template.replace('{X}', x[:1].upper() + x[1:]).replace('{x}', x)

def nih_prompts(polarity: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """(문장, 질환 index, 템플릿 index). polarity: 'pos' 또는 'neg'."""
    k = 0 if polarity == 'pos' else 1
    (texts, d_idx, l_idx) = ([], [], [])
    for (d, term) in enumerate(NIH_TERMS):
        for (l, pair) in enumerate(TEMPLATES):
            texts.append(sentence(pair[k], term))
            d_idx.append(d)
            l_idx.append(l)
    return (texts, np.asarray(d_idx), np.asarray(l_idx))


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


def cache_ids(root=None):
    import pandas as pd
    root=root or ROOT/'data/NIH'
    return (pd.read_csv(root/'NIH_test_data.csv')['Image Index'].astype(str).str.strip().tolist()
            if (root/'NIH_test_data.csv').is_file() else (root/'test_list.txt').read_text().splitlines())


def inputs(prompt_count=280):
    names=cache_ids();files=paths();texts=[];text_ids=[];disease=[];template=[];polarity=[]
    for sign in ('pos','neg'):
        prompts,ds,ts=nih_prompts(sign)
        texts.extend(prompts);disease.extend(ds);template.extend(ts);polarity.extend([sign]*len(prompts))
        text_ids.extend(f'{sign}_{d}_{t}' for d,t in zip(ds,ts))
    if prompt_count==300:
        texts=prompts300();disease=list(np.tile(np.repeat(np.arange(15),10),2));template=list(np.tile(np.arange(10),30));polarity=['pos']*150+['neg']*150
        text_ids=[f'{s}_{d}_{t}' for s,d,t in zip(polarity,disease,template)]
    elif prompt_count!=280:raise ValueError(prompt_count)
    return ([files[n] for n in names],names,texts,text_ids,dict(labels=labels(names,prompt_count==300).astype(np.uint8)),dict(disease=disease,template=template,polarity=polarity))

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
