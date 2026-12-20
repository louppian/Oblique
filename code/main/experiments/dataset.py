"""Model order, finding sets and paired prompts for the main analysis."""
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent))
from dataloader import nih

MODELS=['chexzero','biovil','biovil-t','cxr-clip-r50','cxr-clip-swint']
MIMIC=['Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
       'Fracture','Lung Lesion','Lung Opacity','Pleural Effusion','Pleural Other',
       'Pneumonia','Pneumothorax','Support Devices']
CLASSES={'mimic_test':MIMIC,'nih_test':nih.NIH_CLASSES}
TRAIN='mimic_train'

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
