"""Official MedKLIP checkpoint, frozen text encoder and embedding access."""
from pathlib import Path
import importlib.util, json, sys, os
os.environ['USE_TF']='0'
import torch
from transformers import BertConfig, BertModel, BertTokenizer
ROOT=Path(__file__).resolve().parents[2]

def load_model():
    source=ROOT/'third_party/MedKLIP/Sample_zero-shot_Classification_CXR14/models'
    spec=importlib.util.spec_from_file_location('medklip_official',source/'__init__.py',submodule_search_locations=[str(source)])
    if not (source/'__init__.py').exists():
        import types
        package=types.ModuleType('medklip_official');package.__path__=[str(source)];sys.modules['medklip_official']=package
    else:
        package=importlib.util.module_from_spec(spec);sys.modules[spec.name]=package;spec.loader.exec_module(package)
    from medklip_official.model_MedKLIP import MedKLIP
    path=ROOT/'ckpt/MedKLIP/Bio_ClinicalBERT'
    tokenizer=BertTokenizer.from_pretrained(str(path))
    bert=BertModel(BertConfig.from_pretrained(str(path)))
    state=torch.load(path/'pytorch_model.bin',map_location='cpu',weights_only=True)
    state={k.removeprefix('bert.').replace('gamma','weight').replace('beta','bias'):v for k,v in state.items() if not k.startswith('cls.')}
    bert.load_state_dict(state,strict=True);bert.cuda().eval()
    book=json.loads((ROOT/'third_party/MedKLIP/Sample_zero-shot_Classification_CXR14/observation explanation.json').read_text())
    tokens=tokenizer(list(book.values()),padding='max_length',truncation=True,max_length=64,return_tensors='pt').to('cuda')
    original=MedKLIP._get_bert_basemodel
    MedKLIP._get_bert_basemodel=lambda *args,**kwargs:bert
    try:model=MedKLIP(dict(d_model=256,res_base_model='resnet50',H=4,N=4,dropout=.1,attribute_set_size=2,text_encoder=str(path)),tokens)
    finally:MedKLIP._get_bert_basemodel=original
    checkpoint=torch.load(ROOT/'ckpt/MedKLIP/checkpoint_final.pth',map_location='cpu',weights_only=True)
    model.load_state_dict({k.removeprefix('module.'):v for k,v in checkpoint['model'].items()},strict=True)
    model.text_encoder=bert
    model.tokenizer=tokenizer
    model.cuda().eval().requires_grad_(False)
    return model,['pneumonia' if n=='eumonia' else n for n in book]
