from pathlib import Path
import sys,ast,json,hashlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import Compose,Normalize,Resize,InterpolationMode
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/analysis/chexzero_nih_positive15/audit';OUT.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(ROOT/'third_party/CheXzero'));from model import CLIP
from simple_tokenizer import SimpleTokenizer
sys.path.insert(0,str(ROOT/'code/analysis'));from chexzero_nih_uncertainty import NIHImages
torch.set_num_threads(8)
weight=ROOT/'ckpt/CheXzero/best_64_0.0001_original_35000_0.864.pt';state=torch.load(weight,map_location='cpu',weights_only=True)
model=CLIP(embed_dim=512,image_resolution=224,vision_layers=12,vision_width=768,vision_patch_size=32,context_length=77,vocab_size=49408,transformer_width=512,transformer_heads=8,transformer_layers=12).cuda().eval().requires_grad_(False);loaded=model.load_state_dict(state,strict=True)
a=np.load(ROOT/'cache/chexzero/nih_test/embeddings.npz');evaluation=np.load(ROOT/'results/analysis/chexzero_nih_positive15/evaluation.npz');idx=np.linspace(0,len(a['images'])-1,24,dtype=int);lookup={p.name:p for p in (ROOT/'data/NIH').glob('images_*/images/*.png')};paths=[lookup[s] for s in a['image_ids'][idx]]
# Execute the official preprocessing function; bridge Pillow's renamed LANCZOS constant.
Image.ANTIALIAS=Image.Resampling.LANCZOS;tree=ast.parse((ROOT/'third_party/CheXzero/data_process.py').read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='preprocess');scope={'Image':Image};exec(compile(ast.Module(body=[node],type_ignores=[]),'official_preprocess','exec'),scope)
transform=Compose([Normalize((101.48761,)*3,(83.43944,)*3),Resize(224,interpolation=InterpolationMode.BICUBIC)])
pixels=[]
for path in paths:
    with Image.open(path) as im:arr=np.array(scope['preprocess'](im.convert('RGB')),dtype=np.float32)
    pixels.append(transform(torch.from_numpy(np.repeat(arr[None],3,axis=0))))
pixels=torch.stack(pixels);ours=torch.stack([NIHImages(paths,224)[i] for i in range(len(paths))]);pixel_error=float((pixels-ours).abs().max())
prompts=a['prompts'][:14].tolist()+['No Finding'];tok=SimpleTokenizer();tokens=torch.zeros(len(prompts),77,dtype=torch.long)
for i,s in enumerate(prompts):
    seq=[tok.encoder['<|startoftext|>']]+tok.encode(s)+[tok.encoder['<|endoftext|>']];tokens[i,:len(seq)]=torch.tensor(seq)
from open_clip import tokenize
assert torch.equal(tokens,tokenize(prompts))
with torch.inference_mode():
    xf=torch.nn.functional.normalize(model.encode_image(pixels.cuda()).float(),dim=-1).cpu().numpy();tf=torch.nn.functional.normalize(model.encode_text(tokens.cuda()).float(),dim=-1).cpu().numpy()
    from model import convert_weights
    convert_weights(model);xh=torch.nn.functional.normalize(model.encode_image(pixels.cuda()).float(),dim=-1).cpu().numpy();th=torch.nn.functional.normalize(model.encode_text(tokens.cuda()).float(),dim=-1).cpu().numpy()
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
cachedx=unit(a['images'][idx]);cachedt=unit(evaluation['texts']);reference_scores=xf@tf.T;cached_scores=cachedx@cachedt.T
diag=dict(checkpoint=str(weight),sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),strict_load=str(loaded),architecture='OpenAI CLIP ViT-B/32, 224px, 512-dimensional embeddings, 77 tokens',pixel_max_abs_error=pixel_error,tokenizer_exact_match=True,checked_images=len(idx),fp32_image_cosine_min=float(np.min(np.sum(xf*cachedx,axis=1))),fp32_text_cosine_min=float(np.min(np.sum(tf*cachedt,axis=1))),fp32_score_max_abs_error=float(np.max(abs(reference_scores-cached_scores))),fp32_top1_agreement=float(np.mean(reference_scores.argmax(1)==cached_scores.argmax(1))),full_half_image_cosine_min=float(np.min(np.sum(xh*cachedx,axis=1))),fp32_AUROC_note='This is an inference consistency audit on 24 fixed evenly spaced images, not a new full evaluation.')
assert pixel_error==0 and diag['fp32_image_cosine_min']>.999 and diag['fp32_text_cosine_min']>.999
names=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia','No Finding'];scores=evaluation['scores'];y=evaluation['labels'];pred=evaluation['prediction'];paired=np.load(ROOT/'results/analysis/chexzero_nih_uncertainty/evaluation.npz')['margin']
rows=[]
for j,name in enumerate(names):rows.append(dict(label=name,prompt=prompts[j],true_N=int(y[:,j].sum()),predicted_N=int((pred==j).sum()),mean_cosine=scores[:,j].mean(),positive_cosine_AUROC=roc_auc_score(y[:,j],scores[:,j]),positive_negative_margin_AUROC=roc_auc_score(y[:,j],paired[:,j]) if j<14 else np.nan))
pd.DataFrame(rows).to_csv(OUT/'score_diagnostics.csv',index=False,float_format='%.8g');(OUT/'implementation_checks.json').write_text(json.dumps(diag,indent=2),encoding='utf-8');print(json.dumps(diag,indent=2));print(pd.DataFrame(rows).to_string(index=False))
