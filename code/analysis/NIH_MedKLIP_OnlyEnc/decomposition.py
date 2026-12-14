# -*- coding: utf-8 -*-
"""MedKLIP pre-decoder projected embeddings: matched NIH test prompt comparison."""
from pathlib import Path
import os,sys,json,time
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
from data.embedding_cache import open_array,save_array,write_rows
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/utils')]
from data import nih
import three_term_decomposition as shared
CACHE=ROOT/'cache/medklip/nih_test_onlyenc'
SOURCE=ROOT/'cache/carzero/nih_crossattn_label_pairs'
NAMES=nih.NIH_CLASSES+['No Finding']

def extract():
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision import transforms
    from concurrent.futures import ThreadPoolExecutor
    from models.medklip import load_model
    from data.token_cache import uniform_tokens
    from data.noise import uniform
    CACHE.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    ids=nih.ids();assert len(ids)==25596
    p=np.load(SOURCE/'pairs.npz');meta=np.load(ROOT/'cache/carzero/nih/text.npz')
    assert np.array_equal(p['texts'],meta['texts'])
    model,_=load_model()
    def reject(*args):raise AssertionError('Pre-decoder extraction entered decoder or classifier')
    model.decoder.register_forward_pre_hook(reject);model.classifier.register_forward_pre_hook(reject)
    transform=transforms.Compose([transforms.Resize([224,224]),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    def read(path):
        with Image.open(path) as im:return transform(im.convert('RGB'))
    from data import nih
    paths=nih.paths()
    images=open_array(CACHE / 'images.npy',(len(ids), 256),dtype='float32',resume=('r+' if (CACHE / 'images.npy').exists() else 'w+')=='r+')
    progress=CACHE/'progress.json';start=json.loads(progress.read_text())['completed_images'] if progress.exists() else 0;began=time.time()
    with torch.inference_mode(),ThreadPoolExecutor(32) as pool:
        tok=model.tokenizer(list(p['texts']),padding='max_length',truncation=True,max_length=64,return_tensors='pt').to('cuda')
        assert int(tok['attention_mask'].sum(1).max())<64
        def text(tokens):return F.normalize(model.disease_embedding_layer(model.text_encoder(**tokens).last_hidden_state[:,0]),dim=-1)
        texts=text(tok).cpu().numpy()
        save_arrays(CACHE/'texts.npz',unit=texts,texts=p['texts'],disease=meta['disease'],polarity=meta['polarity'])
        save_array(CACHE/'ids.npy',ids)
        for j in range(start,len(ids),128):
            x=torch.stack(list(pool.map(read,[paths[i] for i in ids[j:j+128]]))).cuda()
            patches=model.image_encoder(x);assert patches.shape[1:]==(196,256)
            write_rows(images,slice(j,j+len(x)),patches.mean(1),normalize=True)
            if (j-start)%2048==0 or j+len(x)==len(ids):
                images.flush();progress.write_text(json.dumps(dict(completed_images=j+len(x))))
                print(f'{j+len(x)}/{len(ids)} pre-attention image embeddings; {time.time()-began:.0f}s',flush=True)
        random={k:v.clone() for k,v in tok.items()};tokens=random['input_ids'].cpu().numpy();mask=random['attention_mask'].cpu().numpy()
        body=(mask>0)&~np.isin(tokens,model.tokenizer.all_special_ids);allowed=np.setdiff1d(np.arange(len(model.tokenizer)),model.tokenizer.all_special_ids)
        tokens,_=uniform_tokens(tokens,model.tokenizer.all_special_ids,allowed,attention_mask=mask);random['input_ids']=torch.as_tensor(tokens,device='cuda')
        text_noise=text(random).cpu().numpy();rng=np.random.default_rng(0);image_noise=[]
        for j in range(0,1000,128):
            pixels=(uniform(rng,(min(128,1000-j),224,224),'nih')[...,0]*255).astype('uint8')
            x=torch.stack(list(pool.map(lambda a:transform(Image.fromarray(a).convert('RGB')),pixels))).cuda()
            image_noise.append(F.normalize(model.image_encoder(x).mean(1),dim=-1).cpu().numpy())
    save_arrays(CACHE/'noise.npz',image=np.concatenate(image_noise),text=text_noise,tokens=tokens,attention_mask=mask)
    error=max(float(abs(np.linalg.norm(a,axis=1)-1).max()) for a in [images,texts,np.concatenate(image_noise),text_noise])
    assert all(np.isfinite(a).all() for a in [images,texts,text_noise,*image_noise]) and error<1e-5
    protocol=dict(checkpoint='ckpt/MedKLIP/checkpoint_final.pth',image='image_encoder: res_l2 output (196,256), arithmetic patch mean then unit L2',text='Bio_ClinicalBERT CLS (768) -> checkpoint disease_embedding_layer (256) -> unit L2',dimension=256,images=len(ids),texts=len(texts),split='official NIH test',noise='1000 uniform grayscale images, seed 0, uint8 floor; 300 length-preserving random token texts, seed 0',reference='mean of 25596 test image units; mean of 300 text units; corresponding noise means',decoder_used=False,classifier_used=False,extra_weights=[1,1,1],unit_norm_max_error=error)
    (CACHE/'complete.json').write_text(json.dumps(protocol,indent=2));print('Pre-attention extraction complete',flush=True)

def parts(u,frame):
    r,b=frame[:2];g=r@b;c=u@r;n=u@b
    a=((c-g*n)/(1-g*g))[:,None]*r;z=((n-g*c)/(1-g*g))[:,None]*b
    return [a,z,u-a-z]

def analyze():
    ids=np.load(CACHE/'ids.npy');i=shared.unit(np.load(CACHE/'images.npy'));meta=np.load(CACHE/'texts.npz');t=shared.unit(meta['unit']);noise=np.load(CACHE/'noise.npz')
    data=[shared.analyze(i,noise['image']),shared.analyze(t,noise['text'])];ip=parts(i,data[0][2]);tp=parts(t,data[1][2])
    ir=shared.unit(ip[2]);tr=shared.unit(tp[2]);y=nih.labels(ids)
    p=np.load(SOURCE/'pairs.npz');lookup={v:k for k,v in enumerate(ids)};keep=np.array([v in lookup for v in p['ids']]);owners=np.array([lookup[v] for v in p['ids'][keep]])
    choices=p['choices'][keep];disease=p['disease'][keep];assert np.all(y[owners,disease])
    def delta(a,b):return np.einsum('nd,npd->np',a[owners],b[choices])@np.array([1.,-1.])
    raw=delta(i,t);res=delta(ir,tr);terms=np.stack([delta(a,b) for a in ip for b in tp],1)
    error=float(abs(terms.sum(1)-raw).max());assert error<1e-10
    old=json.loads((ROOT/'code/analysis/NIH_CrossAttn/train_weight9/weights9_CrossAttn/results.json').read_text())['previous_scatter_experiment']['disease']
    old={a['disease']:a for a in old if a['condition']=='original'};rows=[]
    for d,name in enumerate(NAMES):
        pos=(meta['disease']==d)&(meta['polarity']=='pos');neg=(meta['disease']==d)&(meta['polarity']=='neg');assert pos.sum()==neg.sum()==10
        w=shared.unit(t[pos].mean(0)-t[neg].mean(0));wr=shared.unit(tp[2][pos].mean(0)-tp[2][neg].mean(0))
        cs=i@w;rs=ir@wr;at=disease==d;assert int(at.sum())==old[name]['n']
        row=dict(disease=name,n_positive=int(at.sum()),original_choice=float((raw[at]>0).mean()),residual_choice=float((res[at]>0).mean()),original_margin=float(raw[at].mean()),residual_margin=float(res[at].mean()),original_group_gap=float(cs[y[:,d]].mean()-cs[~y[:,d]].mean()),residual_group_gap=float(rs[y[:,d]].mean()-rs[~y[:,d]].mean()),carzero_crossattn_choice=old[name]['accuracy'])
        row.update({a+'_'+b:float(terms[at,k].mean()) for k,(a,b) in enumerate((a,b) for a in ['mean','noise','residual'] for b in ['mean','noise','residual'])});rows.append(row)
    df=pd.DataFrame(rows)
    for key in ['original_choice','residual_choice','original_group_gap','residual_group_gap','carzero_crossattn_choice']:df[key+'_rank']=df[key].rank(method='min',ascending=False).astype(int)
    df.to_csv(OUT/'disease.csv',index=False);save_arrays(CACHE/'pair_scores.npz',ids=p['ids'][keep],disease=disease,choices=choices,original_margin=raw,residual_margin=res,nine_terms=terms)
    shared.OUT=OUT;shared.TITLE='NIH · MedKLIP · cross-attention 이전 · 이미지/텍스트 256차원'
    shared.figures(data);rmse=shared.figure3(data)
    protocol=json.loads((CACHE/'complete.json').read_text());protocol.update(statistics={k:a[3] for k,a in zip(['image','text'],data)},pair_entries=len(owners),nine_term_reconstruction_max_error=error,figure3_cosine_rmse=rmse)
    (OUT/'decomposition_metadata.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    shared.report(data,dict(description=['- 공식 MedKLIP 체크포인트 고정. cross-attention 이전의 영상·텍스트 표현을 사용.','- 영상: image_encoder의 196 × 256차원 패치를 산술평균한 뒤 L2 단위정규화. 텍스트: Bio_ClinicalBERT CLS 768차원 → 학습된 disease_embedding_layer 256차원 → L2 단위정규화.','- NIH 공식 test 25,596장, 기존 CARZero의 300문장 은행과 실제 라벨별 동일 긍정·부정 문장 선택.','- 원본 점수: 영상 단위벡터와 문장 단위벡터의 내적. 긍정 점수 > 부정 점수의 비율을 질환별 양성 영상에서 계산.','- 분해 기준: test 이미지 평균·300문장 평균 및 각각 입력 노이즈 평균. 영상 균등 그레이스케일 1,000개, 문장 무작위 토큰 300개, seed 0.','- 평균·노이즈·잔차의 추가 가중치 (1,1,1), 내적 9항 가중치 모두 1. 잔차 코사인은 양쪽 잔차를 각각 다시 단위정규화.','- 이번 점수는 투영·패치 평균으로 정의한 cross-attention 이전 코사인 진단이다. 원문 분류 확률은 별도 계산 경로다.'],figure3_cosine_rmse=rmse))
    lines=['','## 질환별 결과','',r'원본 선택률: $P(i^Tt^+>i^Tt^-\mid y_d=1)$. 기존 CARZero test의 영상–라벨 항목·문장 선택을 그대로 사용.','',r'집단 차이: $E[i^T\hat w_d\mid y_d=1]-E[i^T\hat w_d\mid y_d=0]$, $w_d=\operatorname{mean}_{10}(t_d^+-t_d^-)$, $\hat w_d=w_d/\|w_d\|$. 양쪽 잔차에서는 $i$를 단위 잔차로, $w_d$를 정규화 전 문장 잔차의 평균 차이로 교체한다.','', '| 질환 | 양성 수 | 원본 있음 선택률 | 순위 | 양쪽 잔차 선택률 | 원본 집단 차이 | 양쪽 잔차 집단 차이 |','|---|---:|---:|---:|---:|---:|---:|']
    for a in df.to_dict('records'):lines.append(f"| {a['disease']} | {a['n_positive']} | {100*a['original_choice']:.2f}% | {a['original_choice_rank']} | {100*a['residual_choice']:.2f}% | {a['original_group_gap']:.6f} | {a['residual_group_gap']:.6f} |")
    lines+=['','전체 9항의 질환별 평균 긍정−부정 기여는 disease.csv의 mean_mean부터 residual_residual 열에 저장했다. 9항 합은 원본 코사인 차이를 복원하며, 잔차 재정규화 점수는 별도 열에 기록했다.','',f'9항 복원 최대 오차: {error:.3g}. 질환별 양성 표본 수는 기존 CARZero 결과와 전부 일치.']
    ar.write(OUT, 'decomposition', '\n'.join(lines)+'\n', append=True)
    print(df[['disease','original_choice','original_choice_rank','original_group_gap','original_group_gap_rank','residual_group_gap','residual_group_gap_rank']].to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):
        if not (CACHE/'complete.json').exists():extract()
        analyze()
