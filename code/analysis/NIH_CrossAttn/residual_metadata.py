"""Metadata group-mean explanation of full residual vectors; patient-disjoint validation."""
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from decomposition import ROOT,OUT,CACHE
from utils import analysis_report as ar

torch.set_num_threads(8)
with np.load(CACHE/'pairs.npz') as z:
    ids=z['ids'];disease=np.repeat(z['disease'],2);choices=z['choices'].reshape(-1)
with np.load(ROOT/'cache/carzero/nih/text.npz') as z:
    polarity=z['polarity'][choices];template=z['template'][choices];texts=z['texts'][choices]
meta=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index').loc[ids].reset_index()
train,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=0).split(meta,groups=meta['Patient ID']))
train=np.sort((train[:,None]*2+np.arange(2)).reshape(-1));test=np.sort((test[:,None]*2+np.arange(2)).reshape(-1))
meta=meta.iloc[np.repeat(np.arange(len(meta)),2)].reset_index(drop=True)
features={'문장 질환':disease,'긍정/부정':polarity,'문장 템플릿 번호':template,'촬영 방향 AP/PA':meta['View Position'],'성별':meta['Patient Gender'],'영상 전체 질환 조합':meta['Finding Labels'],'질환 개수':meta['Finding Labels'].str.count('\|')+1,'No Finding 여부':disease==14}
for name,column in [('나이','Patient Age'),('추적 촬영 번호','Follow-up #'),('원본 너비','OriginalImage[Width'),('원본 높이','Height]'),('픽셀 간격 x','OriginalImagePixelSpacing[x'),('픽셀 간격 y','y]')]:
    values=meta[column].to_numpy(dtype=float)
    if name=='나이':values=np.where(values>120,np.nan,values)
    edges=np.unique(np.nanquantile(values[train],np.linspace(0,1,11)[1:-1]))
    features[name+' (최대 10구간)']=np.where(np.isfinite(values),np.searchsorted(edges,values,side='right'),-1)
features['원본 종횡비 (10구간)']=np.searchsorted(np.unique(np.quantile((meta['OriginalImage[Width']/meta['Height]']).iloc[train],np.linspace(0,1,11)[1:-1])),meta['OriginalImage[Width']/meta['Height]'],side='right')
features.update({'질환 × 긍정부정':disease*2+(polarity=='neg'),'질환 × 템플릿':disease*10+template,'템플릿 × 긍정부정':template*2+(polarity=='neg'),'문장 전체 (질환 × 긍정부정 × 템플릿)':choices,'문장 단어 수':np.array([len(t.split()) for t in texts])})
encoded={name:pd.factorize(values,sort=True)[0] for name,values in features.items()}
device='cuda' if torch.cuda.is_available() else 'cpu';tr=torch.tensor(train,device=device);te=torch.tensor(test,device=device);results={}
with np.load(OUT/'train_weight9/weights9_CrossAttn/model.npz') as model:
 for i,name in enumerate(['T2I','I2T']):
    basis=torch.tensor(np.stack((model['previous_mean'][i],model['previous_noise'][i])),device=device,dtype=torch.float32);inverse=torch.linalg.inv(basis@basis.T)
    u=np.load(CACHE/(name+'.npy'),mmap_mode='r');v=torch.empty(u.shape,device=device)
    for start in range(0,len(u),8192):
        z=F.normalize(torch.tensor(np.array(u[start:start+8192]),device=device),dim=1);v[start:start+len(z)]=z-(z@basis.T@inverse)@basis
    trainmean=v[tr].mean(0);allmean=v.mean(0);testmean=v[te].mean(0)
    sst=(v.square().sum()-len(v)*allmean.square().sum()).double()
    testnorm=v[te].square().sum().double();testsst=testnorm-len(test)*testmean.double().square().sum()
    table=[]
    for feature,code in encoded.items():
        index=torch.tensor(code,device=device);k=int(code.max())+1
        count=torch.bincount(index,minlength=k);sums=torch.zeros((k,768),device=device).index_add_(0,index,v)
        eta=(sums.double().square().sum(1)/count.clamp_min(1)).sum()-len(v)*allmean.double().square().sum()
        tc=torch.bincount(index[tr],minlength=k);ts=torch.zeros_like(sums).index_add_(0,index[tr],v[tr]);means=ts/tc.clamp_min(1)[:,None];means[tc==0]=trainmean
        ec=torch.bincount(index[te],minlength=k);es=torch.zeros_like(sums).index_add_(0,index[te],v[te])
        error=testnorm-2*(es.double()*means.double()).sum()+(ec*means.double().square().sum(1)).sum()
        r2=1-error/testsst
        table.append((feature,k,float(eta/sst*100),float(r2*100)))
    results[name]=sorted(table,key=lambda x:-x[3]);print(name,*results[name],sep='\n',flush=True)
    del v
lines=['# 잔차 분산을 설명하는 메타데이터','',f'- 전체 출력 {len(meta):,}개; 학습 {len(train):,}개 / 평가 {len(test):,}개. 환자 단위 80:20 분할, seed 0.', '- T2I/I2T별 원래 평균–노이즈 평면을 제거한 768차원 잔차 전체를 평가. PCA·t-SNE 축약 없이 계산.', '- 각 메타데이터 그룹의 학습 잔차 평균으로 평가 잔차를 예측. 평가 R² = 1 − 예측 오차 제곱합 / 평가 잔차의 평균 중심 총 제곱합. 모든 차원을 합산.', '- 전체 그룹 설명분산은 그룹 간 제곱합 / 전체 제곱합. 순위는 환자 분리 평가 R² 기준.', '- 연속값은 학습 표본 분위수로 최대 10구간. 나이 120 초과는 별도 결측 그룹. 환자 ID와 이미지 ID는 분할·연결 용도로 사용.', '- 실제 라벨 쌍만 포함하므로 문장 질환과 영상 질환이 연관됨. 설명분산은 연관성 측정.', '']
for name,table in results.items():
 lines += ['## '+name,'','| 메타데이터 | 그룹 수 | 전체 설명분산 (%) | 환자 분리 평가 R² (%) |','|---|---:|---:|---:|']+[f'| {a} | {b} | {c:.4f} | {d:.4f} |' for a,b,c,d in table]+['']
ar.write(OUT, 'residual_metadata', '\n'.join(lines))
