# -*- coding: utf-8 -*-
"""Original encoder cosine on exactly the same NIH test images and prompt choices."""
from decomposition import *
from utils import analysis_report as ar

def run():
    ids=np.load(CACHE/'ids.npy');p=np.load(SOURCE/'pairs.npz');lookup={v:k for k,v in enumerate(ids)}
    keep=np.array([v in lookup for v in p['ids']]);owner=np.array([lookup[v] for v in p['ids'][keep]]);choice=p['choices'][keep];disease=p['disease'][keep]
    meta=np.load(CACHE/'texts.npz');y=nih.labels(ids);rows=[]
    for name in ['CheXzero','CARZero','MedKLIP']:
        if name=='CheXzero':
            with np.load(ROOT/'cache/chexzero/nih_test/embeddings.npz') as a:im=a['images'];image_ids=a['image_ids']
            with np.load(ROOT/'cache/chexzero/nih_test/templates300.npz') as a:tx=a['texts'];prompts=a['prompts']
        elif name=='CARZero':
            with np.load(ROOT/'cache/carzero/nih/all_image.npz') as a:
                index={v:k for k,v in enumerate(a['ids'])};ix=np.array([index[v] for v in ids]);im=a['unit'][ix];image_ids=ids
            with np.load(ROOT/'cache/carzero/nih/text.npz') as a:tx=a['unit'];prompts=a['texts']
        else:im=np.load(CACHE/'images.npy');image_ids=ids;tx=meta['unit'];prompts=meta['texts']
        assert np.array_equal(image_ids,ids)
        index={v:k for k,v in enumerate(prompts)};assert len(index)==300 and set(prompts)==set(p['texts'])
        tx=shared.unit(tx[[index[v] for v in p['texts']]]);im=shared.unit(im)
        margin=np.einsum('nd,npd->np',im[owner],tx[choice])@np.array([1.,-1.])
        for d,n in enumerate(NAMES):
            pos=(meta['disease']==d)&(meta['polarity']=='pos');neg=(meta['disease']==d)&(meta['polarity']=='neg')
            w=shared.unit(tx[pos].mean(0)-tx[neg].mean(0));score=im@w;sel=disease==d
            rows.append(dict(model=name,dimension=im.shape[1],disease=n,n_positive=int(sel.sum()),positive_choice=float((margin[sel]>0).mean()),margin_mean=float(margin[sel].mean()),group_gap=float(score[y[:,d]].mean()-score[~y[:,d]].mean())))
        del im,tx
    df=pd.DataFrame(rows)
    for key in ['positive_choice','group_gap']:df[key+'_rank']=df.groupby('model')[key].rank(method='min',ascending=False).astype(int)
    med=pd.read_csv(OUT/'disease.csv');new=df[df.model=='MedKLIP'].set_index('disease')
    np.testing.assert_allclose(new.loc[med.disease,'positive_choice'],med.original_choice,atol=1e-12,rtol=0)
    df.to_csv(OUT/'encoder_comparison.csv',index=False)
    lines=['# Cross-attention 이전 코사인 질환별 비교','', 'NIH 공식 test 25,596장. 세 모델에 같은 영상·실제 라벨 항목·동일한 긍정/부정 문장 선택을 적용했다. 표의 순위는 No Finding을 포함한 15항목 기준.','', 'CheXzero 512차원, CARZero 768차원은 기존 전역 임베딩을 사용했다. MedKLIP 256차원은 공식 image_encoder의 투영된 196패치 평균과 disease_embedding_layer의 투영된 텍스트를 사용했다. 각 벡터를 L2 단위정규화한 뒤 코사인을 계산했다.','',r'선택률: $P(i^Tt^+>i^Tt^-\mid y_d=1)$. 집단 차이: $E[i^T\hat w_d\mid y_d=1]-E[i^T\hat w_d\mid y_d=0]$; $\hat w_d$는 긍정 10문장 평균 − 부정 10문장 평균의 단위 방향.','', '| 질환 | CheXzero 있음 선택률 (순위) | CARZero attention 이전 (순위) | MedKLIP attention 이전 (순위) |','|---|---:|---:|---:|']
    for n in NAMES:
        cells=[]
        for model in ['CheXzero','CARZero','MedKLIP']:
            a=df[(df.model==model)&(df.disease==n)].iloc[0];cells.append(f'{a.positive_choice*100:.2f}% ({a.positive_choice_rank})')
        lines.append('| '+n+' | '+' | '.join(cells)+' |')
    lines+=['','CARZero의 기존 폐부종 78.38%, 심비대 69.78%는 attention 이후 T2I·I2T 내적이다. 위 표의 CARZero 열은 attention 이전 영상·텍스트 코사인으로, 추출 위치를 맞춰 별도로 계산했다. MedKLIP 원문의 점수 경로는 decoder 이후 선형 분류기이며, 위 표는 요청한 attention 이전 코사인 진단이다.']
    ar.write(OUT, 'encoder_comparison', '\n'.join(lines)+'\n')
    print(df.to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):run()
