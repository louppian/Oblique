# -*- coding: utf-8 -*-
"""Independent official-forward extraction and cached disease-score audit."""
from decomposition import ROOT,OUT,CACHE,SOURCE,NAMES
import os,json,hashlib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from models.medklip import load_model
from threadpoolctl import threadpool_limits

def unit(a):
    a=np.asarray(a,dtype=np.float64)
    return a/np.linalg.norm(a,axis=-1,keepdims=True)

def run():
    torch.set_num_threads(4);report={};model,_=load_model()
    ck=torch.load(ROOT/'ckpt/MedKLIP/checkpoint_final.pth',map_location='cpu',weights_only=True)['model']
    actual=model.state_dict()
    assert all(torch.equal(v,actual[k.removeprefix('module.')].cpu()) for k,v in ck.items())
    report['checkpoint_tensors_exact']=len(ck)
    report['checkpoint_sha256']=hashlib.sha256((ROOT/'ckpt/MedKLIP/checkpoint_final.pth').read_bytes()).hexdigest()
    ids=np.load(CACHE/'ids.npy');images=np.load(CACHE/'images.npy');meta=np.load(CACHE/'texts.npz');texts=meta['unit']
    assert np.array_equal(ids,np.array((ROOT/'data/NIH/test_list.txt').read_text().splitlines()))
    transform=transforms.Compose([transforms.Resize([224,224]),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    paths={p.name:p.path for folder in (ROOT/'data/NIH').glob('images_*/images') for p in os.scandir(folder) if p.name.endswith('.png')}
    sample=np.unique(np.r_[0,127,128,len(ids)-1,np.random.default_rng(2026).choice(len(ids),12,replace=False)])
    batch=[]
    for j in sample:
        with Image.open(paths[ids[j]]) as im:batch.append(transform(im.convert('RGB')))
    captured={}
    class AtDecoder(Exception):pass
    def capture(module,args):
        captured['query']=args[0].detach();captured['memory']=args[1].detach()
        raise AtDecoder()
    handle=model.decoder.register_forward_pre_hook(capture)
    with torch.inference_mode():
        tokens=model.tokenizer(list(meta['texts']),padding='max_length',truncation=True,max_length=64,return_tensors='pt').to('cuda')
        model.disease_book=model.text_encoder(**tokens).last_hidden_state[:,0]
        try:model(torch.stack(batch).cuda())
        except AtDecoder:pass
        assert captured['memory'].shape==(196,len(sample),256) and captured['query'].shape==(300,len(sample),256)
        a=F.normalize(captured['memory'].transpose(0,1).mean(1),dim=-1).cpu().numpy()
        b=F.normalize(captured['query'][:,0],dim=-1).cpu().numpy()
        report['batch16_vs_cached128_image_max_error']=float(abs(a-images[sample]).max())
        errors=[];checked=0
        for start in [0,128,8192,(len(ids)//128)*128]:
            batch=[]
            for v in ids[start:start+128]:
                with Image.open(paths[v]) as im:batch.append(transform(im.convert('RGB')))
            try:model(torch.stack(batch).cuda())
            except AtDecoder:pass
            a=F.normalize(captured['memory'].transpose(0,1).mean(1),dim=-1).cpu().numpy()
            errors.append(float(abs(a-images[start:start+len(a)]).max()));checked+=len(a)
            np.testing.assert_allclose(a,images[start:start+len(a)],atol=2e-6,rtol=2e-5)
        handle.remove()
    report['official_forward_same_batch_image_max_error']=max(errors)
    report['official_forward_text_max_error']=float(abs(b-texts).max())
    np.testing.assert_allclose(b,texts,atol=2e-6,rtol=2e-5)
    report['fresh_images_checked_same_batch']=checked;report['fresh_texts_checked']=len(texts)
    del model,actual,ck,captured;torch.cuda.empty_cache()
    p=np.load(SOURCE/'pairs.npz');saved=np.load(CACHE/'pair_scores.npz');lookup={v:k for k,v in enumerate(ids)}
    keep=np.array([v in lookup for v in p['ids']]);owner=np.array([lookup[v] for v in p['ids'][keep]]);ch=p['choices'][keep];d=p['disease'][keep]
    assert np.array_equal(meta['texts'],p['texts']) and np.array_equal(saved['choices'],ch) and np.array_equal(saved['ids'],p['ids'][keep]) and np.array_equal(saved['disease'],d)
    assert np.all(meta['polarity'][ch[:,0]]=='pos') and np.all(meta['polarity'][ch[:,1]]=='neg')
    assert np.array_equal(meta['disease'][ch],np.repeat(d[:,None],2,axis=1))
    labels=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index')['Finding Labels']
    y=np.array([[n in labels.loc[v].replace('_',' ').split('|') for n in NAMES] for v in ids]);assert np.all(y[owner,d])
    i,t=unit(images),unit(texts);cos=i@t.T;delta=cos[owner,ch[:,0]]-cos[owner,ch[:,1]]
    report['direct_matrix_margin_max_error']=float(abs(delta-saved['original_margin']).max())
    np.testing.assert_allclose(delta,saved['original_margin'],atol=1e-12,rtol=0)
    noise=np.load(CACHE/'noise.npz');res=[];raw_res=[]
    for u,n in [(i,noise['image']),(t,noise['text'])]:
        r=unit(u.mean(0));b=unit(unit(n).mean(0));q=np.linalg.qr(np.stack([r,b],1))[0]
        raw_res.append(u-(u@q)@q.T);res.append(unit(raw_res[-1]))
    rc=res[0]@res[1].T;rd=rc[owner,ch[:,0]]-rc[owner,ch[:,1]]
    report['qr_residual_margin_max_error']=float(abs(rd-saved['residual_margin']).max())
    np.testing.assert_allclose(rd,saved['residual_margin'],atol=1e-11,rtol=0)
    table=pd.read_csv(OUT/'disease.csv').set_index('disease')
    for k,name in enumerate(NAMES):
        positive=(meta['disease']==k)&(meta['polarity']=='pos');negative=(meta['disease']==k)&(meta['polarity']=='neg')
        w=unit(t[positive].mean(0)-t[negative].mean(0));v=i@w
        wr=unit(raw_res[1][positive].mean(0)-raw_res[1][negative].mean(0));vr=res[0]@wr
        assert int((d==k).sum())==table.loc[name,'n_positive']==int(y[:,k].sum())
        np.testing.assert_allclose([(delta[d==k]>0).mean(),(rd[d==k]>0).mean(),v[y[:,k]].mean()-v[~y[:,k]].mean()],table.loc[name,['original_choice','residual_choice','original_group_gap']].to_numpy(dtype=float),atol=1e-12,rtol=0)
        np.testing.assert_allclose(vr[y[:,k]].mean()-vr[~y[:,k]].mean(),table.loc[name,'residual_group_gap'],atol=1e-12,rtol=0)
    report.update(test_ids=len(ids),actual_label_pairs=len(d),all_disease_rows_verified=15,prompt_polarity_and_disease_verified=True,nine_term_sum_max_error=float(abs(saved['nine_terms'].sum(1)-delta).max()),pooling='arithmetic mean of 196 projected patches before unit L2; analysis pooling applied to official decoder memory')
    assert report['nine_term_sum_max_error']<1e-12
    (OUT/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(4):run()
