"""Nine weights on frozen CARZero image/text encoder outputs, before attention."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[5]; OUT=Path(__file__).resolve().parent; CACHE=ROOT/'cache/carzero/nih_crossattn_label_pairs'
sys.path.insert(0,str(OUT.parent.parent))
TERMS=[a+'_'+b for a in ['mean','noise','residual'] for b in ['mean','noise','residual']]
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural Thickening','Hernia','No Finding']
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)

def get_noise():
    target=CACHE/'original_encoder_noise.npz'
    if target.exists():return np.load(target)
    import torch
    from PIL import Image
    from decomposition import load_model
    from data.noise import uniform
    from CARZero import builder
    torch.set_num_threads(8); model=load_model(); transform=builder.build_transformation(model.cfg,split='test'); rng=np.random.default_rng(0); image=[]; text=[]
    tokens=np.load(ROOT/'cache/carzero/nih/random_token_noise.npz')
    with torch.inference_mode():
        for j in range(0,1000,32):
            pixels=(uniform(rng,(min(32,1000-j),224,224),'nih')[...,0]*255).astype('uint8')
            x=torch.stack([transform(Image.fromarray(model._resize_img(v,model.cfg.data.image.imsize)).convert('RGB')) for v in pixels]).cuda()
            image.append(torch.nn.functional.normalize(model.image_encoder_forward(x)[1],dim=-1))
        for j in range(0,len(tokens['tokens']),64):
            ids=torch.as_tensor(tokens['tokens'][j:j+64],device='cuda'); mask=torch.as_tensor(tokens['attention_mask'][j:j+64],device='cuda')
            text.append(torch.nn.functional.normalize(model.text_encoder_forward(ids,mask,torch.zeros_like(ids))[1],dim=-1))
        np.savez(target,image=torch.cat(image).cpu().numpy(),text=torch.cat(text).cpu().numpy())
    print('Encoder noise ready',flush=True); return np.load(target)

def run():
    OUT.mkdir(exist_ok=True); noise=get_noise()
    p=np.load(ROOT/'cache/carzero/nih_crossattn/pairs.npz'); ident=np.load(ROOT/'cache/original_carzero/nih_full/identity.npz'); split=np.load(ROOT/'cache/carzero/nih/alignment_split.npz')
    assert np.load(ROOT/'cache/original_carzero/nih_full/done.npy').all()
    lookup={v:i for i,v in enumerate(ident['ids'])}; image=unit(np.array(np.load(ROOT/'cache/original_carzero/nih_full/unit.npy',mmap_mode='r')[[lookup[v] for v in p['ids']]],dtype=np.float64))
    text=unit(np.load(CACHE/'pair_encoder_text.npy').astype(np.float64)); ref=np.load(CACHE/'pairs.npz'); assert np.array_equal(p['texts'],ref['texts'])
    lookup=dict(zip(split['ids'],split['split'])); groups=np.array([lookup[v] for v in p['ids']]); train=groups=='train'
    labels=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index').loc[p['ids'],'Finding Labels']
    y=np.array([[name.replace(' ','_') in s.split('|') if name!='No Finding' else name in s.split('|') for name in NAMES] for s in labels],dtype=float)*2-1
    # Label spelling in NIH uses Pleural_Thickening and No Finding.
    meta=np.load(ROOT/'cache/carzero/nih/text.npz'); choices=p['choices'].reshape(-1,15,2)
    assert np.all(meta['polarity'][choices[:,:,0]]=='pos') and np.all(meta['polarity'][choices[:,:,1]]=='neg')
    assert np.all(meta['disease'][choices]==np.arange(15)[None,:,None])
    parts=[]; frames=[]
    for x,n,reference in [(image,noise['image'],image[train]),(text,noise['text'],text)]:
        r=unit(reference.mean(0)); b=unit(unit(n.astype(np.float64)).mean(0)); g=r@b; c=x@r; z=x@b
        R=((c-g*z)/(1-g*g))[:,None]*r; B=((z-g*c)/(1-g*g))[:,None]*b
        parts.append([R,B,x-R-B]); frames.append(np.stack((r,b)))
    features=np.empty((len(image),15,2,9)); error=0.
    for j in range(0,len(image),1024):
        ch=choices[j:j+1024]
        for k,(a,b) in enumerate((a,b) for a in parts[0] for b in parts[1]):features[j:j+1024,:,:,k]=np.einsum('nd,ncpd->ncp',a[j:j+1024],b[ch])
        raw=np.einsum('nd,ncpd->ncp',image[j:j+1024],text[ch]); error=max(error,np.max(np.abs(features[j:j+1024].sum(-1)-raw)))
    assert error<1e-10; print('Features ready',features.shape,flush=True)
    delta=features[:,:,0]-features[:,:,1]; x=delta[train].reshape(-1,9); target=y[train].ravel(); val=groups=='validation'
    # Equal aggregate weight for present and absent within each disease.
    counts=np.stack(((y[train]>0).sum(0),(y[train]<0).sum(0))); sample=np.where(y[train]>0,1/counts[0],1/counts[1]).ravel(); sample/=sample.sum()
    v=delta[val].reshape(-1,9); vy=y[val].ravel(); vc=np.stack(((y[val]>0).sum(0),(y[val]<0).sum(0))); vs=np.where(y[val]>0,1/vc[0],1/vc[1]).ravel(); vs/=vs.sum()
    history=[]; best=[np.inf,np.ones(9),0]
    def objective(w):
        m=target*(x@w); return np.dot(sample,np.logaddexp(0,-m)),-x.T@(sample*target*expit(-m))
    def report(w):
        loss=np.dot(vs,np.logaddexp(0,-vy*(v@w))); history.append(dict(iteration=len(history),train_loss=objective(w)[0],validation_loss=loss))
        if loss<best[0]:best[:]=[loss,w.copy(),len(history)-1]
    report(np.ones(9)); fit=minimize(objective,np.ones(9),jac=True,method='L-BFGS-B',callback=report,options=dict(maxiter=200,ftol=1e-11,gtol=1e-8)); w=best[1]
    rows=[]; disease=[]
    for name in ['train','validation','test']:
        mask=groups==name
        for condition,weight in [('original',np.ones(9)),('learned',w)]:
            margin=delta[mask]@weight; truth=y[mask]; positive=(margin>0); rates=[]
            for k,d in enumerate(NAMES):
                pos=truth[:,k]>0; pa=positive[pos,k].mean(); na=(~positive[~pos,k]).mean(); rates.append((pa,na))
                if name=='test':disease.append(dict(condition=condition,disease=d,n_present=int(pos.sum()),present_accuracy=pa,absent_accuracy=na,balanced_accuracy=(pa+na)/2))
            rows.append(dict(split=name,condition=condition,images=mask.sum(),pairs=mask.sum()*15,present_accuracy=positive[truth>0].mean(),absent_accuracy=(~positive[truth<0]).mean(),accuracy=(positive==(truth>0)).mean(),macro_balanced_accuracy=np.mean(rates),true_minus_false_mean=(margin*truth).mean()))
    # Same actual-label test pairs used in the preceding discussion.
    official=set(p['ids'][groups=='test']); keep=np.array([v in official for v in ref['ids']]); lookup={v:i for i,v in enumerate(p['ids'])}; ix=np.array([lookup[v] for v in ref['ids'][keep]]); ch=ref['choices'][keep]; exact=np.stack([np.einsum('nd,npd->np',a[ix],b[ch]) for a in parts[0] for b in parts[1]],axis=-1); em=exact[:,0]-exact[:,1]
    same=[dict(condition=n,n=len(em),accuracy=np.mean(em@wt>0),margin_mean=(em@wt).mean()) for n,wt in [('original',np.ones(9)),('learned',w)]]
    np.savez_compressed(OUT/'model.npz',weights=w,frames=np.array(frames))
    protocol=dict(model='CARZero_best_model.ckpt; frozen image/text encoder global outputs before attention',parameters='nine global weights initialized to 1, no bias',data='112120 images x 15 findings x positive/negative text; includes No Finding',split='existing patient-disjoint alignment split; official test',reference='train image mean; fixed 300-prompt text bank mean; original checkpoint synthetic noise',loss='softplus(-label*(positive-negative)); each disease and present/absent side equally weighted; tau=1',selection='minimum validation loss including initial weights',optimizer='L-BFGS-B maxiter=200',selected_iteration=best[2],optimizer_message=str(fit.message),reconstruction_error=error)
    (OUT/'results.json').write_text(json.dumps(dict(protocol=protocol,comparison=rows,disease=disease,same_actual_label_pairs=same,weights=dict(zip(TERMS,w)),history=history),indent=2,default=lambda v:v.item()),encoding='utf-8'); print(pd.DataFrame(rows).to_string(index=False)); print(pd.DataFrame(same).to_string(index=False)); print(pd.DataFrame(dict(term=TERMS,weight=w)).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
