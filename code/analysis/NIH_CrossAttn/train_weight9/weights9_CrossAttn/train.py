"""Full cross-attention extraction and nine-weight fitting under the encoder protocol."""
from pathlib import Path
import os,sys,json,time
os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[5]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent.parent))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
CACHE=ROOT/'cache/carzero/nih_crossattn'; REFERENCE=ROOT/'cache/carzero/nih_crossattn_label_pairs'
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural Thickening','Hernia','No Finding']
TERMS=[a+'_'+b for a in ['mean','noise','residual'] for b in ['mean','noise','residual']]
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def save(data):(OUT/'results.json').write_text(json.dumps(data,indent=2,default=lambda v:v.item()),encoding='utf-8')

def extract(p,state):
    import torch
    import torch.nn.functional as F
    from concurrent.futures import ThreadPoolExecutor
    from decomposition import load_model
    from models.carzero_cross_attention import CrossAttn
    arrays=[np.load(CACHE/(n+'.npy'),mmap_mode='r+') for n in ['T2I','I2T']]
    assert all(a.shape==(len(p['ids'])*30,768) for a in arrays)
    start=0
    for j in range(0,len(p['ids']),256):
        valid=np.ones(min(256,len(p['ids'])-j),dtype=bool)
        for a in arrays:
            norms=np.einsum('nd,nd->n',a[j*30:(j+256)*30],a[j*30:(j+256)*30]).reshape(-1,30)
            valid&=np.all(np.isfinite(norms)&(np.abs(norms-1)<1e-4),axis=1)
        if not valid.all():start=j+np.flatnonzero(~valid)[0];break
        start=j+len(valid)
    print(f'Complete cached images: {start}/{len(p["ids"])}',flush=True)
    if start==len(p['ids']):return
    torch.set_num_threads(8); model=load_model(); hook=CrossAttn(model); began=time.time()
    paths={f.name:f for f in (ROOT/'data/NIH').rglob('*.png')}
    with torch.inference_mode(),ThreadPoolExecutor(8) as pool:
        tok=model.process_text(list(p['texts']),'cuda'); tl,tg,_=model.text_encoder_forward(*(tok[k] for k in ['caption_ids','attention_mask','token_type_ids']))
        if start:
            image=model.process_single_img(paths[str(p['ids'][0])])[None].cuda(); il,ig=model.image_encoder_forward(image); t=torch.as_tensor(p['choices'][0,:2],device='cuda')
            output=hook.encoded(il.expand(2,-1,-1,-1) if il.ndim==4 else il.expand(2,-1,-1),ig.expand(2,-1),tl[t],tg[t],tok['attention_mask'][t])
            for a,v in zip(arrays,output):torch.testing.assert_close(v,torch.as_tensor(np.array(a[:2]),device='cuda'),rtol=1e-4,atol=1e-4)
        for j in range(start,len(p['ids']),64):
            x=torch.stack(list(pool.map(model.process_single_img,[paths[str(v)] for v in p['ids'][j:j+64]]))).cuda(); il,ig=model.image_encoder_forward(x)
            selected=torch.as_tensor(p['choices'][j:j+len(x)].ravel(),device='cuda'); owner=torch.arange(len(x),device='cuda').repeat_interleave(30); chunks=[[],[]]
            for k in range(0,len(selected),512):
                t=selected[k:k+512]; im=owner[k:k+512]; output=hook.encoded(il[im],ig[im],tl[t],tg[t],tok['attention_mask'][t])
                if j==start and k==0:
                    for direction,(memory,query) in enumerate([(torch.cat((ig[:1,None],il[:1].flatten(2).transpose(1,2)),1),tg[t[:1]]),(torch.cat((tg[t[:1],None],tl[t[:1]].transpose(1,2)),1),ig[:1])]):
                        model.fusion_module(memory,query,attention_mask=None)
                        torch.testing.assert_close(output[direction][:1],F.normalize(hook.output[0],dim=-1),rtol=1e-4,atol=1e-4)
                for values,v in zip(chunks,output):values.append(v)
            for a,v in zip(arrays,chunks):a[j*30:(j+len(x))*30]=torch.cat(v).cpu().numpy()
            completed=j+len(x)
            if (completed-start)%1024==0 or completed==len(p['ids']):
                for a in arrays:a.flush()
                rate=(completed-start)/(time.time()-began); state['extraction']=dict(completed_images=completed,total_images=len(p['ids']),images_per_second=rate,remaining_seconds=(len(p['ids'])-completed)/rate);save(state)
                print(f'Extraction {completed}/{len(p["ids"])}; {rate:.2f} images/s; remaining {(len(p["ids"])-completed)/rate/60:.1f} min',flush=True)
    hook.close(); del model

def run():
    old=json.loads((OUT/'results.json').read_text()); state=old if 'previous_scatter_experiment' in old else dict(previous_scatter_experiment=old)
    p=np.load(CACHE/'pairs.npz'); extract(p,state)
    splits=np.load(ROOT/'cache/carzero/nih/alignment_split.npz'); lookup=dict(zip(splits['ids'],splits['split'])); groups=np.array([lookup[v] for v in p['ids']]); train=np.flatnonzero(groups=='train')
    assert set(p['ids'][groups=='test'])==set((ROOT/'data/NIH/test_list.txt').read_text().splitlines())
    meta=np.load(ROOT/'cache/carzero/nih/text.npz'); choices=p['choices'].reshape(-1,15,2)
    assert np.all(meta['disease'][choices]==np.arange(15)[None,:,None]); assert np.all(meta['polarity'][choices[:,:,0]]=='pos') and np.all(meta['polarity'][choices[:,:,1]]=='neg')
    labels=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index').loc[p['ids'],'Finding Labels']
    y=np.array([[n.replace(' ','_') in s.split('|') if n!='No Finding' else n in s.split('|') for n in NAMES] for s in labels],dtype=float)*2-1
    noise=np.load(REFERENCE/'noise.npz'); arrays=[]; frames=[]
    for name in ['T2I','I2T']:
        a=np.load(CACHE/(name+'.npy'),mmap_mode='r'); arrays.append(a); mean=np.zeros(768)
        for j in range(0,len(train),128):
            idx=(train[j:j+128,None]*30+np.arange(30)).ravel(); u=unit(np.array(a[idx],dtype=np.float64)); assert np.isfinite(u).all(); mean+=u.sum(0)
        r=unit(mean); b=unit(unit(noise[name].astype(np.float64)).mean(0)); frames.append((r,b,r@b))
    features=np.empty((len(groups)*30,9)); error=0.
    for j in range(0,len(features),4096):
        parts=[]; originals=[]
        for a,(r,b,g) in zip(arrays,frames):
            u=unit(np.array(a[j:j+4096],dtype=np.float64)); assert np.isfinite(u).all(); c=u@r; n=u@b
            R=((c-g*n)/(1-g*g))[:,None]*r; B=((n-g*c)/(1-g*g))[:,None]*b; parts.append([R,B,u-R-B]); originals.append(u)
        block=np.stack([np.einsum('nd,nd->n',a,b) for a in parts[0] for b in parts[1]],axis=1); features[j:j+len(block)]=block;error=max(error,np.max(np.abs(block.sum(1)-np.einsum('nd,nd->n',*originals))))
    assert error<1e-10; delta=np.diff(features.reshape(-1,15,2,9),axis=2)[:,:,0]*-1; del features
    print('All nine terms ready; reconstruction error',error,flush=True)
    x=delta[groups=='train'].reshape(-1,9); target=y[groups=='train'].ravel(); v=delta[groups=='validation'].reshape(-1,9); vy=y[groups=='validation'].ravel()
    def balance(labels):
        weights=np.where(labels>0,1/(labels>0).sum(0),1/(labels<0).sum(0)).ravel(); return weights/weights.sum()
    sample=balance(y[groups=='train']); vs=balance(y[groups=='validation']); history=[]; best=[np.inf,np.ones(9),0]
    def objective(w):
        m=target*(x@w); return np.dot(sample,np.logaddexp(0,-m)),-x.T@(sample*target*expit(-m))
    def report(w):
        loss=np.dot(vs,np.logaddexp(0,-vy*(v@w))); history.append(dict(iteration=len(history),train_loss=objective(w)[0],validation_loss=loss))
        if loss<best[0]:best[:]=[loss,w.copy(),len(history)-1]
    report(np.ones(9)); fit=minimize(objective,np.ones(9),jac=True,method='L-BFGS-B',callback=report,options=dict(maxiter=200,ftol=1e-11,gtol=1e-8));w=best[1];rows=[];diseases=[];errors=[]
    for split in ['train','validation','test']:
        mask=groups==split; truth=y[mask]
        for condition,weight in [('original',np.ones(9)),('learned',w)]:
            margin=delta[mask]@weight; positive=margin>0; rates=[]
            for k,name in enumerate(NAMES):
                present=truth[:,k]>0; pa=positive[present,k].mean();na=(~positive[~present,k]).mean();rates.append((pa,na))
                if split=='test':diseases.append(dict(condition=condition,disease=name,n_present=present.sum(),present_accuracy=pa,absent_accuracy=na,balanced_accuracy=(pa+na)/2))
            rows.append(dict(split=split,condition=condition,images=mask.sum(),pairs=mask.sum()*15,present_accuracy=positive[truth>0].mean(),absent_accuracy=(~positive[truth<0]).mean(),accuracy=(positive==(truth>0)).mean(),macro_balanced_accuracy=np.mean(rates),true_minus_false_mean=(margin*truth).mean()))
            if split=='test':
                errors.append(dict(condition=condition,disease_positive_pairs=int((truth[:,:14]>0).sum()),disease_negative_pairs=int((truth[:,:14]<0).sum()),FN=int(((~positive[:,:14])&(truth[:,:14]>0)).sum()),FP=int((positive[:,:14]&(truth[:,:14]<0)).sum()),no_finding_images=int((truth[:,14]>0).sum()),no_finding_FP=int(((~positive[:,14])&(truth[:,14]>0)).sum())))
    protocol=dict(model='CARZero_best_model.ckpt; frozen last T2I/I2T attention output before query addition/FFN/MLP',data='same encoder pairs.npz: 112120 images x 15 findings x positive/negative text, including No Finding',parameters='nine global weights initialized to 1, no bias',loss='softplus(-label*(positive-negative)); each disease and present/absent side equally weighted; tau=1',selection='minimum validation loss including initial weights',selected_iteration=best[2],optimizer_message=str(fit.message),reference='mean from train pairs only; fixed existing synthetic noise cache',split='same encoder patient-disjoint alignment split; official test',reconstruction_error=error)
    state.update(protocol=protocol,comparison=rows,disease=diseases,errors=errors,weights=dict(zip(TERMS,w)),history=history);save(state)
    previous=np.load(OUT/'model.npz');previous_data={k:previous[k] for k in previous.files}
    np.savez_compressed(OUT/'model.npz',weights=w,mean=np.stack([f[0] for f in frames]),noise=np.stack([f[1] for f in frames]),**{'previous_'+k:v for k,v in previous_data.items() if not k.startswith('previous_')});print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(errors).to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
