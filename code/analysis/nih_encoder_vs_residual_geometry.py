"""Compare saved residual maps and fine-tuned encoders using matched reference inputs."""
from concurrent.futures import ThreadPoolExecutor
import json,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
import nih_pn_encoder_finetune as ft
from data.token_cache import nih_paths

ROOT=ft.ROOT;OUT=ROOT/'results/analysis/nih_encoder_vs_residual_geometry';OUT.mkdir(exist_ok=True)
rows=[];cross=[];scores=[];terms=[]
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def angle(x):return np.degrees(np.arccos(np.clip(x,-1,1)))
def frame(x,n):
    r,b=unit(x.mean(0)),unit(n.mean(0));g=r@b
    basis=np.stack([r,unit(b-g*r)],axis=1)
    return r,b,basis
def residual(x,b):return x-(x@b)@b.T
def decomposition(x,r,b):
    g=r@b;c=x@r;n=x@b;a=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g)
    v=x-a[:,None]*r-beta[:,None]*b
    assert np.max(abs(x-a[:,None]*r-beta[:,None]*b-v))<1e-10
    return a,beta,v
def stats(v):
    lengths=np.linalg.norm(v,axis=1);mv=np.linalg.norm(v.mean(0));k=mv/lengths.mean()
    return dict(L=float(lengths.mean()),L_std=float(lengths.std()),R_v=float(mv),kappa=float(k),V=float(1-k*k),variance=float(np.mean(lengths**2)-mv**2),direction_R=float(np.linalg.norm(unit(v).mean(0))))

def extract(kind,p,bank):
    target=OUT/f'{kind}_encoder_outputs.npz'
    if target.exists():return np.load(target)
    model=ft.Encoders(kind,p['prompts']).cuda().eval()
    state=torch.load(ft.OUT/kind/'best.pt',map_location='cpu',weights_only=True)
    model.load_state_dict(state['model']);del state
    def load(i,noise):
        with Image.open(ft.source.PATHS[str(ft.source.IDS[i])]) as im:raw=np.array(im.convert('L'),dtype=np.float32)
        if noise:
            from data.noise import native_xray
            raw=native_xray(raw.shape,i)
        return ft.source.transform(raw,kind)
    result={};start=time.monotonic()
    with torch.no_grad(),ThreadPoolExecutor(8) as pool,ThreadPoolExecutor(1) as prefetch:
        for name,count,noisy in [('images',len(ft.source.IDS),False),('noise_images',1000,True)]:
            parts=[]
            def batch(start):return torch.stack(list(pool.map(lambda i:load(i,noisy),range(start,min(start+32,count))))).pin_memory()
            future=prefetch.submit(batch,0)
            for j in range(0,count,32):
                x=future.result().cuda(non_blocking=True)
                if j+32<count:future=prefetch.submit(batch,j+32)
                with torch.autocast('cuda'):parts.append(model.images(x))
                if j%4096==0:print(kind,name,j,count,'seconds',round(time.monotonic()-start),flush=True)
            result[name]=torch.cat(parts).cpu().numpy()
        with torch.autocast('cuda'):result['prompts28']=model.texts().cpu().numpy()
        if kind=='chexzero':
            from simple_tokenizer import SimpleTokenizer
            tokenizer=SimpleTokenizer();tokens=np.zeros((300,77),dtype=np.int64)
            for i,s in enumerate(bank['prompts']):
                t=[tokenizer.encoder['<|startoftext|>']]+tokenizer.encode(str(s))+[tokenizer.encoder['<|endoftext|>']];tokens[i,:len(t)]=t
            noise=np.load(nih_paths()[0])
            for name,t in [('texts',tokens),('noise_texts',noise)]:
                with torch.autocast('cuda'):
                    result[name]=torch.cat([F.normalize(model.clip.encode_text(torch.as_tensor(z,device='cuda')).float(),dim=-1) for z in np.array_split(t,10)]).cpu().numpy()
        else:
            mask=torch.as_tensor(bank['attention_mask'],device='cuda')
            for name,key in [('texts','input_ids'),('noise_texts','noise_ids')]:
                tokens=torch.as_tensor(bank[key],device='cuda');parts=[]
                with torch.autocast('cuda'):
                    for j in range(0,300,30):
                        z=model.text.bert(input_ids=tokens[j:j+30],attention_mask=mask[j:j+30],return_dict=True).last_hidden_state[:,0]
                        parts.append(F.normalize(model.text.cls_projection_head(z).float(),dim=-1))
                result[name]=torch.cat(parts).cpu().numpy()
    reference=np.load(ft.OUT/kind/'after_test.npz')
    # Reproduce the original GPU score arithmetic for the cache consistency check.
    score=(torch.as_tensor(result['images'],device='cuda')@torch.as_tensor(result['prompts28'][:14]-result['prompts28'][14:],device='cuda').T).cpu().numpy()
    result['image_ids']=ft.source.IDS;np.savez(OUT/f'{kind}_candidate_outputs.npz',**result)
    parity=dict(max_score_difference=float(np.max(abs(score-reference['scores']))),score_difference_rms=float(np.sqrt(np.mean((score-reference['scores'])**2))),auc_difference=float(abs(roc_auc_score(reference['labels'],score,average='macro')-roc_auc_score(reference['labels'],reference['scores'],average='macro'))))
    assert parity['max_score_difference']<1e-3 and parity['auc_difference']<1e-4,parity
    (OUT/f'{kind}_parity.json').write_text(json.dumps(parity,indent=2))
    result['image_ids']=ft.source.IDS;np.savez(target,**result)
    del model;torch.cuda.empty_cache()
    return np.load(target)

def analyze(kind):
    cache=ROOT/f'cache/{kind}/nih_test';p=np.load(cache/'biovil_prompt14.npz')
    bank=np.load(cache/('text.npz' if kind=='biovil' else 'templates300.npz'))
    base=dict(images=np.load(cache/'images.npy') if kind=='biovil' else np.load(cache/'embeddings.npz')['images'],noise_images=np.load(ROOT/f'results/analysis/nih_noise_path/{kind}_1.npy')[:1000],texts=bank['unit'] if kind=='biovil' else bank['texts'],noise_texts=bank['noise'] if kind=='biovil' else np.load(cache/'random_token_noise300.npy'),prompts28=p['texts'])
    after=extract(kind,p,bank);base={k:unit(v.astype(float)) for k,v in base.items()};after={k:unit(after[k].astype(float)) for k in base}
    rng=np.random.default_rng(2026);pairs=np.array([[rng.choice(np.flatnonzero(p['labels'][:,d]),512),rng.choice(np.flatnonzero(~p['labels'][:,d].astype(bool)),512)] for d in range(14)])
    frames={};values={}
    for condition,data in [('before',base),('encoder',after)]:
        x,n,t,nt,pt=[data[k] for k in ['images','noise_images','texts','noise_texts','prompts28']]
        ri,bi,qi=frame(x,n);rt,bt,qt=frame(t,nt);frames[condition]=(ri,bi,qi,rt,bt,qt)
        vi,vt,vp,vni,vnt=residual(x,qi),residual(t,qt),residual(pt,qt),residual(n,qi),residual(nt,qt)
        values[condition]=(vi,vt,vp,vni,vnt)
        for mod,u,noise,r,b,v in [('image',x,n,ri,bi,vi),('text',t,nt,rt,bt,vt)]:
            a,beta,_=decomposition(u,r,b)
            rows.append(dict(model=kind,condition=condition,modality=mod,R=float(np.linalg.norm(u.mean(0))),noise_R=float(np.linalg.norm(noise.mean(0))),gamma=float(r@b),theta=float(angle(r@b)),alpha_mean=float(a.mean()),alpha_std=float(a.std()),beta_mean=float(beta.mean()),beta_std=float(beta.std()),**stats(v)))
        h=np.stack([ri,bi])@np.stack([rt,bt]).T;pa=angle(np.linalg.svd(qi.T@qt,compute_uv=False));old=frames['before']
        cross.append(dict(model=kind,condition=condition,rr=h[0,0],rb=h[0,1],br=h[1,0],bb=h[1,1],angle_rr=angle(h[0,0]),angle_rb=angle(h[0,1]),angle_br=angle(h[1,0]),angle_bb=angle(h[1,1]),plane_min=pa[0],plane_max=pa[1],mean_gap=np.linalg.norm(x.mean(0)-t.mean(0)),image_mean_rotation=angle(ri@old[0]),image_noise_rotation=angle(bi@old[1]),text_mean_rotation=angle(rt@old[3]),text_noise_rotation=angle(bt@old[4])))
        a,beta,_=decomposition(x,ri,bi);at,btcoef,_=decomposition(pt,rt,bt)
        imageparts=[a[:,None]*ri,beta[:,None]*bi,vi]
        textparts=[(at[:14]-at[14:])[:,None]*rt,(btcoef[:14]-btcoef[14:])[:,None]*bt,vp[:14]-vp[14:]]
        raw=x@(pt[:14]-pt[14:]).T;total=np.zeros_like(raw)
        for i,im in enumerate(imageparts):
            for j,tx in enumerate(textparts):
                s=im@tx.T;total+=s
                terms.append(dict(model=kind,condition=condition,image_term=['mean','noise','residual'][i],text_term=['mean','noise','residual'][j],rms=float(np.sqrt(np.mean(s*s)))))
        assert np.max(abs(total-raw))<1e-10
        scores.append(dict(model=kind,condition=condition,score='full',auroc=roc_auc_score(p['labels'],raw,average='macro'),margin_rms=np.sqrt(np.mean(raw**2))))
    state=torch.load(ROOT/f'results/analysis/nih_pn_orthogonal_infonce/{kind}/maps.pt',weights_only=True)
    ri,bi,qi,rt,bt,qt=frames['before'];wi,wt=state['wi'].numpy().astype(float),state['wt'].numpy().astype(float)
    vi,vt,vp,vni,vnt=values['before'];values['residual_map']=(residual(vi@wi.T,qi),residual(vt@wt.T,qt),residual(vp@wt.T,qt),residual(vni@wi.T,qi),residual(vnt@wt.T,qt))
    values['encoder_old_plane']=(residual(after['images'],qi),residual(after['texts'],qt),residual(after['prompts28'],qt),residual(after['noise_images'],qi),residual(after['noise_texts'],qt))
    for mod,v in zip(['image','text'],values['residual_map'][:2]):rows.append(dict(model=kind,condition='residual_map',modality=mod,**stats(v)))
    for condition,(vi,vt,vp,ni,nt) in values.items():
        dt=vp[:14]-vp[14:];margin=vi@dt.T;di=vi[pairs[:,0]]-vi[pairs[:,1]]
        oi=np.mean((unit(ni)@unit(dt).T)**2);ot=np.mean((unit(nt)@unit(di.reshape(-1,vi.shape[1])).T)**2)
        scores.append(dict(model=kind,condition=condition,score='residual',auroc=roc_auc_score(p['labels'],margin,average='macro'),margin_rms=np.sqrt(np.mean(margin**2)),orth_I=oi,orth_T=ot,text_difference_length=np.linalg.norm(dt,axis=1).mean(),noise_residual_L=np.linalg.norm(ni,axis=1).mean(),text_noise_residual_L=np.linalg.norm(nt,axis=1).mean()))
    for mod,u,oldbasis in [('image',after['images'],qi),('text',after['texts'],qt)]:
        rows.append(dict(model=kind,condition='encoder_old_plane',modality=mod,**stats(residual(u,oldbasis))))
    for name,content in [('estimators',rows),('cross_geometry',cross),('scores',scores),('nine_terms',terms)]:pd.DataFrame(content).to_csv(OUT/f'{name}.csv',index=False)
    print(kind,'geometry complete',flush=True)

if __name__=='__main__':
    (OUT/'protocol.json').write_text(json.dumps(dict(images='full official NIH test 25596, clean grayscale; identical model-specific preprocessing',image_noise='same native grayscale uniform endpoints first1000, SeedSequence([0,row,2026])',text='same 300 reference texts and saved random-token IDs; same 28 PN decision prompts',conditions='original encoders; fixed original planes with learned PWP residual maps; fine-tuned encoders with reestimated planes; fine-tuned outputs on original planes as coordinate check',orth_I='1000 matched noise residuals x14 PN differences',orth_T='300 token noises x512 held-out present/absent image pairs per disease',performance='same-disease positive-minus-negative scores and macro AUROC; full scores for encoders, raw residual scores for maps'),indent=2))
    for kind in ['chexzero','biovil']:analyze(kind)
    print(pd.DataFrame(scores).round(6).to_string(index=False),flush=True)
