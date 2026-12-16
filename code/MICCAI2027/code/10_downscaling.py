"""Section 10. Resolution reduction only; fixed cached reference directions."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
import sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'code'))
from models.image_encoder import SIZES as MODEL_SIZES, canonical, load_encoder
from utils.preprocess import pixels
from utils.embedding_cache import read_cache
SIZES={m:MODEL_SIZES[canonical(m)] for m in ('chexzero','biovil')}
SCALES=(1024,896,768,640,512,480,448,384,320,256,224,192,160,128,96,64,32)

def tensor(batch,device):
    return torch.as_tensor(np.stack(batch),device=device).float().div_(255).unsqueeze(1).expand(-1,3,-1,-1)
from data import nih
def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def plane(u,mu,b):
    a=unit(u-mu);z=u-b;z=z-(z*a).sum(1)[:,None]*a
    assert np.linalg.norm(z,axis=1).min()>1e-8
    return a,unit(z)

def decomposition(x,r,b):
    g=r@b;c=x@r;n=x@b
    alpha=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g)
    return alpha,beta,x-alpha[:,None]*r-beta[:,None]*b

OUT = Path(__file__).resolve().parents[1]/'outputs_common'/'10_downscaling'
NAMES = nih.NIH_CLASSES + ['No Finding']
BATCH = 32

def read_batch(files):
    batch = []
    for file in files:
        with Image.open(file) as im:
            batch.append(np.asarray(im.convert('L')))
    return batch

def projection_cos(moves, w, stats=False):
    # Each image has its own trajectory. Truncate below float32 input precision.
    _, singular, basis = np.linalg.svd(moves, full_matrices=False)
    keep = singular > singular[:,:1]*max(moves.shape[1:])*np.finfo(np.float32).eps
    cos = np.sqrt((((basis @ unit(w).T)**2)*keep[:,:,None]).sum(1)).clip(0,1)

    return (cos,keep.sum(1)) if stats else cos

def compare(u, clean, previous, mu, r, b, w):
    delta = u-clean
    a,c = plane(clean,mu,b)
    aw,cw = a@w.T,c@w.T
    parallel = (delta*a).sum(1)[:,None]*a + (delta*c).sum(1)[:,None]*c
    inside = parallel@w.T
    norm = np.linalg.norm(w,axis=1)
    cosphi = (np.hypot(aw,cw)/norm).clip(0,1)
    bound = np.linalg.norm(parallel,axis=1)[:,None]*cosphi + np.linalg.norm(delta-parallel,axis=1)[:,None]*np.sqrt(1-cosphi**2)
    alpha,beta,v = decomposition(u,r,b)
    a0,b0,v0 = decomposition(clean,r,b)
    length,length0 = np.linalg.norm(v,axis=1),np.linalg.norm(v0,axis=1)
    if min(length.min(),length0.min()) <= 1e-12:
        raise ValueError('Undefined residual direction')
    q,q0 = unit(v),unit(v0)
    mean = (alpha-a0)[:,None]*(r@w.T)
    noise_term = (beta-b0)[:,None]*(b@w.T)
    residual = (v-v0)@w.T
    size = (length-length0)[:,None]*(q0@w.T)
    direction = length[:,None]*((q-q0)@w.T)
    margin = u@w.T
    dm = delta@w.T
    error = np.max(abs(dm-mean-noise_term-residual))
    length_error = np.max(abs(residual-size-direction))
    excess = np.max(abs(dm)/norm-bound)
    if max(error,length_error,excess)>1e-7:
        raise ArithmeticError((error,length_error,excess))
    step = u-previous
    sums = dict(delta_margin=dm, normalized_change_sq=(dm/norm)**2,
                keep=(margin>0)==(clean@w.T>0), mean_term=mean,noise_term=noise_term,
                residual_term=residual,length_term=size,direction_term=direction,
                inside_sq=(inside/norm)**2,outside_sq=((dm-inside)/norm)**2,
                bound=bound,bound_sq=bound**2,delta_margin_sq=dm**2,alpha=alpha,beta=beta,
                delta_alpha=alpha-a0,delta_beta=beta-b0,delta_noise_cos=delta@b,step_dot_sq=(step@w.T/norm)**2,
                local_angle=np.degrees(np.arccos(cosphi)),noise_cos=u@b,
                residual_length=length,residual_cos=(q*q0).sum(1),
                inside_energy=(parallel**2).sum(1),move_energy=(delta**2).sum(1))
    for key in ('mean_term','noise_term','residual_term','length_term','direction_term'):
        sums[key+'_sq']=sums[key]**2
        sums[key+'_normalized_sq']=(sums[key]/norm)**2
    return margin,{k:np.sum(val,axis=0,dtype=float) for k,val in sums.items()},np.array([error,length_error,max(0,excess)])

@torch.inference_mode()
def run(model):
    ids=nih.ids()
    files=nih.paths()
    paths=[files[i] for i in ids]
    labels=nih.labels(ids)
    folder=ROOT/'cache'/model/'nih_test'
    assert np.array_equal(read_cache(folder/'prompts.npy'),nih.prompts300())
    t=unit(read_cache(folder/'texts.npy').astype(float))
    w=(t[:150]-t[150:]).reshape(15,10,-1).mean(1)
    net=load_encoder(model)
    def encode(raw,start,scale=1024):
        x=tensor([pixels(im,start+j,model,scale=scale) for j,im in enumerate(raw)],'cuda')
        return net(x)
    clean=[]
    for start in range(0,len(ids),BATCH):
        if start%512==0: print(model,"clean",start,len(ids),flush=True)
        clean.append(encode(read_batch(paths[start:start+BATCH]),start).cpu().numpy())
    clean=unit(np.concatenate(clean).astype(float))
    mu=clean.mean(0)
    r,b=unit(mu),unit(unit(read_cache(folder/'noise/gaussian_reference.npy').astype(float)).mean(0))
    modes=[('scale',s) for s in SCALES]
    totals={k:{} for k in modes}
    scores={k:[] for k in modes}
    errors=np.zeros(3)
    projections=np.zeros(15)
    squared=np.zeros_like(projections)
    ranks=0.
    pixel_error=embedding_error=0.
    clean_rms=np.sqrt(np.mean((clean@w.T)**2,axis=0))
    for start in range(0,len(ids),BATCH):
        if start%128==0: print(model,"paths",start,len(ids),flush=True)
        raw=read_batch(paths[start:start+BATCH])
        baseline=clean[start:start+len(raw)]
        for j,im in enumerate(raw):
            direct=pixels(im,start+j,model)
            duplicate=pixels(im,start+j,model,scale=SIZES[model])
            pixel_error=max(pixel_error,np.max(abs(direct.astype(int)-duplicate)))
        if pixel_error:
            raise ArithmeticError("Duplicate input mismatch")
        prev=baseline
        moves=[]
        features=[encode(raw,start,scale) for scale in SCALES[1:]]
        arr=unit(torch.stack(features).cpu().numpy().astype(float))
        for scale,u in zip(SCALES,[baseline,*arr]):
            if scale==SIZES[model]:
                embedding_error=max(embedding_error,np.max(abs(u-baseline)))
                if embedding_error>1e-6:
                    raise ArithmeticError("Duplicate embedding mismatch")
            k=('scale',scale)
            m,part,err=compare(u,baseline,prev,mu,r,b,w)
            errors=np.maximum(errors,err)
            for name,val in part.items():
                totals[k][name]=totals[k].get(name,0)+val
            scores[k].append(m)
            if scale!=1024:
                moves.append(u-prev)
            prev=u
        cos,rank=projection_cos(np.stack(moves,axis=1),w,True)
        projections+=cos.sum(0)
        squared+=(cos**2).sum(0)
        ranks+=rank.sum()
    rows=[]
    for (kind,v),total in totals.items():
        auc=roc_auc_score(labels,np.concatenate(scores[kind,v]),average=None)
        vals={k.removesuffix('_sq')+('_rms' if k.endswith('_sq') else ''):
              np.sqrt(a/len(ids)) if k.endswith('_sq') else a/len(ids) for k,a in total.items()}
        vals['relative_change']=np.divide(vals['delta_margin_rms'],clean_rms,out=np.full(15,np.nan),where=clean_rms>0)
        vals['plane_energy_fraction']=total['inside_energy']/total['move_energy'] if total['move_energy'] else np.nan
        rows.extend(pd.DataFrame(dict(model=model,path=kind,level=v,item=NAMES,auroc=auc,
                                      macro_auc14=auc[:14].mean(),**vals)).to_dict('records'))
    frame=pd.DataFrame(rows)
    dup=frame[(frame.path=='scale') & (frame.level==SIZES[model])]
    base=frame[(frame.path=='scale') & (frame.level==1024)]
    checks=dict(pixel_error=pixel_error,embedding_error=embedding_error,
                duplicate_change=dup.normalized_change_rms.max(),duplicate_keep=dup.keep.min(),
                duplicate_cos_error=abs(dup.residual_cos-1).max(),duplicate_energy=dup.move_energy.max(),
                duplicate_auc_error=np.max(abs(dup.auroc.values-base.auroc.values)))
    if max(checks['duplicate_change'],1-checks['duplicate_keep'],checks['duplicate_cos_error'],
           checks['duplicate_energy'],checks['duplicate_auc_error'])>1e-6:
        raise ArithmeticError(checks)
    frame.to_csv(OUT/f'{model}_levels.csv',index=False)
    global_angle=np.degrees(np.arccos(projection_cos(np.stack([r,b])[None],w)[0]))
    corr=[]
    for (kind,v),g in frame.groupby(['path','level']):
        if kind=='scale' and v in (1024,SIZES[model]):
            continue
        for basis,ang in [('global',global_angle),('local',g.local_angle)]:
            for metric in ('normalized_change_rms','relative_change','keep'):
                y=g[metric].values
                rho,pval=(np.nan,np.nan) if np.ptp(ang)==0 or np.ptp(y)==0 else spearmanr(ang,y)
                corr.append(dict(path=kind,level=v,basis=basis,metric=metric,rho=rho,p=pval))
    pd.DataFrame(corr).to_csv(OUT/f'{model}_correlations.csv',index=False)
    proj=pd.DataFrame(index=NAMES)
    proj['scale']=projections/len(ids)
    proj['scale_cos2']=squared/len(ids)
    proj['scale_mean_rank']=ranks/len(ids)
    proj['scale_rank_fraction']=ranks/len(ids)/w.shape[1]
    proj.rename_axis('item').to_csv(OUT/f'{model}_projection_cos.csv')
    checks.update(zip(['margin_identity_max_error','residual_identity_max_error','bound_max_excess'],errors))
    pd.DataFrame([checks]).to_csv(OUT/f'{model}_checks.csv',index=False)
    print(model, 'maximum errors:', errors,flush=True)

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    for model in SIZES:
        run(model)
