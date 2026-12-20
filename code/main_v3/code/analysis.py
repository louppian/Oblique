from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base.parent/'main_v2'/'experiments'))
from paper_common import load,unit,norm,rms,angle,ROOT,GROUPS,NAMES,REFERENCE,REFS

models=['chexzero','biovil','biovil-t','cxr-clip-r50','cxr-clip-swint']
paths=['gaussian','uniform','salt_and_pepper','grid_pattern','downscaling','contrast_increase','contrast_decrease','brightness_increase','brightness_decrease']
def read(group,key):
    return pd.read_csv(ROOT/GROUPS[group-1]/f'{model}_{key}.csv')

def evaluate(scores,y):
    r,p=spearmanr(scores,y)
    hit=len(set(np.argsort(-scores)[:3]) & set(np.argsort(-y)[:3]))
    return r,p,hit/3

def save(name,rows):
    pd.DataFrame(rows).to_csv(base/'results'/f'{name}.csv',index=False)

refs,angles,pca,motion,orth,metrics,detail,rankings,assoc=[],[],[],[],[],[],[],[],[]
for seed,model in enumerate(models):
    print(model,flush=True)
    cache,x,_,w,means,_=load(model)
    mu=x.mean(0)
    b=unit(means)
    for key,v,m in zip(REFS,b,means):
        theta=angle(unit(cache.image_only_noise(key).astype(float))@v)
        refs.append(dict(model=model,reference=key,R=norm(m),mean_deg=theta.mean(),p95_deg=np.percentile(theta,95)))
    angles.append(pd.DataFrame(angle(b@b.T),columns=REFS).assign(model=model,reference=REFS))
    anchors=np.vstack([unit(mu),b])
    center=anchors.mean(0)
    _,s,V=np.linalg.svd(anchors-center,full_matrices=False)
    var=s**2/(s@s)
    def project(z,label,k):
        pc=(unit(z)-center)@V[:2].T
        pca.append(pd.DataFrame(dict(model=model,label=label,k=k,x=pc[:,0],y=pc[:,1],pc1=var[0],pc2=var[1])))
    project(anchors,['clean']+REFS,-1)
    a=read(6,'angles')
    a['global_projection']=np.cos(np.deg2rad(a.global_angle))
    orth.append(a)
    # Orthogonalize b-mu against each sample's x-mu, using dot products only.
    u=unit(x-mu)
    h=unit(w[:14])
    uw=u@h.T
    clean=x@h.T
    rng=np.random.default_rng(np.random.SeedSequence(0,spawn_key=(seed,)))
    directions=np.vstack([b,unit(rng.normal(size=(100,len(mu))))])
    local=[]
    for v in unit(directions-mu):
        dot=(u@v)[:,None]
        second=(v@h.T-dot*uw)/np.sqrt(1-dot**2)
        local.append(rms(np.hypot(uw,second)))
    for path in paths:
        ref=REFERENCE[path]
        j=REFS.index(ref)
        tag=dict(model=model,path=path)
        project(read(4,path+'_means').drop(columns='k').values,path,np.arange(21))
        pca[-1]['angle']=read(4,path+'_trajectory').mean_angle
        f=read(6,path+'_movement')
        length=f.item.map(dict(zip(NAMES,norm(w))))
        for col in ['inside','outside','total']:
            f[col]=f[col+'_rms']/length
        assert np.allclose(f.total,f.normalized_change)
        f['cross']=f.total**2-f.inside**2-f.outside**2
        motion.append(f)
        y=f.query("basis=='local' and 0<k<20").groupby('item').total.mean().loc[NAMES].values
        q=a[a.reference==ref].set_index('item').loc[NAMES]
        for n in (14,15):
            for basis in ('global','local'):
                r,p=spearmanr(q[basis+'_angle'].values[:n],y[:n])
                assoc.append(dict(**tag,n=n,basis=basis,rho=r,p=p))
        y=y[:14]
        scores={'Clean Margin':rms(clean),'Reference Projection':abs(b[j]@h.T),
                'Direct Displacement':rms(clean-b[j]@h.T),'Global Plane':q.global_projection.values[:14],'Local Plane':local[j]}
        rankings.append(pd.DataFrame(dict(**tag,item=NAMES[:14],observed=y,**scores)))
        for method,z in scores.items():
            r,p,o=evaluate(z,y)
            metrics.append(dict(**tag,method=method,rho=r,p=p,overlap=o))
        for method,ids in [('Gaussian Only',[REFS.index('gaussian')]),('Mismatched',[i for i in range(7) if i!=j]),('Random',range(7,107)),('Matched',[j])]:
            vals=[]
            for i in ids:
                r,p,o=evaluate(local[i],y)
                detail.append(dict(**tag,method=method,candidate=REFS[i] if i<7 else f'random_{i-7}',rho=r,p=p,overlap=o))
                vals.append([r,o])
            avg=np.mean(vals,0)
            sd=np.std(vals,0,ddof=1) if len(vals)>1 else [0,0]
            metrics.append(dict(**tag,method=method,rho=avg[0],overlap=avg[1],rho_sd=sd[0],overlap_sd=sd[1]))
for name,rows in dict(concentration=refs,association=assoc,metrics=metrics,reference_trials=detail).items():
    save(name,rows)
for name,rows in dict(angles=angles,pca=pca,motion=motion,orthogonality=orth,rankings=rankings).items():
    save(name,pd.concat(rows,ignore_index=True))
