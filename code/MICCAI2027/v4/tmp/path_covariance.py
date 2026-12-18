"""Actual path cross-covariance. Pilot: NIH -> MIMIC. Full V4: run('mimic_train')."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from dataset import MODELS,CLASSES,TRAIN
from geometry import unit,norm,EmbeddingCache,REFERENCE,PATHS,levels,load

def project(x,h):
    # Contract each covariance with the prompt normals without forming D x D matrices.
    x=unit(x.astype(float))
    z=x@h.T
    return x.mean(0),z-z.mean(0)

def predict(model,source):
    cache=EmbeddingCache(model)
    if source==TRAIN:
        frozen=load(cache)
        targets=list(CLASSES)
    else:
        assert source=='nih_test'
        targets=['mimic_test']
        with np.load(HERE/'cache'/model/'nih_planes_mimic13.npz') as f:
            frozen=dict(f)
        assert frozen['names'].tolist()==CLASSES['mimic_test']
    h=np.vstack([frozen[t+'_h'] for t in targets])
    tags=[(t,d) for t in targets for d in CLASSES[t]]
    mu,x=project(cache.image(source),h)
    np.testing.assert_allclose(mu,frozen['mu'],atol=1e-10)
    if source=='nih_test':assert len(x)==25596
    vx=(x*x).mean(0)
    assert (vx>0).all()
    for path in PATHS:
        print(model,path,flush=True)
        g=unit(mu)
        length=0.
        energy=np.zeros(len(h))
        for k,level in enumerate(levels(path)[1:],1):
            center,y=project(cache.image_noise(source,path,level),h)
            assert x.shape==y.shape
            next_g=unit(center)
            tangent=next_g-(g@next_g)*g
            arc=np.arccos(np.clip(g@next_g,-1,1)) if norm(tangent)>1e-12 else 0.
            alignment=np.abs(h@unit(tangent)) if arc else np.full(len(h),np.nan)
            if arc:
                length+=arc
                energy+=arc*alignment**2
            g=next_g
            vy=(y*y).mean(0)
            cross=(x*y).mean(0)
            rho=np.divide(cross,np.sqrt(vx*vy),out=np.full(len(h),np.nan),where=vy>1e-26)
            if k<20:assert np.isfinite(rho).all() and np.max(abs(rho))<1+1e-10
            phi=np.arccos(np.clip(rho,-1,1))
            yield pd.DataFrame(dict(source=source,target=[t for t,d in tags],model=model,
                path=path,reference=REFERENCE[path],item=[d for t,d in tags],k=k,level=level,
                arc_rad=arc,beta_deg=np.degrees(np.arcsin(np.clip(alignment,0,1))),
                clean_var=vx,stage_var=vy,cross_cov=cross,displacement_var=((y-x)**2).mean(0),
                phi_deg=np.degrees(phi),pair=phi/np.pi,
                trajectory=np.sqrt(energy/length) if k==20 else np.nan))

def run(source='nih_test'):
    root=HERE.parent if source==TRAIN else HERE
    with threadpool_limits(4):
        steps=pd.concat([s for m in MODELS for s in predict(m,source)],ignore_index=True)
    keys=['source','target','model','path','reference','item']
    mid=steps.query('k < 20').groupby(keys)
    assert (mid.pair.count()==19).all()
    scores=mid[['pair','displacement_var']].mean()
    scores['trajectory']=steps.query('k==20').set_index(keys).trajectory
    assert np.isfinite(scores).all().all()
    raw=pd.concat([pd.read_csv(root/'results'/t/'steps.csv',float_precision='round_trip').assign(
        source=source,target=t) for t in steps.target.unique()])
    auc=raw.pivot(index=keys,columns='k',values='auroc')
    assert scores.index.equals(auc.index) and auc.shape[1]==21
    scores['clean_auc']=auc[0]
    scores['auc_drop']=auc[0]-auc.loc[:,1:19].mean(axis=1,skipna=False)
    scores['relative_drop']=scores.auc_drop/auc[0]
    rows=[]
    for tag,g in scores.groupby(level=keys[:5]):
        assert len(g)==len(CLASSES[tag[1]])
        for outcome in ['auc_drop','relative_drop']:
            valid=g[np.isfinite(g[outcome])]
            r,p=spearmanr(valid.pair,valid[outcome])
            rows.append((*tag,outcome,len(valid),r,p))
    result=pd.DataFrame(rows,columns=keys[:5]+['outcome','n','rho','p'])
    stats=result.groupby(['source','target','outcome','model']).rho
    summary=stats.median().unstack()
    all_paths=result.groupby(['source','target','outcome']).rho
    summary['median']=all_paths.median()
    summary['positive']=all_paths.apply(lambda r:(r>0).sum())
    summary['valid']=all_paths.count()
    for name,df in [('steps',steps),('scores',scores.reset_index()),('association',result),
                    ('summary',summary.reset_index())]:
        df.to_csv(root/f'path_covariance_{name}.csv',index=False,na_rep='NA')
    print(summary.to_string(float_format='%.4f'))

if __name__=='__main__':run()
