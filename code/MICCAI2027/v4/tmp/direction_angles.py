"""Frozen NIH -> MIMIC pilot. Direction-only scores and same-cohort error bounds."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from dataset import MODELS,MIMIC
from geometry import REFS,REFERENCE,PATHS,EmbeddingCache,unit,norm,rms,levels,estimate

METHODS=['Direct Displacement','Local Plane','Chord Angle','Arc Angle']

def directions(x,b,h):
    # Exclude zero chords. At antipodes choose a deterministic perpendicular midpoint.
    minus,plus=b-x,b+x
    length,width=norm(minus),norm(plus)
    valid=length>1e-12
    if not valid.any():raise ValueError('No defined chord')
    v=unit(minus[valid])
    p=unit(plus[valid])
    anti=width[valid]<=1e-12
    if anti.any():
        a=v[anti]
        axis=np.eye(x.shape[1])[np.argmin(abs(a),axis=1)]
        p[anti]=unit(axis-(axis*a).sum(1,keepdims=True)*a)
    theta=2*np.arctan2(length[valid],width[valid])
    alpha=.5*(1+np.sinc(theta/np.pi))[:,None]
    chord=np.square(v@h.T)
    arc=alpha*chord+(1-alpha)*np.square(p@h.T)
    info=[valid.sum(),anti.sum(),np.degrees(theta).mean(),alpha.mean()]
    return np.sqrt(np.stack([chord.mean(0),arc.mean(0)])),info

def bounds(cache,path,b,h,x):
    # The inequality compares observed and endpoint displacements on the SAME MIMIC images.
    clean=x@h.T
    endpoint=b@h.T
    direct=rms(endpoint-clean)
    for k,level in enumerate(levels(path)):
        z=x if not k else unit(cache.image_noise('mimic_test',path,level).astype(float))
        mu=z.mean(0)
        r=norm(mu)
        variance=max(0.,1-r*r)
        bias=np.sum((mu-b)**2)
        error=variance+bias
        np.testing.assert_allclose(error,np.mean(np.sum((z-b)**2,axis=1)),atol=1e-12)
        angle=np.degrees(np.arccos(np.clip(mu@b/r,-1,1))) if r>1e-12 else np.nan
        s=z@h.T
        observed=rms(s-clean)
        gap=abs(observed-direct)
        residual=rms(s-endpoint)
        if (gap>residual+1e-10).any() or (residual>np.sqrt(error)+1e-10).any():
            raise ArithmeticError((cache.model,path,k))
        yield pd.DataFrame(dict(model=cache.model,path=path,k=k,level=level,item=MIMIC,
            R=r,variance=variance,mean_direction_error_sq=bias,theta_deg=angle,E=error,
            bound=np.sqrt(error),direct_mimic=direct,observed=observed,abs_gap=gap,margin_error=residual))

def run():
    observed=pd.read_csv(HERE/'results/mimic_test/rankings.csv',float_precision='round_trip')
    metrics,rankings,geometry,checks=[],[],[],[]
    for model in MODELS:
        print(model,flush=True)
        x=unit(EmbeddingCache(model).image('nih_test').astype(float))
        cache=EmbeddingCache(model)
        cache.root=HERE/'cache'/model
        with np.load(cache.root/'nih_planes_mimic13.npz') as f:
            h,refs=f['mimic_test_h'],f['directions'][:7]
            assert f['names'].tolist()==MIMIC and len(x)==25596
        baseline=estimate(x,refs,h)[0][[3,5]]
        target=unit(cache.image('mimic_test').astype(float))
        assert len(target)==3403
        for j,(key,b) in enumerate(zip(REFS,refs)):
            new,stats=directions(x,b,h)
            geometry.append([model,key,*stats])
            scores=np.vstack([baseline[:,j],new])
            for path in PATHS:
                if REFERENCE[path]!=key:continue
                frame=observed[(observed.model==model)&(observed.path==path)].set_index('item').loc[MIMIC]
                np.testing.assert_allclose(scores[:2],frame[METHODS[:2]].values.T,rtol=1e-8,atol=1e-10)
                steps=pd.concat(bounds(cache,path,b,h,target),ignore_index=True)
                checks.append(steps)
                y=frame.observed.to_numpy()
                np.testing.assert_allclose(steps.query('0<k<20').groupby('item')['observed'].mean().loc[MIMIC],y,atol=1e-10)
                result=frame[['observed','observed_rank']].copy()
                for method,z in zip(METHODS,scores):
                    result[method]=z
                    result[method+'_rank']=result[method].rank(ascending=False)
                    rho,p=spearmanr(z,y)
                    hit=len(set(np.argsort(-z)[:3])&set(np.argsort(-y)[:3]))/3
                    metrics.append([model,path,key,method,rho,p,hit])
                rankings.append(result.assign(model=model,path=path,reference=key).reset_index())
    m=pd.DataFrame(metrics,columns=['model','path','reference','method','rho','p','overlap'])
    assert len(m)==180 and not m.duplicated(['model','path','method']).any()
    summary=m.groupby('method').agg(rho=('rho','median'),overlap=('overlap','mean')).loc[METHODS]
    geo=pd.DataFrame(geometry,columns=['model','reference','valid','antipodes','mean_theta_deg','mean_alpha'])
    for name,data in [('geometry',geo),('bounds',pd.concat(checks)),('rankings',pd.concat(rankings)),
                      ('metrics',m),('summary',summary.reset_index())]:
        data.to_csv(HERE/f'angle_{name}.csv',index=False)
    print(summary.to_string(float_format='%.4f'))

if __name__=='__main__':
    with threadpool_limits(4):run()
