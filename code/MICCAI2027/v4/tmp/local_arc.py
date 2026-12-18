"""NIH -> MIMIC pilot. Compare endpoint, plane and two constant-speed minor arcs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from dataset import MODELS,MIMIC
from geometry import REFS,REFERENCE,PATHS,EmbeddingCache,unit,norm

METHODS=['Direct Displacement','Local Plane','SLERP','Local Arc']
EPS=1e-12

def perpendicular(x):
    axis=np.eye(x.shape[1])[np.argmin(abs(x),axis=1)]
    return unit(axis-dot(axis,x)*x)

def dot(x,y):
    return np.sum(x*y,axis=1,keepdims=True)

def arc(x,b,o,h,e=None,q=None):
    """Rotate the centered radius. Equivalent to SLERP without division by sin(alpha)."""
    a=x-o
    end=b-o
    radius=norm(a)[:,None]
    if np.any(radius<EPS):raise ValueError('Degenerate circle')
    radial=a/radius
    along=dot(end,radial)
    tangent=end-along*radial
    height=norm(tangent)[:,None]
    alpha=np.arctan2(height,along)
    tangent/=np.maximum(height,EPS)
    # Equal endpoints give zero rotation. At antipodes choose a deterministic semicircle.
    mask=(height[:,0]<EPS)&(along[:,0]<0)
    if mask.any():
        r=radial[mask]
        if e is None:
            tangent[mask]=perpendicular(r)
        else:
            tangent[mask]=unit(dot(r,e[mask])*q[mask]-dot(r,q[mask])*e[mask])
    alpha[(height<EPS)&(along>=0)]=0
    final=np.cos(alpha)*a+np.sin(alpha)*radius*tangent
    np.testing.assert_allclose(final,end,atol=1e-9,rtol=0)
    np.testing.assert_allclose(dot(o,tangent),0,atol=1e-8)
    u=a@h.T
    v=(radius*tangent)@h.T
    squares=[]
    for k in range(1,20):
        t=alpha*(k/20)
        delta=-2*np.sin(t/2)**2*u+np.sin(t)*v
        squares.append((delta**2).sum(0))
    return np.array(squares),np.column_stack((radius,alpha,radius*alpha,1/radius,norm(o)[:,None]/radius))

def estimate(x,mu,b,h):
    direct=plane=great=local=0
    stats=[]
    for i in range(0,len(x),1024):
        u=x[i:i+1024]
        e=unit(u-mu)
        q=b-mu-dot(e,b-mu)*e
        singular=norm(q)<EPS
        if singular.any():
            # Collinear affine anchors: choose a plane through the origin.
            r=e[singular]
            w=mu-dot(r,mu)*r
            bad=norm(w)<EPS
            w[bad]=perpendicular(r[bad])
            q[singular]=w
        q=unit(q)
        o=mu-dot(e,mu)*e-dot(q,mu)*q
        np.testing.assert_allclose(dot(o,o)+dot(u-o,u-o),1,atol=1e-9,rtol=0)
        direct+=(((b-u)@h.T)**2).sum(0)
        plane+=((e@h.T)**2+(q@h.T)**2).sum(0)
        s,gs=arc(u,b,np.zeros_like(u),h)
        l,ls=arc(u,b,o,h,e,q)
        great+=s
        local+=l
        stats.append(np.stack([gs,ls]))
    scores=np.stack([np.sqrt(direct/len(x)),np.sqrt(plane/len(x)),
                     np.sqrt(great/len(x)).mean(0),np.sqrt(local/len(x)).mean(0)])
    if not np.isfinite(scores).all():raise ValueError('Invalid score')
    return scores,np.concatenate(stats,axis=1).mean(1)

def run():
    observed=pd.read_csv(HERE/'results/mimic_test/rankings.csv',float_precision='round_trip')
    metrics,rankings,circles=[],[],[]
    for model in MODELS:
        print(model,flush=True)
        x=unit(EmbeddingCache(model).image('nih_test').astype(float))
        with np.load(HERE/'cache'/model/'nih_planes_mimic13.npz') as f:
            mu,h,refs=f['mu'],f['mimic_test_h'],f['directions'][:7]
            assert f['names'].tolist()==MIMIC and len(x)==25596
        np.testing.assert_allclose(x.mean(0),mu,atol=1e-12)
        for key,b in zip(REFS,refs):
            scores,stats=estimate(x,mu,b,h)
            for method,values in zip(METHODS[2:],stats):
                circles.append([model,key,method,*values])
            for path in PATHS:
                if REFERENCE[path]!=key:continue
                frame=observed[(observed.model==model)&(observed.path==path)].set_index('item').loc[MIMIC]
                np.testing.assert_allclose(scores[:2],frame[METHODS[:2]].values.T,rtol=1e-8,atol=1e-10)
                y=frame.observed.to_numpy()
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
    geometry=pd.DataFrame(circles,columns=['model','reference','method','mean_radius','mean_angle_rad',
                                          'mean_arc_length','mean_curvature','mean_geodesic_curvature'])
    for name,data in [('geometry',geometry),('rankings',pd.concat(rankings)),('metrics',m),('summary',summary.reset_index())]:
        data.to_csv(HERE/f'arc_{name}.csv',index=False)
    print(summary.to_string(float_format='%.4f'))

if __name__=='__main__':
    with threadpool_limits(4):run()
