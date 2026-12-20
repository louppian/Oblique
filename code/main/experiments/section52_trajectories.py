"""PCA for display; angles and trajectory scores use the original space."""
import numpy as np
import pandas as pd
from common import PATHS,REFS,REFERENCE,levels
from utils.geometry import project

def run(t,anchors,h,items,clean,M):
    dirs=t['directions']
    r=t['concentration'][...,None]
    radial=(r-r[:,:1])*(dirs[:,:1]@h.T)
    angular=r*((dirs-dirs[:,:1])@h.T)
    direct=t['mean_change']
    error=(radial+angular)[:,1:]-direct
    np.testing.assert_allclose(error,0,atol=1e-10)
    margin=pd.DataFrame(dict(path=np.repeat(PATHS,20*len(h)),k=np.tile(np.repeat(np.arange(1,21),len(h)),9),
        item=items*180,concentration_change=radial[:,1:].ravel(),direction_change=angular[:,1:].ravel(),
        mean_change=direct.ravel(),error=error.ravel()))
    center=anchors.mean(0)
    _,s,vt=np.linalg.svd(anchors-center,full_matrices=False)
    xy=(dirs-center)@vt[:2].T
    ref=anchors[[1+REFS.index(REFERENCE[p]) for p in PATHS]]
    theta=np.degrees(np.arccos((dirs*ref[:,None]).sum(-1).clip(-1,1)))
    steps=[]
    for i,p in enumerate(PATHS):
        steps.append(pd.DataFrame(dict(path=p,k=np.arange(21),level=levels(p),reference=REFERENCE[p],
            concentration=t['concentration'][i],trace=1-t['concentration'][i]**2,
            x=xy[i,:,0],y=xy[i,:,1],explained=(s[:2]@s[:2])/(s@s),
            angle=theta[i],arc_rad=np.r_[t['arc'][i],np.nan])))
    steps=pd.concat(steps)
    steps['trace_change']=steps['trace'].to_numpy()-np.repeat(steps.query('k==0')['trace'].to_numpy(),21)
    length=t['arc'].sum(1)[:,None]
    energy=(t['arc'][:,:,None]*(t['tangent']@h.T)**2).sum(1)
    traj=np.sqrt(np.divide(energy,length,out=np.full_like(energy,np.nan),where=length>0))
    var=project(t['cov'][:,:19],h)
    cross=project(t['cross'][:,:19],h)
    den=np.sqrt(np.maximum(var*project(clean,h),0))
    rho=np.divide(cross,den,out=np.full_like(cross,np.nan),where=den>1e-14)
    pair=np.arccos(rho.clip(-1,1)).mean(1)/np.pi
    rows=pd.DataFrame(dict(path=np.repeat(PATHS,len(h)),item=items*9,Trajectory=traj.ravel(),
                           Pair=pair.ravel(),observed_rms=np.sqrt(t['rms2'][:,:19]).mean(1).ravel()))
    shared=[]
    for a,b in [('salt_and_pepper','contrast_increase'),('downscaling','contrast_decrease')]:
        i,j=PATHS.index(a),PATHS.index(b)
        shared.append(pd.DataFrame(dict(first=a,second=b,item=items,
            angle=np.degrees(np.arccos(np.clip(dirs[i,-1]@dirs[j,-1],-1,1))),
            first_variance=project(M[i],h),second_variance=project(M[j],h))))
    return dict(mean_margin_components=margin,trajectory_steps=steps,variance_collapse=steps[['path','k','trace','trace_change','concentration']],
                endpoint_angles=steps.query('k==20'),trajectory_scores=rows,shared_reference=pd.concat(shared))
