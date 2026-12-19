"""PCA for display; angles and trajectory scores use the original space."""
import numpy as np
import pandas as pd
from common import PATHS,REFS,REFERENCE,levels
from covariance import project

def run(t,anchors,h,items,clean,M):
    dirs=t['directions']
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
    return dict(trajectory_steps=steps,variance_collapse=steps[['path','k','trace','concentration']],
                endpoint_angles=steps.query('k==20'),trajectory_scores=rows,shared_reference=pd.concat(shared))
