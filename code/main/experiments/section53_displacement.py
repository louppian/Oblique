"""Check direct measurements against second moments and eigenvector projections."""
import numpy as np
import pandas as pd
from common import PATHS
from utils.geometry import project

def run(t,M,h,items):
    mean,var,rms2=(t[k] for k in ('mean_change','variance','rms2'))
    projected=project(t['delta'],h)
    np.testing.assert_allclose(rms2,mean**2+var,atol=1e-10)
    np.testing.assert_allclose(projected,var,atol=1e-10)
    eig,Q=np.linalg.eigh(M)
    contribution=(h@Q)**2*eig[:,None,:]
    np.testing.assert_allclose(contribution.sum(-1),var[:,:19].mean(1),atol=1e-10)
    summary=pd.DataFrame(dict(path=np.repeat(PATHS,len(h)),item=items*9,
        principal_contribution=contribution[:,:,-1].ravel(),total=contribution.sum(-1).ravel(),
        shared=project(M.mean(0),h).tolist()*9,specific=project(M-M.mean(0),h).ravel()))
    return dict(eigen_projection=summary,displacement=pd.DataFrame(dict(
        path=np.repeat(PATHS,20*len(h)),k=np.tile(np.repeat(np.arange(1,21),len(h)),9),
        item=items*180,mean_change=mean.ravel(),common_sq=mean.ravel()**2,variance=var.ravel(),
        rms=np.sqrt(rms2).ravel(),projected_variance=projected.ravel(),
        decomposition_error=(rms2-mean**2-var).ravel())))
