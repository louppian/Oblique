"""Compare Train trajectories with the seven independent reference inputs."""
from itertools import combinations
import numpy as np
import pandas as pd
from common import REFS,REFERENCE,PATHS
from utils.geometry import unit,norm


def run(cache,mu,directions):
    noise={k:unit(cache.image_only_noise(k).astype(float)) for k in REFS}
    vectors=np.vstack([mu,*(x.mean(0) for x in noise.values())])
    anchors=unit(vectors)
    concentration=norm(vectors)
    stats=pd.DataFrame(dict(reference=['clean',*REFS],R=concentration,trace=1-concentration**2))
    angles=[dict(first=REFS[i],second=REFS[j],degrees=np.degrees(np.arccos(
        np.clip(anchors[i+1]@anchors[j+1],-1,1)))) for i,j in combinations(range(len(REFS)),2)]
    center=anchors.mean(0)
    _,s,vt=np.linalg.svd(anchors-center,full_matrices=False)
    xy=(directions-center)@vt[:2].T
    refs=[REFERENCE[p] for p in PATHS]
    ref=anchors[[1+REFS.index(k) for k in refs]]
    theta=np.degrees(np.arccos((directions*ref[:,None]).sum(-1).clip(-1,1)))
    steps=pd.DataFrame(dict(path=np.repeat(PATHS,theta.shape[1]),k=np.tile(np.arange(theta.shape[1]),len(PATHS)),
        reference=np.repeat(refs,theta.shape[1]),angle=theta.ravel(),x=xy[...,0].ravel(),y=xy[...,1].ravel(),
        explained=(s[:2]@s[:2])/(s@s)))
    return noise,dict(concentration=stats,reference_angles=pd.DataFrame(angles),reference_steps=steps)
