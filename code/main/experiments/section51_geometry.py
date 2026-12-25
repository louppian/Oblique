"""MIMIC Train geometry from the saved trajectory statistics."""
import numpy as np
import pandas as pd
from itertools import combinations
from common import PATHS,PAIRS,levels,REFS,REFERENCE
from utils.geometry import unit,norm


def run(t):
    direction=t['directions']
    concentration=t['concentration']
    arc=t['arc']
    steps=[]
    for i,path in enumerate(PATHS):
        r=concentration[i]
        steps.append(pd.DataFrame(dict(path=path,k=np.arange(len(r)),level=levels(path),
            concentration=r,trace=1-r**2,trace_change=r[0]**2-r**2,
            arc_rad=np.r_[arc[i],np.nan],arc_deg=np.r_[np.degrees(arc[i]),np.nan])))
    endpoints=[]
    for first,second in PAIRS:
        u,v=direction[PATHS.index(first),-1],direction[PATHS.index(second),-1]
        endpoints.append(dict(first=first,second=second,angle=np.degrees(np.arccos(np.clip(u@v,-1,1)))))
    return pd.concat(steps,ignore_index=True),pd.DataFrame(endpoints)


def references(cache,mu,directions):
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
