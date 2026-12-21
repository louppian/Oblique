"""MIMIC Train geometry from the saved trajectory statistics."""
import numpy as np
import pandas as pd
from common import PATHS,PAIRS,levels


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
