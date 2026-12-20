"""Independent noise references, concentration and pairwise angles."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from common import REFS,PATHS,REFERENCE,CLASSES,names
from utils.geometry import unit,norm

def compare(endpoint):
    rows=[]
    for target in CLASSES:
        for path in PATHS:
            ref=REFERENCE[path]
            d=endpoint[endpoint.reference==ref].set_index('item').loc[names(target)]
            x,y=rankdata(-d.clean_variance),rankdata(-d.endpoint_variance)
            rows.append(dict(label_set=target,path=path,reference=ref,identical=np.array_equal(x,y),
                             rho=np.corrcoef(x,y)[0,1] if np.ptp(x) and np.ptp(y) else np.nan))
    return pd.DataFrame(rows)

def run(cache,mu,h,items):
    vectors=[mu]
    endpoint=[]
    for key in REFS:
        z=unit(cache.image_only_noise(key).astype(float))
        if len(z)!=(1 if key in ('white','black') else 1000):raise ValueError(key)
        vectors.append(z.mean(0))
        endpoint.append(pd.DataFrame(dict(reference=key,item=items,noise_variance=(z@h.T).var(0))))
    anchors=unit(np.array(vectors))
    concentration=pd.DataFrame(dict(reference=['clean',*REFS],R=norm(np.array(vectors)),
                                    trace=1-norm(np.array(vectors))**2))
    angles=[dict(first=REFS[i-1],second=REFS[j-1],degrees=np.degrees(np.arccos(
        np.clip(anchors[i]@anchors[j],-1,1)))) for i,j in combinations(range(1,len(anchors)),2)]
    return anchors,dict(concentration=concentration,reference_angles=pd.DataFrame(angles),
                        endpoint_variance=pd.concat(endpoint))
