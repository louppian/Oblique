"""One test sweep. Exact ordering losses, recoveries and half-credit ties."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata,kendalltau
from tqdm import tqdm
from common import PATHS,levels,names,checked

def auc(y,s):
    n=y.sum(0)
    return ((rankdata(s,axis=0)*y).sum(0)-n*(n+1)/2)/(n*(len(s)-n))

def changes(u,v):
    # Kendall's numerator is concordant minus discordant. Remove within-label
    # pairs by subtraction, including pairs tied in exactly one ordering.
    n=len(u)*(len(u)-1)//2
    if not n:return np.zeros(2)
    def tied(x):
        count=np.unique(x,return_counts=True)[1].astype(np.int64)
        return count@(count-1)//2
    a,b=tied(u),tied(v)
    both=tied(u+1j*v) if a and b else 0
    tau=kendalltau(u,v,method="asymptotic")[0] if max(a,b)<n else 0
    net=round(tau*np.sqrt(float(n-a)*(n-b)))
    return np.array([(n-a-b+both-net)//2,a+b-2*both])

def ordering(y,clean,s,net=None):
    out=[]
    for label,u,v in zip(y.T,clean.T,s.T):
        discord,ties=changes(u,v)-changes(u[label],v[label])-changes(u[~label],v[~label])
        n=int(label.sum())*int((~label).sum())
        out.append(((discord+ties/2)/n,ties/n))
    total,tie=np.array(out).T
    if net is None:net=auc(y,clean)-auc(y,s)
    return ((total+net)/2).clip(0),((total-net)/2).clip(0),tie

def run(cache,target,h,y):
    y=y[:,:len(h)].astype(bool)
    if (y.sum(0)==0).any() or y.all(0).any():raise ValueError(target)
    clean=checked(cache.image(target))@h.T
    a0=auc(y,clean)
    rows=[]
    for path in tqdm(PATHS,desc=cache.model+' '+target):
        for k,level in enumerate(levels(path)):
            s=checked(cache.image_noise(target,path,level))@h.T if k else clean
            if s.shape!=clean.shape:raise ValueError(path)
            diff=s-clean
            value=auc(y,s) if k else a0
            loss,gain,ties=ordering(y,clean,s,a0-value) if k else (0,0,0)
            np.testing.assert_allclose(loss-gain,a0-value,atol=1e-12)
            flip=(s>=0)!=(clean>=0)
            rows.append(pd.DataFrame(dict(model=cache.model,path=path,k=k,level=level,item=names(target),
                clean_auc=a0,auroc=value,auc_drop=a0-value,positive=y.sum(0),negative=(~y).sum(0),
                relative_drop=np.divide(100*(a0-value),a0,out=np.full_like(a0,np.nan),where=a0>0),
                ordering_loss=loss,ordering_recovery=gain,tie_transition=ties,
                mean_change=diff.mean(0),variance=diff.var(0),normalized_change=np.sqrt((diff**2).mean(0)),
                flip=flip.mean(0),correct_to_wrong=(flip&((clean>=0)==y)).mean(0))))
    return pd.concat(rows,ignore_index=True)
