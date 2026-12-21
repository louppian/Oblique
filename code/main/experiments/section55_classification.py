"""One test sweep. Exact ordering losses, recoveries and half-credit ties."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata,kendalltau
from tqdm import tqdm
from common import PATHS,levels,names,KEY,METHODS,save
from section53_prediction import score,summarize
from utils.geometry import unit

def auc(y,s):
    n=y.sum(0)
    return ((rankdata(s,axis=0)*y).sum(0)-n*(n+1)/2)/(n*(len(s)-n))

def changes(u,v):
    # Kendall's numerator is concordant minus discordant. Remove within-label
    # pairs by subtraction, including pairs tied in exactly one ordering.
    n=len(u)*(len(u)-1)//2
    if not n:return np.zeros(2)
    if n==1:
        product=np.sign(u[0]-u[1])*np.sign(v[0]-v[1])
        return np.array([product<0,(u[0]==u[1])!=(v[0]==v[1])],dtype=int)
    def tied(x):
        count=np.unique(x,return_counts=True)[1].astype(np.int64)
        return count@(count-1)//2
    a,b=tied(u),tied(v)
    both=tied(u+1j*v) if a and b else 0
    tau=kendalltau(u,v,method="asymptotic")[0] if max(a,b)<n else 0
    net=round(tau*np.sqrt(float(n-a)*(n-b)))
    return np.array([(n-a-b+both-net)//2,a+b-2*both])

def ordering(y,clean,s,net):
    out=[]
    for label,u,v in zip(y.T,clean.T,s.T):
        discord,ties=changes(u,v)-changes(u[label],v[label])-changes(u[~label],v[~label])
        n=int(label.sum())*int((~label).sum())
        out.append(((discord+ties/2)/n,ties/n))
    total,tie=np.array(out).T
    return ((total+net)/2).clip(0),((total-net)/2).clip(0),tie

def observe(cache,target,h):
    items=names(target)
    y=cache.labels(target)[:,:len(h)].astype(bool)
    positive=y.sum(0)
    if (positive==0).any() or (positive==len(y)).any():raise ValueError(target)
    original=cache.image(target)
    clean=unit(original.astype(float))@h.T
    a0=auc(y,clean)
    baseline=pd.DataFrame(dict(model=cache.model,item=items,positive=positive,negative=len(y)-positive,clean_auc=a0))
    rows=[]
    for path in tqdm(PATHS,desc=target+' '+cache.model,unit='path',mininterval=5):
        for k,level in enumerate(levels(path)[1:20],1):
            raw=cache.image_noise(target,path,level)
            if raw.filename==original.filename:
                s=clean
                value=a0
                loss=gain=ties=np.zeros_like(a0)
            else:
                s=unit(raw.astype(float))@h.T
                value=auc(y,s)
                loss,gain,ties=ordering(y,clean,s,a0-value)
            np.testing.assert_allclose(loss-gain,a0-value,atol=1e-12)
            diff=s-clean
            flip=(s>=0)!=(clean>=0)
            rows.append(pd.DataFrame(dict(model=cache.model,path=path,k=k,level=level,item=items,
                auroc=value,auc_drop=a0-value,
                relative_drop=np.divide(100*(a0-value),a0,out=np.full_like(a0,np.nan),where=a0>0),
                ordering_loss=loss,ordering_recovery=gain,tie_transition=ties,
                mean_change=diff.mean(0),variance=diff.var(0),normalized_change=np.sqrt((diff**2).mean(0)),
                flip=flip.mean(0),correct_to_wrong=(flip&((clean>=0)==y)).mean(0))))
    steps=pd.concat(rows,ignore_index=True)
    observed=steps.drop(columns=['k','level']).groupby(['model','path','item'],as_index=False).mean()
    return baseline,steps,observed


def report(folder,data):
    rows=[]
    fields=METHODS+['variance','normalized_change']
    labels={'variance':'Observed Variance','normalized_change':'Observed RMS'}
    for tag,group in data[data.cohort=='full'].groupby(KEY+['model','path'],sort=False):
        info=dict(zip(KEY+['model','path'],tag))
        for outcome in ['flip','correct_to_wrong','auc_drop','relative_drop']:
            for field in fields+(['Pair'] if outcome=='flip' else []):
                rho,p=score(group[field].to_numpy(),group[outcome].to_numpy())
                rows.append(dict(**info,method=labels.get(field,field),outcome=outcome,rho=rho,p=p))
    metrics=pd.DataFrame(rows)
    model,overall=summarize(metrics)
    save(folder,'classification_metrics',metrics)
    save(folder,'classification_by_model',model)
    save(folder,'classification_summary',overall[overall.method!='Pair'])
    save(folder,'pair_flip',overall[overall.method=='Pair'])
