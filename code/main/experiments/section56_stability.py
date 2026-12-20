"""Patient-balanced, paired samples with a common draw across models and stages."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import rankdata
from common import MAIN,TRAIN,save
from utils.geometry import unit

def samples(pid):
    rng=np.random.default_rng(0)
    order=np.argsort(pid,kind='stable')
    _,first,count=np.unique(pid[order],return_index=True,return_counts=True)
    rows=[]
    tag=[]
    for n in (10,50,100,500,1000,5000,10000):
        if n>=len(count):continue
        for trial in range(100):
            patient=rng.choice(len(count),n,replace=False)
            rows.append(order[first[patient]+rng.integers(count[patient])])
            tag.append((str(n),trial))
    rows.extend([order[first+rng.integers(count)],np.arange(len(pid))])
    tag.extend([('one_per_patient',0),('all_images',0)])
    length=np.array(list(map(len,rows)))
    return tag,csr_matrix((np.repeat(1./length,length),np.concatenate(rows),np.r_[0,length.cumsum()]),
                          shape=(len(rows),len(pid)))

def compare(sample,obs):
    def centered(v):
        r=rankdata(v,axis=-1)
        return unit(r-r.mean(-1,keepdims=True))
    def shift(v):
        r=rankdata(-v,axis=-1)
        return r-r.mean(-2,keepdims=True)
    rho=(centered(sample)*centered(obs)).sum(-1)
    top=lambda v:np.argsort(-v,axis=-1,kind='stable')[...,:3]
    hit=(top(sample)[...,None]==top(obs)[:,None,:]).any(-1).mean(-1)
    return np.median(rho,axis=1),hit.mean(1),abs(shift(sample)-shift(obs)).mean((1,2))

def run(tag,model,target,sample,obs):
    rows=[]
    for outcome,y in [('full_train',sample[-1]),('variance',obs)]:
        rho,hit,mae=compare(sample,y)
        for (n,trial),r,t,e in zip(tag,rho,hit,mae):
            rows.append(dict(study='main',source=TRAIN,target=target,cohort='full',model=model,
                             method='Displacement Variance',outcome=outcome,n=n,trial=trial,
                             rho=r,overlap=t,shift_mae=e))
    return rows

def summarize(rows):
    data=pd.DataFrame(rows)
    save(MAIN,'stability_trials',data)
    keys=['study','source','target','cohort','method','outcome','n']
    d=data.groupby(keys+['trial'],sort=False)[['rho','overlap','shift_mae']].median()
    s=d.groupby(level=keys,sort=False).quantile([.25,.5,.75]).unstack()
    s.columns=[f'{k}_{q}' for k,q in s.columns]
    save(MAIN,'stability_summary',s.reset_index())
