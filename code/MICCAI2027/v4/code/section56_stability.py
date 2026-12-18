"""Results 5.6 — Repeated patient sampling using only clean Train embeddings and fixed observed rankings."""
from dataset import ROOT,TRAIN,MODELS,CLASSES,patients,np
from geometry import load,EmbeddingCache,unit,estimate,INDEX,PATHS,METHODS,rankdata
import pandas as pd

SIZES=(10,50,100,500,1000,5000,10000)

def samples(pid):
    rng=np.random.default_rng(0)
    order=np.argsort(pid,kind='stable')
    _,starts,counts=np.unique(pid[order],return_index=True,return_counts=True)
    for n in (*SIZES,len(starts)):
        for trial in range(100 if n in SIZES else 1):
            groups=rng.choice(len(starts),n,replace=False)
            yield n,trial,order[starts[groups]+rng.integers(counts[groups])]
    yield len(pid),0,None

def compare(z,y):
    def centered(v):
        r=rankdata(v,axis=-1)
        return unit(r-r.mean(-1,keepdims=True))
    rho=(centered(z)*centered(y)).sum(-1)
    top=lambda v:np.argsort(-v,axis=-1)[...,:3]
    hit=(top(z)[...,None]==top(y)[:,None,:]).any(-1).mean(-1)
    return np.median(rho,axis=-1),hit.mean(-1)

def run():
    results=ROOT/'results'
    rows=[]
    for model in MODELS:
        c=EmbeddingCache(model)
        f=load(c)
        folder=c.root/'image'/TRAIN
        ids=np.load(folder/'image_ids.npy')
        if model==MODELS[0]:
            base=ids
            path=folder/'patient_ids.npy'
            pid=np.load(path) if path.exists() else patients(ids)
        elif not np.array_equal(base,ids):raise ValueError(model)
        x=c.image(TRAIN)
        h=np.vstack([f[d+'_h'] for d in CLASSES])
        observed={}
        for d,names in CLASSES.items():
            table=pd.read_csv(results/d/'rankings.csv')
            observed[d]=table[table.model==model].pivot(index='path',columns='item',values='observed').loc[PATHS,names].values
        for n,trial,ix in samples(pid):
            if ix is not None:z,_=estimate(unit(x[ix].astype(float)),f['directions'][:7],h)
            start=0
            for d,names in CLASSES.items():
                scores=f[d+'_scores'] if ix is None else z[:,:,start:start+len(names)]
                start+=len(names)
                rho,overlap=compare(scores[:,INDEX],observed[d])
                for method,r,o in zip(METHODS,rho,overlap):
                    rows.append(dict(model=model,dataset=d,n=n,trial=trial,method=method,rho=r,overlap=o))
    frame=pd.DataFrame(rows)
    frame.to_csv(results/'stability_trials.csv',index=False)
    frame.groupby(['dataset','method','n','trial'])[['rho','overlap']].mean().groupby(
        level=[0,1,2]).agg(['mean','std']).to_csv(results/'stability_summary.csv')

if __name__=='__main__':run()
