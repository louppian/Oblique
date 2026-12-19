"""Paired comparisons on matching source, target, cohort, model, path and outcome."""
import pandas as pd
import numpy as np
from common import KEY,METHODS,save

def run(folder,metrics):
    keys=KEY+['outcome']
    wide=metrics.pivot(index=keys+['model','path'],columns='method',values='rho')
    rows=[]
    for a,b in [(METHODS[-1],b) for b in METHODS[:-1]]+[(METHODS[2],METHODS[1]),(METHODS[1],METHODS[0])]:
        delta=(wide[a]-wide[b]).dropna()
        r=delta.rename('delta').reset_index()
        r['method'],r['baseline']=a,b
        r['result']=np.where(delta.abs()<1e-12,0,np.sign(delta))
        rows.append(r)
    d=pd.concat(rows)
    save(folder,'paired_comparison',d)
    s=d.groupby(keys+['method','baseline']).agg(median_delta=('delta','median'),
        wins=('result',lambda x:(x>0).sum()),ties=('result',lambda x:(x==0).sum()),
        losses=('result',lambda x:(x<0).sum())).reset_index()
    save(folder,'paired_summary',s)
    for cohort in ['common7','nih_only7']:
        if cohort in metrics.cohort.values:save(folder,cohort,metrics[metrics.cohort==cohort])
