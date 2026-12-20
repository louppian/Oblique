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
    mean,proposed=METHODS[2:]
    top=metrics[metrics.method.isin([mean,proposed]) & metrics.outcome.isin(['variance','normalized_change'])]
    pair=top.pivot(index=keys+['model','path'],columns='method',values=['pred_top','hits']).dropna()
    a,b=pair['pred_top'][mean],pair['pred_top'][proposed]
    members=lambda s:frozenset(s.split('|'))
    changed=a.map(members)!=b.map(members)
    detail=pd.DataFrame(dict(changed=changed,reordered=(a!=b)&~changed,
        mean_hits=pair['hits'][mean].astype(int),proposed_hits=pair['hits'][proposed].astype(int))).reset_index()
    save(folder,'top3_paired',detail)
    for field in ['mean_hits','proposed_hits']:
        detail['changed_'+field]=detail[field].where(detail.changed,0)
    grouped=detail.groupby(keys)
    totals=grouped[['changed','reordered','mean_hits','proposed_hits','changed_mean_hits','changed_proposed_hits']].sum()
    totals['conditions']=grouped.size()
    save(folder,'top3_paired_summary',totals.reset_index())
    shift=pd.read_csv(folder/'rank_shift.csv')
    mae=shift.pivot(index=keys+['model'],columns='method',values='mae')
    delta=(mae[METHODS[1]]-mae[proposed]).dropna().rename('mae_reduction').reset_index()
    save(folder,'mae_paired',delta)
    save(folder,'mae_paired_summary',delta.groupby(keys).mae_reduction.agg(
        improved=lambda x:(x>1e-12).sum(),tied=lambda x:(x.abs()<=1e-12).sum(),
        worse=lambda x:(x< -1e-12).sum(),valid='count').reset_index())
    for cohort in ['common7','nih_only7']:
        if cohort in metrics.cohort.values:save(folder,cohort,metrics[metrics.cohort==cohort])
