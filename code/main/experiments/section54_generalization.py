"""v4.6 paired differences within each outcome and rank-shift errors."""
import pandas as pd
from common import KEY,METHODS,TRAIN_METHODS,OUTCOMES,save


def run(folder,metrics,classification,shift):
    # Table 4A: pair before taking median differences. Each representative
    # rho separately uses the median across paths, then across models.
    keys=KEY+['outcome']
    scores=pd.concat([metrics,classification],ignore_index=True)
    full=scores[scores.cohort=='full']
    rows=[]
    for outcome,baseline,method in zip(OUTCOMES,TRAIN_METHODS,METHODS,strict=True):
        frame=full[full.outcome==outcome].pivot(index=keys+['model','path'],columns='method',values='rho')
        frame=frame[[baseline,method]].set_axis(['train_rho','test_rho'],axis=1)
        if frame.isna().any().any():raise ValueError(f'Incomplete paired ranks for {outcome}')
        rows.append(frame.assign(baseline=baseline,method=method,delta=frame.test_rho-frame.train_rho))
    pairs=pd.concat(rows).reset_index()
    save(folder,'paired_comparison',pairs)
    group=keys+['baseline','method']
    median=pairs.groupby(group+['model'])[['train_rho','test_rho']].median().groupby(level=group).median()
    delta=pairs.groupby(group).delta.agg(median_delta='median',conditions='count')
    save(folder,'paired_summary',median.join(delta).reset_index())

    # Table 3B: top-three membership and order are distinct.
    top=full[full.outcome=='variance'].pivot(index=keys+['model','path'],columns='method',values=['pred_top','hits'])
    variance,weighted=METHODS[0],METHODS[2]
    a,b=top['pred_top'][variance],top['pred_top'][weighted]
    members=lambda s:frozenset(s.split('|'))
    changed=a.map(members)!=b.map(members)
    detail=pd.DataFrame(dict(changed=changed,reordered=(a!=b)&~changed,
        variance_hits=top['hits'][variance].astype(int),weighted_hits=top['hits'][weighted].astype(int))).reset_index()
    save(folder,'top3_paired',detail)
    for field in ['variance_hits','weighted_hits']:
        detail['changed_'+field]=detail[field].where(detail.changed,0)
    grouped=detail.groupby(keys)
    totals=grouped[['changed','reordered','variance_hits','weighted_hits','changed_variance_hits','changed_weighted_hits']].sum()
    totals['conditions']=grouped.size()
    save(folder,'top3_paired_summary',totals.reset_index())

    # Table 4B: the fixed ranking predicts zero shift for every path.
    mae=shift[keys+['model','fixed_mae','mae']].copy()
    mae['mae_reduction']=mae.fixed_mae-mae.mae
    save(folder,'mae_paired',mae)
    save(folder,'mae_paired_summary',mae.groupby(keys).mae_reduction.agg(
        improved=lambda x:(x>1e-12).sum(),tied=lambda x:(x.abs()<=1e-12).sum(),
        worse=lambda x:(x< -1e-12).sum(),valid='count').reset_index())
