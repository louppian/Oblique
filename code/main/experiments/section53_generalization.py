"""Table 4. Matched input comparisons, clean-label diagnostic and rank shifts."""
import numpy as np
import pandas as pd
from common import KEY,METHODS,TRAIN_METHODS,OUTCOMES,LABELED,MODELS,PATHS,auc,names,save
from conditional import labeled_auc
from section52_prediction import score


def diagnostic(target,labels,clean,beta,s2):
    items=names(target)
    y=labels[:,:len(items)].astype(bool)
    n=y.sum(0)
    if clean.shape!=y.shape or (n==0).any() or (n==len(y)).any():raise ValueError(target)
    baseline=auc(y,clean)
    expected=np.column_stack([labeled_auc(x,y[:,d],beta[...,d],s2[...,d],baseline[d]).mean(1)
                              for d,x in enumerate(clean.T)])
    if not np.isfinite(expected).all():raise ValueError('Missing clean-label predictions')
    # Drop is signed. A recovered pair contributes a negative change.
    frame=pd.DataFrame(dict(path=np.repeat(PATHS,len(items)),item=items*len(PATHS),
                            clean_auc=np.tile(baseline,len(PATHS)),predicted_auc=expected.ravel()))
    frame[LABELED]=frame.clean_auc-frame.predicted_auc
    return frame


def matched(data):
    """Rerank within each cohort. Input 3 is evaluated on the two full sets only."""
    rows=[]
    keys=KEY+['model','path']
    for tag,g in data.groupby(keys,sort=False):
        info=dict(zip(keys,tag))
        for outcome,train,clean in zip(OUTCOMES,TRAIN_METHODS,METHODS,strict=True):
            obs=g[outcome].to_numpy()
            first,second=[score(g[field].to_numpy(),obs)[0] for field in (train,clean)]
            rows.append(dict(**info,outcome=outcome,reference=1,input=2,baseline_rho=first,rho=second))
            if info['cohort']=='full' and outcome=='auc_drop':
                third=score(g[LABELED].to_numpy(),obs)[0]
                for ref,base in [(1,first),(2,second)]:
                    rows.append(dict(**info,outcome=outcome,reference=ref,input=3,baseline_rho=base,rho=third))
    pairs=pd.DataFrame(rows)
    pairs['delta']=pairs.rho-pairs.baseline_rho
    if not np.isfinite(pairs.delta).all():raise ValueError('Incomplete paired correlations')
    return pairs


def run(folder,data,shift):
    pairs=matched(data)
    keys=KEY+['outcome']
    group=keys+['reference','input']
    per_model=pairs.groupby(group+['model'])
    if not per_model.path.nunique().eq(len(PATHS)).all():raise ValueError('Missing paths')
    model=per_model.agg(baseline_rho=('baseline_rho','median'),rho=('rho','median'),median_delta=('delta','median'))
    # The two correlations use nested medians. Differences are paired before aggregation.
    median=model.groupby(level=group)[['baseline_rho','rho']].median()
    delta=pairs.groupby(group).delta.agg(median_delta='median',conditions='size',
        improved=lambda x:(x>1e-12).sum(),tied=lambda x:(x.abs()<=1e-12).sum(),worse=lambda x:(x< -1e-12).sum())
    if not delta.conditions.eq(len(MODELS)*len(PATHS)).all():raise ValueError('Incomplete model/path grid')
    save(folder,'paired_comparison',pairs)
    save(folder,'paired_by_model',model.reset_index())
    save(folder,'paired_summary',median.join(delta).reset_index())

    # Table 4B: the fixed ranking predicts zero shift for every path.
    mae=shift[keys+['model','fixed_mae','mae']].copy()
    mae['mae_reduction']=mae.fixed_mae-mae.mae
    save(folder,'mae_paired',mae)
    save(folder,'mae_paired_summary',mae.groupby(keys).mae_reduction.agg(
        improved=lambda x:(x>1e-12).sum(),tied=lambda x:(x.abs()<=1e-12).sum(),
        worse=lambda x:(x< -1e-12).sum(),valid='count').reset_index())
