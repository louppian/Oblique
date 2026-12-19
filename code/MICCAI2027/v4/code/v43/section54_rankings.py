"""Identical scoring rules for pilot and main; rerank within every cohort."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from common import KEY,PATHS,save

PRIMARY=['variance','normalized_change']
CLASS=['flip','correct_to_wrong','auc_drop','relative_drop']

def score(x,y):
    valid=np.isfinite(x)&np.isfinite(y)
    if not valid.all() or not np.ptp(x) or not np.ptp(y):return np.nan,np.nan
    return spearmanr(x,y)

def shift(v):
    r=rankdata(-v,axis=1)
    return 9*r-r.sum(0)

def run(folder,data,methods,pilot=False):
    rows,shifts,ranks,pairs=[],[],[],[]
    for tag,g in data.groupby(KEY+['model'],sort=False):
        info=dict(zip(KEY+['model'],tag))
        frame=g.set_index(['path','item'])
        def matrix(field):
            return frame[field].unstack().loc[PATHS].to_numpy()
        items=np.asarray(sorted(g['item'].unique()))
        if len(g)!=9*len(items):raise ValueError(tag)
        for outcome in PRIMARY+CLASS:
            y=matrix(outcome)
            if outcome in PRIMARY:
                for i,j in combinations(range(9),2):
                    pairs.append(dict(**info,path=PATHS[i],other=PATHS[j],outcome=outcome,rho=score(y[i],y[j])[0]))
            predictors=list(methods)
            if not pilot:
                predictors+=['Trajectory'] if outcome in PRIMARY else ['Pair','Trajectory','variance','normalized_change']
            for method in predictors:
                x=matrix(method)
                label={'variance':'Observed Variance','normalized_change':'Observed RMS'}.get(method,method)
                base=dict(**info,outcome=outcome,method=label)
                if outcome in PRIMARY:
                    dx,dy=shift(x),shift(y)
                    shifts.append(dict(**base,rho=score(dx.ravel(),dy.ravel())[0],mae=abs(dx-dy).mean()/9))
                    ranks.append(pd.DataFrame(dict(**base,path=np.repeat(PATHS,len(items)),item=np.tile(items,9),
                        predicted=x.ravel(),observed=y.ravel(),pred_rank=rankdata(-x,axis=1).ravel(),
                        obs_rank=rankdata(-y,axis=1).ravel(),pred_shift=dx.ravel()/9,obs_shift=dy.ravel()/9)))
                for path,u,v in zip(PATHS,x,y):
                    rho,p=score(u,v)
                    a,b=[np.argsort(-z,kind='stable')[:3] for z in (u,v)]
                    hits=len(set(a)&set(b)) if np.isfinite(rho) else np.nan
                    rows.append(dict(**base,path=path,rho=rho,p=p,hits=hits,overlap=hits/3,
                        pred_top='|'.join(items[a]),obs_top='|'.join(items[b])))
    metrics=pd.DataFrame(rows)
    save(folder,'rankings',pd.concat(ranks))
    save(folder,'cross_path',pairs)
    save(folder,'rank_shift',shifts)
    save(folder,'metrics',metrics)
    save(folder,'top3',metrics[metrics.outcome.isin(PRIMARY)])
    keys=KEY+['method','outcome']
    model=metrics.groupby(keys+['model']).rho.agg(rho_model='median',valid='count')
    save(folder,'by_model',model.reset_index())
    overall=metrics.groupby(keys).agg(rho_pooled45=('rho','median'),valid=('rho','count'),
        positive=('rho',lambda x:(x>1e-12).sum()),overlap=('overlap','mean'),hits=('hits','sum'))
    overall['rho']=model.rho_model.groupby(level=keys).median()
    overall['models']=model.rho_model.groupby(level=keys).count()
    overall=overall.reset_index()
    save(folder,'metrics_summary',overall[overall.outcome.isin(PRIMARY)])
    save(folder,'classification_summary',overall[overall.outcome.isin(CLASS)])
    shift_summary=pd.DataFrame(shifts).groupby(keys).agg(shift_rho=('rho','median'),
        valid_models=('rho','count'),shift_mae=('mae','median')).reset_index()
    save(folder,'shift_summary',shift_summary)
    return metrics,overall,shift_summary
