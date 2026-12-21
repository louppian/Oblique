"""Project frozen Train statistics, then compare with observed Test rankings."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from common import (KEY,METHODS,PATHS,PAIRS,REFERENCE,CLASSES,MIMIC,NIH,COMMON,ONLY,
                    names,normals,save)
from utils.geometry import project

PRIMARY=['variance','normalized_change']


def predict(cache,g,t,noise):
    bank=normals(cache)
    items=names(MIMIC)+ONLY
    h=np.vstack([bank[MIMIC],bank[NIH][[names(NIH).index(n) for n in ONLY]]])
    mu=g['mu']
    clean=project(g['clean_cov'],h)
    fixed=[np.sqrt(np.maximum(clean+(h@mu)**2,0)),clean,project(g['mean_cov'],h)]
    path=project(g['path_cov'],h)
    r=t['concentration'][...,None]
    dirs=t['directions']
    radial=(r[:,1:]-r[:,:1])*(dirs[:,:1]@h.T)
    angular=r[:,1:]*((dirs[:,1:]-dirs[:,:1])@h.T)
    mean_change=(t['center']-mu)@h.T
    np.testing.assert_allclose(radial+angular,mean_change,atol=1e-10)
    margin=pd.DataFrame(dict(path=np.repeat(PATHS,20*len(h)),k=np.tile(np.repeat(np.arange(1,21),len(h)),len(PATHS)),
        item=items*(20*len(PATHS)),concentration_change=radial.ravel(),direction_change=angular.ravel(),
        mean_change=mean_change.ravel()))
    arc=t['arc']
    length=arc.sum(1)[:,None]
    energy=(arc[...,None]*(t['tangent']@h.T)**2).sum(1)
    traj=np.sqrt(np.divide(energy,length,out=np.full_like(energy,np.nan),where=length>0))
    cov=project(t['cross'][:,:19],h)
    den=np.sqrt(np.maximum(project(t['cov'][:,:19],h)*clean,0))
    rho=np.divide(cov,den,out=np.full_like(cov,np.nan),where=den>1e-14)
    pair=np.arccos(rho.clip(-1,1)).mean(1)/np.pi
    predicted=pd.DataFrame(dict(path=np.repeat(PATHS,len(h)),item=items*len(PATHS),
        **{k:np.tile(v,len(PATHS)) for k,v in zip(METHODS[:3],fixed)},
        **{METHODS[-1]:path.ravel()},Trajectory=traj.ravel(),Pair=pair.ravel()))
    shared=[]
    for a,b in PAIRS:
        x,y=path[PATHS.index(a)],path[PATHS.index(b)]
        shared.append(pd.DataFrame(dict(first=a,second=b,item=items,first_variance=x,
                                        second_variance=y,difference=x-y)))
    endpoint=[]
    for ref,z in noise.items():
        v=(z@h.T).var(0)
        endpoint.append(pd.DataFrame(dict(reference=ref,item=items,clean_variance=clean,
                                          noise_variance=v,endpoint_variance=clean+v)))
    endpoint=pd.concat(endpoint,ignore_index=True)
    comparison=[]
    for target in CLASSES:
        for kind,ref in REFERENCE.items():
            d=endpoint[endpoint.reference==ref].set_index('item').loc[names(target)]
            x,y=rankdata(-d.clean_variance),rankdata(-d.endpoint_variance)
            comparison.append(dict(label_set=target,path=kind,reference=ref,identical=np.array_equal(x,y),
                rho=np.corrcoef(x,y)[0,1] if np.ptp(x) and np.ptp(y) else np.nan))
    return bank,dict(predictions=predicted,endpoint_variance=endpoint,endpoint_ranks=pd.DataFrame(comparison),
        shared_reference=pd.concat(shared,ignore_index=True),mean_margin_components=margin)


def cohorts(observed,predicted,target):
    data=observed.merge(predicted,on=['model','path','item'],validate='1:1')
    groups=[data.assign(cohort='full'),data[data.item.isin(COMMON)].assign(cohort='common7')]
    if target==NIH:groups.append(data[data.item.isin(ONLY)].assign(cohort='nih_only7'))
    return pd.concat(groups,ignore_index=True)


def score(x,y):
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.ptp(x) and np.ptp(y)):
        return np.nan,np.nan
    return spearmanr(x,y)


def summarize(metrics):
    keys=KEY+['method','outcome']
    model=metrics.groupby(keys+['model']).rho.agg(rho_model='median',valid='count')
    summary=metrics.groupby(keys).agg(rho_pooled45=('rho','median'),valid=('rho','count'),
                                      positive=('rho',lambda x:(x>1e-12).sum()))
    summary['rho']=model.rho_model.groupby(level=keys).median()
    summary['models']=model.rho_model.groupby(level=keys).count()
    if 'hits' in metrics:
        summary['overlap']=metrics.groupby(keys).overlap.mean()
        summary['hits']=metrics.groupby(keys).hits.sum(min_count=1)
    return model.reset_index(),summary.reset_index()


def rankings(folder,data):
    rows,shifts,ranks,pairs=[],[],[],[]
    for tag,g in data.groupby(KEY+['model'],sort=False):
        info=dict(zip(KEY+['model'],tag))
        # A stable sort resolves a tie at the Top-3 boundary by English finding name.
        items=np.asarray(sorted(g['item'].unique()))
        frame=g.set_index(['path','item'])
        def matrix(field):
            return frame[field].unstack().loc[PATHS,items].to_numpy()
        for outcome in PRIMARY:
            y=matrix(outcome)
            ry=rankdata(-y,axis=1)
            dy=len(PATHS)*ry-ry.sum(0)
            for i,j in combinations(range(len(PATHS)),2):
                pairs.append(dict(**info,path=PATHS[i],other=PATHS[j],outcome=outcome,rho=score(y[i],y[j])[0]))
            predictors=METHODS+(['Trajectory'] if outcome=='normalized_change' and info['cohort']=='full' else [])
            for method in predictors:
                x=matrix(method)
                base=dict(**info,outcome=outcome,method=method)
                if method in METHODS:
                    rx=rankdata(-x,axis=1)
                    # Keep integer multiples of half ranks for exact ties before Spearman.
                    dx=len(PATHS)*rx-rx.sum(0)
                    shifts.append(dict(**base,rho=score(dx.ravel(),dy.ravel())[0],
                                       mae=abs(dx-dy).mean()/len(PATHS)))
                    ranks.append(pd.DataFrame(dict(**base,path=np.repeat(PATHS,len(items)),item=np.tile(items,len(PATHS)),
                        predicted=x.ravel(),observed=y.ravel(),pred_rank=rx.ravel(),obs_rank=ry.ravel(),
                        pred_shift=dx.ravel()/len(PATHS),obs_shift=dy.ravel()/len(PATHS))))
                for path,u,v in zip(PATHS,x,y):
                    rho,p=score(u,v)
                    a,b=[np.argsort(-z,kind='stable')[:3] for z in (u,v)]
                    hits=len(set(a)&set(b)) if np.isfinite(rho) else np.nan
                    rows.append(dict(**base,path=path,rho=rho,p=p,hits=hits,overlap=hits/3,
                        pred_top='|'.join(items[a]),obs_top='|'.join(items[b])))
    metrics=pd.DataFrame(rows)
    pairs=pd.DataFrame(pairs)
    shifts=pd.DataFrame(shifts)
    save(folder,'rankings',pd.concat(ranks))
    save(folder,'cross_path',pairs)
    save(folder,'cross_path_summary',pairs.groupby(KEY+['model','outcome'],as_index=False).agg(
        median_rho=('rho','median'),valid=('rho','count')))
    save(folder,'rank_shift',shifts)
    save(folder,'metrics',metrics)
    model,overall=summarize(metrics)
    save(folder,'by_model',model)
    save(folder,'metrics_summary',overall)
    save(folder,'shift_summary',shifts.groupby(KEY+['method','outcome'],as_index=False).agg(
        shift_rho=('rho','median'),valid_models=('rho','count'),shift_mae=('mae','median')))
    return metrics,shifts
