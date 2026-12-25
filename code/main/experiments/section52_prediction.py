"""Frozen Train estimates, clean Test predictions and finding-wise rankings."""
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from common import (KEY,METHODS,TRAIN_METHODS,LOGIT_SCALE,PATHS,PAIRS,REFERENCE,CLASSES,
                    MIMIC,NIH,COMMON,ONLY,names,prompt_vectors,save)
from conditional import train_predictions,test_predictions
from utils.geometry import project,unit

PRIMARY=['variance','normalized_change']


def prediction_frame(items,methods,values):
    frame=pd.DataFrame(dict(path=np.repeat(PATHS,len(items)),item=items*len(PATHS)))
    for method,value in zip(methods,values,strict=True):
        if not np.isfinite(value).all():raise ValueError(method)
        frame[method]=value.ravel()
    return frame


def predict(cache,g,t,noise):
    if list(g['paths'])!=PATHS or list(t['paths'])!=PATHS:raise ValueError('Train path order')
    vectors=prompt_vectors(cache)
    bank={q:unit(w) for q,w in vectors.items()}
    items=names(MIMIC)+ONLY
    w=np.vstack([vectors[MIMIC],vectors[NIH][[names(NIH).index(n) for n in ONLY]]])
    h=unit(w)
    scale=np.linalg.norm(w,axis=1)*LOGIT_SCALE[cache.model]
    if (scale<=0).any():raise ValueError('Degenerate prompt direction')
    mu=g['mu']
    clean=project(g['clean_cov'],h)
    if (clean<=0).any():raise ValueError('Nonpositive Train margin variance')
    path=project(g['path_cov'],h)
    center=t['center']
    dirs=t['directions']
    r=t['concentration'][...,None]
    radial=(r[:,1:]-r[:,:1])*(dirs[:,:1]@h.T)
    angular=r[:,1:]*((dirs[:,1:]-dirs[:,:1])@h.T)
    mean_change=(center-mu)@h.T
    np.testing.assert_allclose(radial+angular,mean_change,atol=1e-10)
    margin=pd.DataFrame(dict(path=np.repeat(PATHS,20*len(h)),k=np.tile(np.repeat(np.arange(1,21),len(h)),len(PATHS)),
        item=items*(20*len(PATHS)),concentration_change=radial.ravel(),direction_change=angular.ravel(),
        mean_change=mean_change.ravel()))

    # Train NPZs index steps 1..20. Omit the endpoint but keep identity steps.
    b0,bk=h@mu,center[:,:19]@h.T
    vk=project(t['cov'][:,:19],h)
    c=project(t['cross'][:,:19],h)
    # Cache reuse at the original downscaling resolution implies X==Y.
    same=((center[:,:19]==mu).all(-1) & (np.abs(clean+vk-2*c).max(-1)<1e-14))
    bk[same],vk[same],c[same]=b0,clean,clean
    beta=c/clean
    s2=vk-beta*c
    if np.min(s2)<-1e-10:raise ValueError('Invalid conditional variance')
    s2=np.where(s2<1e-14,0.,s2)
    vk=np.maximum(vk,0.)
    np.testing.assert_allclose(path,(clean+vk-2*c).mean(1),atol=1e-12)
    train_flip,train_drop=train_predictions(b0,bk,clean,vk,c,scale)
    predicted=prediction_frame(items,TRAIN_METHODS,(path,train_flip,train_drop))
    scores,inputs={},{}
    for target in CLASSES:
        labels=names(target)
        ix=[items.index(n) for n in labels]
        x=unit(cache.image(target).astype(float))@bank[target].T
        slope,residual=beta[...,ix],s2[...,ix]
        values=test_predictions(x,b0[ix],bk[...,ix],slope,residual,scale[ix])
        inputs[target]=(x,slope,residual)
        corrected=path[:,ix]+((slope-1)**2).mean(1)*(x.var(0)-clean[ix])
        np.testing.assert_allclose(values[0],corrected,atol=1e-12)
        frame=prediction_frame(labels,METHODS,values)
        scores[target]=frame.merge(predicted,on=['path','item'],validate='1:1')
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
    return bank,scores,inputs,dict(predictions=predicted,endpoint_variance=endpoint,endpoint_ranks=pd.DataFrame(comparison),
        shared_reference=pd.concat(shared,ignore_index=True),mean_margin_components=margin)


def cohorts(observed,predicted,target):
    data=observed.merge(predicted,on=['model','path','item'],validate='1:1')
    if len(data)!=len(observed) or len(data)!=len(predicted):raise ValueError(f'Unmatched {target} predictions')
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
        for outcome in (PRIMARY if info['cohort']=='full' else ['variance']):
            y=matrix(outcome)
            ry=rankdata(-y,axis=1)
            dy=len(PATHS)*ry-ry.sum(0)
            for i,j in combinations(range(len(PATHS)),2):
                pairs.append(dict(**info,path=PATHS[i],other=PATHS[j],outcome=outcome,rho=score(y[i],y[j])[0]))
            methods=METHODS if info['cohort']=='full' else [METHODS[0]]
            for method in methods:
                x=matrix(method)
                base=dict(**info,outcome=outcome,method=method)
                if method==METHODS[0] and outcome=='variance':
                    rx=rankdata(-x,axis=1)
                    # Center before correlating. Scaling by nine preserves exact ties.
                    dx=len(PATHS)*rx-rx.sum(0)
                    shifts.append(dict(**base,rho=score(dx.ravel(),dy.ravel())[0],
                                       mae=abs(dx-dy).mean()/len(PATHS),fixed_mae=abs(dy).mean()/len(PATHS)))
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
        shift_rho=('rho','median'),valid_models=('rho','count'),shift_mae=('mae','median'),fixed_mae=('fixed_mae','median')))
    top_three(folder,metrics)
    return shifts


def top_three(folder,metrics):
    keys=KEY+['outcome']
    full=metrics[metrics.cohort=='full']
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
