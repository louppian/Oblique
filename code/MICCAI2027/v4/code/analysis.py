"""Analyze Train geometry separately from frozen-score Test evaluation."""
from dataset import ROOT, MODELS as models, CLASSES, DISPLAY, TRAIN
from geometry import load, METHODS, PATHS as paths
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(ROOT.parent/'experiments'))
from paper_common import unit,norm,rms,angle,REFERENCE,REFS,components,movement,levels,EmbeddingCache

def evaluate(scores,y):
    ok=np.isfinite(y)
    scores,y=scores[ok],y[ok]
    if len(y)<3:return np.nan,np.nan,np.nan
    r,p=spearmanr(scores,y)
    hit=len(set(np.argsort(-scores)[:3]) & set(np.argsort(-y)[:3]))
    return r,p,hit/3

def run(dataset):
    train=dataset==TRAIN
    target='mimic_test' if train else dataset
    NAMES=CLASSES[target]
    nmain=len(NAMES)
    outcomes=[]
    shared=[]
    ids=None
    folder=ROOT/'results'/dataset
    folder.mkdir(parents=True,exist_ok=True)
    def save(name,rows):pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)
    robust=[]
    endpoints={}
    refs,angles,pca,motion,orth,metrics,detail,rankings,assoc=[],[],[],[],[],[],[],[],[]
    for model in models:
        print(model,flush=True)
        cache=EmbeddingCache(model)
        frozen=load(cache)
        image=cache.root/'image'/dataset
        current=np.load(image/'image_ids.npy')
        if train:
            import hashlib
            if hashlib.sha256(current.tobytes()).hexdigest()!=frozen['train_ids_hash']:raise ValueError(model)
        if ids is None:ids=current
        if not np.array_equal(current,ids):raise ValueError(dataset)
        x=unit(cache.image(dataset).astype(float))
        w=frozen[target+'_h']
        b=frozen['directions'][:7]
        local=frozen[target+'_local']
        length=norm(w)
        s0=x@w.T
        if len(ids)!=len(x):raise ValueError(dataset)
        if not train:
            labels=np.load(image/'labels.npy')[:,:nmain].astype(bool)
            positive=labels.sum(0)
            ok=(positive>0)&(positive<len(x))
            def auc(s):
                z=np.full(nmain,np.nan)
                if ok.any():z[ok]=np.atleast_1d(roc_auc_score(labels[:,ok],s[:,ok],average=None))
                return z
            auc0=auc(s0)
        else:
            reference=cache
            means=np.array([unit(reference.image_only_noise(k).astype(float)).mean(0) for k in REFS])
            mu=x.mean(0)
            b=unit(means)
            clean_angle=angle(x@unit(mu))
            original=dict(model=model,reference=DISPLAY[dataset],R=norm(mu),mean_deg=clean_angle.mean(),p95_deg=np.percentile(clean_angle,95))
            for key,v,m in zip(REFS,b,means):
                theta=angle(unit(reference.image_only_noise(key).astype(float))@v)
                refs.append(dict(model=model,reference=key,R=norm(m),mean_deg=theta.mean(),p95_deg=np.percentile(theta,95)))
            refs.append(original)
            angles.append(pd.DataFrame(angle(b@b.T),columns=REFS).assign(model=model,reference=REFS))
            anchors=np.vstack([unit(mu),b])
            center=anchors.mean(0)
            _,s,V=np.linalg.svd(anchors-center,full_matrices=False)
            var=s**2/(s@s)
            def project(z,label,k):
                pc=(unit(z)-center)@V[:2].T
                pca.append(pd.DataFrame(dict(model=model,label=label,k=k,x=pc[:,0],y=pc[:,1],pc1=var[0],pc2=var[1])))
            project(anchors,['clean']+REFS,-1)
            a=[]
            for key,v in zip(REFS,b):
                G,L=components(x,v,w)
                glob=np.hypot(G[2],G[3])/length
                ratio=np.hypot(L[2],L[3])/length
                a.append(pd.DataFrame(dict(model=model,reference=key,item=NAMES,global_angle=angle(glob),
                    local_angle=angle(ratio).mean(0),global_projection=glob,projection=ratio.mean(0))))
            a=pd.concat(a)
            orth.append(a)
        for path in paths:
            ref=REFERENCE[path]
            j=REFS.index(ref)
            tag=dict(model=model,path=path)
            if train:G,L=components(x,b[j],w)
            vectors,changes=[],[]
            for k,level in enumerate(levels(path)):
                z=x if not k else unit(cache.image_noise(dataset,path,level).astype(float))
                if z.shape!=x.shape:raise ValueError((model,path,k,z.shape))
                if train:vectors.append(z.mean(0))
                s=z@w.T

                if train:
                    delta=z-x
                    move=norm(delta)
                    valid=move>0
                    energy=move@move
                dm=s-s0
                total=rms(dm)/length
                if 0<k<20:changes.append(total)
                row=dict(**tag,k=k,level=level,reference=ref,item=NAMES)
                stats=dict(**row,normalized_change=total,mean_change=dm.mean(0),variance=dm.var(0))
                if not train:
                    value=auc(s)
                    flip=(s>=0)!=(s0>=0)
                    stats.update(auroc=value,auc_drop=auc0-value,flip=flip.mean(0),
                                 correct_to_wrong=(flip&((s0>=0)==labels)).mean(0),
                                 positive=positive,negative=len(x)-positive)
                robust.append(pd.DataFrame(stats))
                if not train:continue
                for basis,plane in [('global',G),('local',L)]:
                    part,pro,ext,_=movement(delta,plane,length)
                    inside,outside=rms(part)/length,rms(dm-part)/length
                    motion.append(pd.DataFrame(dict(**row,basis=basis,inside=inside,outside=outside,total=total,
                        energy_fraction=pro@pro/energy if energy else np.nan,
                        eta=np.degrees(np.arctan2(ext[valid],pro[valid])).mean() if valid.any() else np.nan,
                        cross=total**2-inside**2-outside**2)))
            y=np.mean(changes,axis=0)
            if train:
                endpoints[model,path]=unit(vectors[-1])
                project(np.array(vectors),path,np.arange(21))
                pca[-1]['angle']=angle(unit(np.array(vectors))@b[j])
                q=a[a.reference==ref].set_index('item').loc[NAMES]
                for basis in ('global','local'):
                    r,p=spearmanr(q[basis+'_angle'],y)
                    assoc.append(dict(**tag,n=nmain,basis=basis,rho=r,p=p))
                continue
            scores=dict(zip(METHODS,frozen[target+'_scores'][:,j]))
            obs=pd.concat(robust[-20:-1]).groupby('item').mean(numeric_only=True).loc[NAMES]
            common=np.isin(NAMES,['Atelectasis','Cardiomegaly','Consolidation','Edema','Pleural Effusion','Effusion','Pneumonia','Pneumothorax'])
            for method,z in dict(scores,Observed=y).items():
                r,p,o=evaluate(z[common],y[common])
                shared.append(dict(**tag,method=method,rho=r,p=p,overlap=o))
                for key in ['flip','correct_to_wrong','auc_drop']:
                    r,p,_=evaluate(z,obs[key].values)
                    outcomes.append(dict(**tag,method=method,outcome=key,rho=r,p=p))
            ranking=pd.DataFrame(dict(**tag,item=NAMES[:nmain],observed=y,**scores))
            ranking['A']=ranking['Image Component']**2
            ranking['B']=ranking['Local Plane']**2-ranking.A
            for field in ['observed',*METHODS]:
                ranking[field+'_rank']=ranking[field].rank(ascending=False)
            if not np.array_equal(frozen[target+'_ranks'][-1,j],ranking['Local Plane_rank']):
                raise ValueError('Frozen ranking mismatch')
            rankings.append(ranking)
            for method,z in scores.items():
                r,p,o=evaluate(z,y)
                metrics.append(dict(**tag,method=method,rho=r,p=p,overlap=o))
            for method,candidates in [('Gaussian Only',[REFS.index('gaussian')]),('Mismatched',[i for i in range(7) if i!=j]),('Random',range(7,107)),('Matched',[j])]:
                vals=[]
                for i in candidates:
                    r,p,o=evaluate(local[i],y)
                    detail.append(dict(**tag,method=method,candidate=REFS[i] if i<7 else f'random_{i-7}',rho=r,p=p,overlap=o))
                    vals.append([r,o])
                avg=np.mean(vals,0)
                sd=np.std(vals,0,ddof=1) if len(vals)>1 else [0,0]
                metrics.append(dict(**tag,method=method,rho=avg[0],overlap=avg[1],rho_sd=sd[0],overlap_sd=sd[1]))
    steps=pd.concat(robust,ignore_index=True)
    save('steps',steps)
    save('observed',steps.query('0<k<20').groupby(['model','path','item'],as_index=False).mean(numeric_only=True))
    if train:
        save('concentration',refs)
        save('association',assoc)
        for name,rows in dict(angles=angles,pca=pca,motion=motion,orthogonality=orth).items():
            save(name,pd.concat(rows,ignore_index=True))
        save('endpoint',pd.concat(pca).query('k==20'))
        pairs=[]
        for (m,path),v in steps.query('0<k<20').groupby(['model','path']):
            other={'salt_and_pepper':'contrast_increase','downscaling':'contrast_decrease'}.get(path)
            if other:
                q=steps[(steps.model==m)&(steps.path==other)&steps.k.between(1,19)]
                def observed(frame):return frame.groupby('item').normalized_change.mean()
                rho,p=spearmanr(observed(v),observed(q))
                pairs.append(dict(model=m,path_a=path,path_b=other,endpoint_angle=angle(endpoints[m,path]@endpoints[m,other]),rho=rho,p=p))
        save('shared_reference',pairs)
        return
    save('clean_auroc',steps.query('k==0').drop_duplicates(['model','item']))
    for name,rows in dict(metrics=metrics,reference_trials=detail,classification=outcomes,common=shared).items():
        save(name,rows)
    save('rankings',pd.concat(rankings,ignore_index=True))
    shifts=[]
    pairs=[]
    for m,g in pd.concat(rankings).groupby('model',sort=False):
        def shift(field):
            rank=g[field+'_rank']
            return (9*rank-rank.groupby(g['item']).transform('sum')).to_numpy()
        y=shift('observed')
        for method in METHODS:
            z=shift(method)
            shifts.append(dict(model=m,method=method,mae=np.abs(z-y).mean()/9,
                               rho=spearmanr(z,y)[0] if np.ptp(z) else np.nan))
        corr=g.pivot(index='item',columns='path',values='observed').corr(method='spearman')
        for i,p in enumerate(paths):
            for q in paths[i+1:]:pairs.append(dict(model=m,path_a=p,path_b=q,rho=corr.loc[p,q]))
    save('cross_path',pairs)
    save('rank_shift',shifts)

if __name__=='__main__':
    for dataset in [TRAIN,*CLASSES]:run(dataset)
