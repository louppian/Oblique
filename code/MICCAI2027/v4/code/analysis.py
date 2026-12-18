"""Cached V3 geometry, robustness and ranking for each independent test cohort."""
from dataset import ROOT, MODELS as models, CLASSES, DISPLAY, cohort, prompts
from build_paths import cache_for
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0,str(ROOT.parent/'experiments'))
from paper_common import unit,norm,rms,angle,REFERENCE,REFS,components,movement,levels,EmbeddingCache

paths=['gaussian','uniform','salt_and_pepper','grid_pattern','downscaling','contrast_increase','contrast_decrease','brightness_increase','brightness_decrease']
def evaluate(scores,y):
    r,p=spearmanr(scores,y)
    hit=len(set(np.argsort(-scores)[:3]) & set(np.argsort(-y)[:3]))
    return r,p,hit/3

def run(dataset):
    ids,labels,_=cohort(dataset)
    NAMES=CLASSES[dataset]+['No Finding']
    nmain=len(NAMES)-1
    folder=ROOT/'results'/dataset
    folder.mkdir(parents=True,exist_ok=True)
    def save(name,rows):pd.DataFrame(rows).to_csv(folder/f'{name}.csv',index=False)
    robust=[]
    refs,angles,pca,motion,orth,metrics,detail,rankings,assoc=[],[],[],[],[],[],[],[],[]
    for seed,model in enumerate(models):
        print(model,flush=True)
        cache=cache_for(model,dataset)
        reference=EmbeddingCache(model)
        for kind,key,expected in [('image','image_ids',ids),('text','prompts',prompts(dataset))]:
            if not np.array_equal(np.load(cache.root/kind/dataset/(key+'.npy')),expected):
                raise ValueError(f'{dataset}/{model} {key} mismatch')
        x=unit(cache.image(dataset).astype(float))
        t=unit(cache.text(dataset).astype(float)).reshape(2,len(NAMES),10,-1)
        w=(t[0]-t[1]).mean(1)
        if x.shape!=(len(ids),w.shape[1]) or np.any(norm(w)==0):raise ValueError(model)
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
        length=norm(w)
        s0=x@w.T
        auc0=roc_auc_score(labels,s0,average=None)
        for key,v in zip(REFS,b):
            G,L=components(x,v,w)
            glob=np.hypot(G[2],G[3])/length
            ratio=np.hypot(L[2],L[3])/length
            a.append(pd.DataFrame(dict(model=model,reference=key,item=NAMES,global_angle=angle(glob),
                local_angle=angle(ratio).mean(0),global_projection=glob,projection=ratio.mean(0))))
        a=pd.concat(a)
        orth.append(a)
        # Orthogonalize b-mu against each sample's x-mu, using dot products only.
        u=unit(x-mu)
        h=unit(w[:nmain])
        uw=u@h.T
        clean=x@h.T
        rng=np.random.default_rng(np.random.SeedSequence(0,spawn_key=(seed,)))
        directions=np.vstack([b,unit(rng.normal(size=(100,len(mu))))])
        local=[]
        for v in unit(directions-mu):
            dot=(u@v)[:,None]
            second=(v@h.T-dot*uw)/np.sqrt(1-dot**2)
            local.append(rms(np.hypot(uw,second)))
        for path in paths:
            ref=REFERENCE[path]
            j=REFS.index(ref)
            tag=dict(model=model,path=path)
            G,L=components(x,b[j],w)
            vectors,changes=[],[]
            for k,level in enumerate(levels(path)):
                z=x if not k else unit(cache.image_noise(dataset,path,level).astype(float))
                if z.shape!=x.shape:raise ValueError((model,path,k,z.shape))
                vectors.append(z.mean(0))
                s=z@w.T
                auc=roc_auc_score(labels,s,average=None)
                delta=z-x
                move=norm(delta)
                valid=move>0
                energy=move@move
                dm=s-s0
                total=rms(dm)/length
                if 0<k<20:changes.append(total)
                row=dict(**tag,k=k,level=level,reference=ref,item=NAMES)
                robust.append(pd.DataFrame(dict(**row,auroc=auc,macro_auc=auc[:nmain].mean(),auc_drop=auc0-auc,
                    keep=((s>0)==(s0>0)).mean(0),margin_rms=rms(s),normalized_change=total)))
                for basis,plane in [('global',G),('local',L)]:
                    part,pro,ext,_=movement(delta,plane,length)
                    inside,outside=rms(part)/length,rms(dm-part)/length
                    motion.append(pd.DataFrame(dict(**row,basis=basis,inside=inside,outside=outside,total=total,
                        energy_fraction=pro@pro/energy if energy else np.nan,
                        eta=np.degrees(np.arctan2(ext[valid],pro[valid])).mean() if valid.any() else np.nan,
                        cross=total**2-inside**2-outside**2)))
            project(np.array(vectors),path,np.arange(21))
            pca[-1]['angle']=angle(unit(np.array(vectors))@b[j])
            y=np.mean(changes,axis=0)
            q=a[a.reference==ref].set_index('item').loc[NAMES]
            for n in (nmain,len(NAMES)):
                for basis in ('global','local'):
                    r,p=spearmanr(q[basis+'_angle'].values[:n],y[:n])
                    assoc.append(dict(**tag,n=n,basis=basis,rho=r,p=p))
            y=y[:nmain]
            scores={'Clean Margin':rms(clean),'Image Component':rms(uw),'Reference Projection':abs(b[j]@h.T),
                    'Direct Displacement':rms(clean-b[j]@h.T),'Global Plane':q.global_projection.values[:nmain],'Local Plane':local[j]}
            ranking=pd.DataFrame(dict(**tag,item=NAMES[:nmain],observed=y,**scores))
            ranking['A']=ranking['Image Component']**2
            ranking['B']=ranking['Local Plane']**2-ranking.A
            for field in ['observed','Local Plane','Image Component']:
                ranking[field+'_rank']=ranking[field].rank(ascending=False)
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
    for name,rows in dict(concentration=refs,association=assoc,metrics=metrics,reference_trials=detail).items():
        save(name,rows)
    for name,rows in dict(robustness=robust,angles=angles,pca=pca,motion=motion,orthogonality=orth,rankings=rankings).items():
        save(name,pd.concat(rows,ignore_index=True))

    pairs=[]
    for m,g in pd.concat(rankings).groupby('model',sort=False):
        corr=g.pivot(index='item',columns='path',values='observed').corr(method='spearman')
        for i,p in enumerate(paths):
            for q in paths[i+1:]:pairs.append(dict(model=m,path_a=p,path_b=q,rho=corr.loc[p,q]))
    save('cross_path',pairs)

if __name__=='__main__':
    for dataset in CLASSES:run(dataset)
