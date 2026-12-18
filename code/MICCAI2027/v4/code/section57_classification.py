"""Results 5.7 — Prediction flips, AUROC and margin associations."""
from geometry import CLASSES,REFERENCE,PATHS as paths,norm,rms,np
from section_common import banks,stages,save,summary,conditions,evaluate,pd
from sklearn.metrics import roc_auc_score

def run(dataset):
    NAMES=CLASSES[dataset]
    nmain=len(NAMES)
    robust,outcomes=[],[]
    for model,cache,frozen,x,w,b in banks(dataset):
        image=cache.root/'image'/dataset
        length=norm(w)
        s0=x@w.T
        labels=np.load(image/'labels.npy')[:,:nmain].astype(bool)
        positive=labels.sum(0)
        ok=(positive>0)&(positive<len(x))
        def auc(s):
            z=np.full(nmain,np.nan)
            if ok.any():z[ok]=np.atleast_1d(roc_auc_score(labels[:,ok],s[:,ok],average=None))
            return z
        auc0=auc(s0)
        for path in paths:
            tag=dict(model=model,path=path)
            ref=REFERENCE[path]
            for k,level,z in stages(cache,dataset,path,x):
                s=z@w.T
                dm=s-s0
                total=rms(dm)/length
                row=dict(**tag,k=k,level=level,reference=ref,item=NAMES)
                stats=dict(**row,normalized_change=total,mean_change=dm.mean(0),variance=dm.var(0))
                value=auc(s)
                flip=(s>=0)!=(s0>=0)
                stats.update(auroc=value,auc_drop=auc0-value,flip=flip.mean(0),
                             correct_to_wrong=(flip&((s0>=0)==labels)).mean(0),
                             positive=positive,negative=len(x)-positive)
                robust.append(pd.DataFrame(stats))
    steps,observed=summary(dataset,robust)
    for tag,j,frozen,scores,obs in conditions(dataset,observed):
        y=obs.normalized_change.values
        for method,z in dict(scores,Observed=y).items():
            for key in ['flip','correct_to_wrong','auc_drop']:
                r,p,_=evaluate(z,obs[key].values)
                outcomes.append(dict(**tag,method=method,outcome=key,rho=r,p=p))
    save(dataset,'clean_auroc',steps.query('k==0').drop_duplicates(['model','item']))
    save(dataset,'classification',outcomes)
    return observed

if __name__=='__main__':[run(d) for d in CLASSES]
