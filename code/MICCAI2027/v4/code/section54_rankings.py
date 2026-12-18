"""Results 5.4 — Observed rankings and corruption-specific rank shifts."""
from geometry import METHODS,CLASSES,PATHS as paths,np,rms
from section_common import save,conditions,pd,spearmanr,banks,stages

def observed_only(dataset):
    rows=[]
    for model,cache,_,x,w,_ in banks(dataset):
        for path in paths:
            y=np.mean([rms((z-x)@w.T) for k,_,z in stages(cache,dataset,path,x) if 0<k<20],axis=0)
            rows.append(pd.DataFrame(dict(model=model,path=path,item=CLASSES[dataset],normalized_change=y)))
    return pd.concat(rows)

def run(dataset,observed=None):
    if observed is None:observed=observed_only(dataset)
    NAMES=CLASSES[dataset]
    rankings=[]
    for tag,j,frozen,scores,obs in conditions(dataset,observed):
        y=obs.normalized_change.values
        ranking=pd.DataFrame(dict(**tag,item=NAMES,observed=y,**scores))
        ranking['A']=ranking['Image Component']**2
        ranking['B']=ranking['Local Plane']**2-ranking.A
        for field in ['observed',*METHODS]:
            ranking[field+'_rank']=ranking[field].rank(ascending=False)
        if not np.array_equal(frozen[dataset+'_ranks'][-1,j],ranking['Local Plane_rank']):
            raise ValueError('Frozen ranking mismatch')
        rankings.append(ranking)
    save(dataset,'rankings',pd.concat(rankings,ignore_index=True))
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
    save(dataset,'cross_path',pairs)
    save(dataset,'rank_shift',shifts)

if __name__=='__main__':[run(d) for d in CLASSES]
