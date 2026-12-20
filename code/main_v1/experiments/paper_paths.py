from paper_common import *
from sklearn.metrics import roc_auc_score
from scipy.stats import spearmanr
from scipy.stats._stats import _kendall_dis

def discordance(a,b):
    # Lexicographic ordering excludes ties in a; dense ranks exclude ties in b.
    order=np.lexsort((b,a))
    first=np.cumsum(np.r_[True,np.diff(a[order])!=0],dtype=np.intp)
    second=np.unique(b,return_inverse=True)[1].astype(np.intp)[order]+1
    return int(_kendall_dis(first,second))

def flips(a,b,y):
    return discordance(a,b)-discordance(a[y],b[y])-discordance(a[~y],b[~y])

def project(x,r,b):
    g=r@b
    beta=(x@b-g*(x@r))/(1-g*g)
    alpha=x@r-g*beta
    return alpha,beta,norm(x-alpha[:,None]*r-beta[:,None]*b)

def run(model,path):
    cache,x,t,w,means,bt=load(model)
    Y=nih.labels(nih.ids()).astype(bool)
    refs=unit(means)
    key=REFERENCE[path]
    b=refs[REFS.index(key)]
    mu=x.mean(0)
    r=unit(mu)
    g=unit(b-(b@r)*r)
    s0=x@w.T
    length=norm(w)
    clean_auc=roc_auc_score(Y,s0,average=None)
    pref=b@w.T
    planes=[basis(x-mu,x-ref) for ref in refs]
    a,c=planes[REFS.index(key)]
    aw,cw=a@w.T,c@w.T
    phi=angle(np.hypot(aw,cw)/length)
    global_angle=angle(np.hypot(r@w.T,g@w.T)/length)
    local_angle=phi.mean(0)
    distance=abs(s0)/length
    bins=np.array([np.searchsorted(np.quantile(h,[.2,.4,.6,.8]),h) for h in distance.T]).T
    rows={i:[] for i in [7,8,9,11,12,15,16,17,18,19,20]}
    trajectory=[]
    for index,level in enumerate(levels(path)):
        u=unit(cache.image_noise('nih_test',path,level).astype(float))
        assert u.shape==x.shape and np.allclose(norm(u),1)
        row=dict(model=model,path=path,level=level,reference=key)
        if path=='contrast_increase':row['alpha_gain']=1/(1-level) if level<1 else np.inf
        mean=u.mean(0)
        trajectory.append(mean)
        delta=u-x
        move=norm(delta)
        energy=move@move
        angles=angle(u@b)
        rows[7].append(dict(row,R=norm(mean),mean_shift=norm(mean-mu),mean_angle=angle(unit(mean)@b),
            angle_avg=angles.mean(),angle_p05=np.percentile(angles,5),angle_p95=np.percentile(angles,95)))
        alpha,beta,residual=project(u,r,b)
        h=(1+alpha-beta)/2
        assert np.allclose(h,(u-b)@(r-b)/norm(r-b)**2)
        rows[9].append(dict(row,h=h.mean(),h_sd=h.std(),alpha=alpha.mean(),beta=beta.mean(),residual=residual.mean()))
        endpoint=level==1
        if endpoint:
            for ref,v in zip(REFS,refs):
                rows[8].append(dict(row,candidate=ref,angle=angle(unit(mean)@v),sample_angle=angle(u@v).mean()))
        s=u@w.T
        dm=s-s0
        change=rms(dm)/length
        keep=(s>0)==(s0>0)
        auc=roc_auc_score(Y,s,average=None)
        agreement=((s>0)==(pref>0)).mean(0)
        A=alpha[:,None]*(r@w.T)
        B=beta[:,None]*pref
        V=s-A-B
        verify=(u-alpha[:,None]*r-beta[:,None]*b)@w.T
        assert np.max(abs(V-verify))<1e-8
        dr=delta@r
        for j,(p,q) in enumerate(planes):
            dp,dq=np.einsum('ij,ij->i',delta,p),np.einsum('ij,ij->i',delta,q)
            axis=unit(refs[j]-r*(refs[j]@r))
            dg=delta@axis
            le=(dp@dp+dq@dq)/energy if energy else np.nan
            ge=(dr@dr+dg@dg)/energy if energy else np.nan
            rows[20].append(dict(row,candidate=REFS[j],global_energy=ge,local_energy=le))
            if REFS[j]==key:
                inside=dp[:,None]*aw+dq[:,None]*cw
                global_inside=dr[:,None]*(r@w.T)+dg[:,None]*(axis@w.T)
                local_energy,global_energy=le,ge
        assert not ((~keep)&(distance>move[:,None]+1e-9)).any()
        for d,name in enumerate(NAMES):
            item=dict(row,item=name)
            y=Y[:,d]
            rows[11].append(dict(item,preference=pref[d],agreement=agreement[d]))
            rows[16].append(dict(item,auroc=auc[d],macro_auc14=auc[:14].mean(),keep=keep[:,d].mean(),
                margin_rms=rms(s[:,d]),normalized_change=change[d],auc_drop=clean_auc[d]-auc[d]))
            for label,mask in [('positive',y),('negative',~y)]:
                rows[12].append(dict(item,label=label,mean_term=A[mask,d].mean(),reference_term=B[mask,d].mean(),
                    residual_term=V[mask,d].mean(),margin=s[mask,d].mean()))
            for basis_name,part,ratio in [('global',global_inside,global_energy),('local',inside,local_energy)]:
                rows[15].append(dict(item,basis=basis_name,energy_fraction=ratio,inside_rms=rms(part[:,d]),
                    outside_rms=rms(dm[:,d]-part[:,d]),total_rms=rms(dm[:,d])))
            for group in range(5):
                mask=bins[:,d]==group
                if mask.any():
                    rows[18].append(dict(item,distance_bin=group,n=int(mask.sum()),initial_distance=distance[mask,d].mean(),
                        flip=(~keep[mask,d]).mean(),inside_flip=((s0[mask,d]+inside[mask,d]>0)!=(s0[mask,d]>0)).mean(),
                        outside_flip=((s[mask,d]-inside[mask,d]>0)!=(s0[mask,d]>0)).mean()))
            pairs=int(y.sum())*int((~y).sum())
            reversed_pairs=flips(s0[:,d],s[:,d],y) if energy else 0
            assert 0<=reversed_pairs<=pairs
            rows[19].append(dict(item,pairs=pairs,reversed_pairs=reversed_pairs,reverse_rate=reversed_pairs/pairs,
                                  auc_clean=clean_auc[d],auc=auc[d],auc_drop=clean_auc[d]-auc[d]))
        print(model,path,level,flush=True)
    scores=pd.DataFrame(rows[16])
    middle=scores[~scores.level.isin([levels(path)[0],1])].groupby('item').mean(numeric_only=True).loc[NAMES]
    for stage,table in [('intermediate',middle),('endpoint',scores[scores.level==1].set_index('item').loc[NAMES])]:
        for label,xangle in [('global',global_angle),('local',local_angle)]:
            for metric in ['normalized_change','keep','auroc','auc_drop']:
                n=14 if metric in ('auroc','auc_drop') else 15
                y=table[metric].to_numpy()[:n]
                rho,pval=spearmanr(xangle[:n],y) if np.ptp(y)>0 else (np.nan,np.nan)
                rows[17].append(dict(model=model,path=path,stage=stage,basis=label,metric=metric,n=n,rho=rho,p_unadjusted=pval))
    np.savez(target(7,f'{model}_{path}.npz'),levels=levels(path),means=trajectory)
    for i,data in rows.items():write(i,f'{model}_{path}',data)

if __name__=='__main__':
    for path in REFERENCE:
        for model in ('chexzero','biovil'):run(model,path)

