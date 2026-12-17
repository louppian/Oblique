from paper_common import *
from scipy.stats import spearmanr

def local_projection(a,c,t,bt,length):
    centered=t-t.mean(0)
    ta,tb=basis(centered,t-bt)
    weights=norm(centered)
    bounds=[]
    for i in range(0,len(a),1024):
        p,q=a[i:i+1024],c[i:i+1024]
        u,v,h,j=p@ta.T,p@tb.T,q@ta.T,q@tb.T
        sv=(np.hypot(u+j,v-h)+np.hypot(u-j,v+h))/2
        bounds.append((sv*weights).reshape(len(p),2,15,10).sum((1,3))/10/length)
    return np.vstack(bounds)

def run(model):
    cache,x,t,w,means,bt=load(model)
    s0=x@w.T
    length=norm(w)
    summary=[]
    for key,b in zip(REFS,unit(means)):
        G,L=components(x,b,w)
        global_phi=angle(np.hypot(G[2],G[3])/length)
        ratio=np.hypot(L[2],L[3])/length
        phi=angle(ratio)
        upper=local_projection(*L[:2],t,bt,length)
        assert (ratio<=upper+1e-9).all()
        for d,item in enumerate(NAMES):
            summary.append(dict(model=model,reference=key,item=item,global_angle=global_phi[d],local_angle=phi[:,d].mean(),
                projection=ratio[:,d].mean(),upper=upper[:,d].mean(),upper_below_one=(upper[:,d]<1).mean()))
        local=pd.DataFrame(dict(image_id=np.repeat(nih.ids(),15),item=np.tile(NAMES,len(x)),
            angle=phi.ravel(),projection=ratio.ravel(),upper=upper.ravel()))
        save(6,f'{model}_{key}_local_angles',local)
        for path,ref in REFERENCE.items():
            if ref!=key:continue
            print(model,path,flush=True)
            scores=pd.read_csv(ROOT/GROUPS[0]/f'{model}_{path}.csv',float_precision='round_trip')
            rows,corr=[],[]
            for row,u in sweep(cache,model,path):
                delta=u-x
                move=norm(delta)
                energy=move@move
                dm=u@w.T-s0
                valid=move>0
                for label,plane in [('global',G),('local',L)]:
                    part,pro,ext,cos=movement(delta,plane,length)
                    eta=np.degrees(np.arctan2(ext,pro))
                    diff=abs(eta[valid,None]-angle(cos)).mean(0) if valid.any() else np.full(15,np.nan)
                    inside,outside,total=rms(part),rms(dm-part),rms(dm)
                    fraction=pro@pro/energy if energy else np.nan
                    for d,item in enumerate(NAMES):
                        rows.append(dict(row,item=item,basis=label,energy_fraction=fraction,inside_rms=inside[d],
                            outside_rms=outside[d],total_rms=total[d],eta=eta[valid].mean() if valid.any() else np.nan,
                            angle_diff=diff[d],normalized_change=total[d]/length[d]))
            for stage,mask in [('intermediate',scores.k.between(1,19)),('endpoint',scores.k==20)]:
                table=scores[mask].groupby('item').mean(numeric_only=True).loc[NAMES]
                for label,xangle in [('global',global_phi),('local',phi.mean(0))]:
                    for metric in ['normalized_change','keep','auroc','auc_drop']:
                        n=14 if metric in ('auroc','auc_drop') else 15
                        y=table[metric].values[:n]
                        if not np.ptp(y) or not np.ptp(xangle[:n]):continue
                        rho,pval=spearmanr(xangle[:n],y)
                        corr.append(dict(model=model,path=path,stage=stage,basis=label,metric=metric,n=n,rho=rho,p_unadjusted=pval))
            save(6,f'{model}_{path}_movement',rows)
            save(6,f'{model}_{path}_correlations',corr)
    save(6,model+'_angles',summary)

if __name__=='__main__':
    for model in MODELS:run(model)
