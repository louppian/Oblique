"""Results 5.3 — Orthogonality, motion and margin decomposition."""
from geometry import TRAIN,CLASSES,REFS,REFERENCE,PATHS as paths,norm,rms,angle,np
from paper_common import components,movement
from section_common import banks,stages,summary,save,pd,spearmanr

def run():
    NAMES=CLASSES['mimic_test']
    nmain=len(NAMES)
    motion,orth,assoc,robust=[],[],[],[]
    trajectories={}
    for model,cache,frozen,x,w,b in banks(TRAIN):
        length=norm(w)
        s0=x@w.T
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
            G,L=components(x,b[j],w)
            vectors,changes=[],[]
            for k,level,z in stages(cache,TRAIN,path,x):
                vectors.append(z.mean(0))
                s=z@w.T
                delta=z-x
                move=norm(delta)
                valid=move>0
                energy=move@move
                dm=s-s0
                total=rms(dm)/length
                if 0<k<20:changes.append(total)
                row=dict(**tag,k=k,level=level,reference=ref,item=NAMES)
                stats=dict(**row,normalized_change=total,mean_change=dm.mean(0),variance=dm.var(0))
                robust.append(pd.DataFrame(stats))
                for basis,plane in [('global',G),('local',L)]:
                    part,pro,ext,_=movement(delta,plane,length)
                    inside,outside=rms(part)/length,rms(dm-part)/length
                    motion.append(pd.DataFrame(dict(**row,basis=basis,inside=inside,outside=outside,total=total,
                        energy_fraction=pro@pro/energy if energy else np.nan,
                        eta=np.degrees(np.arctan2(ext[valid],pro[valid])).mean() if valid.any() else np.nan,
                        cross=total**2-inside**2-outside**2)))
            y=np.mean(changes,axis=0)
            trajectories[model,path]=vectors,y
            q=a[a.reference==ref].set_index('item').loc[NAMES]
            for basis in ('global','local'):
                r,p=spearmanr(q[basis+'_angle'],y)
                assoc.append(dict(**tag,n=nmain,basis=basis,rho=r,p=p))
    summary(TRAIN,robust)
    save(TRAIN,'association',assoc)
    save(TRAIN,'motion',pd.concat(motion))
    save(TRAIN,'orthogonality',pd.concat(orth))
    return trajectories

if __name__=='__main__':run()
