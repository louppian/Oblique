from paper_common import *

def run(model):
    cache,x,t,w,means,bt=load(model)
    mu=x.mean(0)
    r=unit(mu)
    refs=dict(zip(REFS,unit(means)))
    planes={key:basis(x-mu,x-b) for key,b in refs.items()}
    summary=[]
    for path,key in REFERENCE.items():
        print(model,path,flush=True)
        b=refs[key]
        traj,ends,images,energy,vectors=[],[],[],[],[]
        for row,u in sweep(cache,model,path):
            mean=u.mean(0)
            vectors.append(mean)
            delta=u-x
            total=np.sum(delta*delta)
            angles=angle(u@b)
            traj.append(dict(row,R=norm(mean),mean_shift=norm(mean-mu),mean_angle=angle(unit(mean)@b),
                angle_avg=angles.mean(),angle_p05=np.percentile(angles,5),angle_p95=np.percentile(angles,95)))
            alpha,beta,residual=project(u,r,b)
            h=(1+alpha-beta)/2
            assert np.allclose(h,(u-b)@(r-b)/norm(r-b)**2)
            images.append(dict(row,h=h.mean(),h_sd=h.std(),alpha=alpha.mean(),beta=beta.mean(),residual=residual.mean()))
            dr=delta@r
            for candidate,v in refs.items():
                if row['k']==20:
                    ends.append(dict(row,candidate=candidate,angle=angle(unit(mean)@v),sample_angle=angle(u@v).mean()))
                p,q=planes[candidate]
                dp,dq=np.einsum('ij,ij->i',delta,p),np.einsum('ij,ij->i',delta,q)
                dg=delta@unit(v-r*(v@r))
                energy.append(dict(row,candidate=candidate,global_energy=(dr@dr+dg@dg)/total if total else np.nan,
                    local_energy=(dp@dp+dq@dq)/total if total else np.nan))
        stem=f'{model}_{path}_'
        for name,data in [('trajectory',traj),('endpoints',ends),('imageness',images),('plane_comparison',energy)]:
            save(4,stem+name,data)
        save(4,stem+'means',pd.DataFrame(vectors).rename(columns=lambda j:f'dim_{j}').reset_index(names='k'))
        mid=pd.DataFrame(energy).query('0 < k < 20').groupby('candidate')
        e=mid[['global_energy','local_energy']].mean()
        for a in ends:
            j=a['candidate']
            summary.append(dict(model=model,path=path,reference=key,candidate=j,angle=a['angle'],
                nearest=a['angle']==min(v['angle'] for v in ends),valid_steps=mid.global_energy.count()[j],
                global_energy=e.global_energy[j],local_energy=e.local_energy[j],
                best_global=e.global_energy[j]==e.global_energy.max(),best_local=e.local_energy[j]==e.local_energy.max()))
    save(4,model+'_summary',summary)

if __name__=='__main__':
    for model in MODELS:run(model)
