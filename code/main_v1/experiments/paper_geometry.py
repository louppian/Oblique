from paper_common import *

def local_gap(model,key,x,mu,b,t,bt):
    ta,tb=basis(t-t.mean(0),t-bt)
    a,c=basis(x-mu,x-b)
    counts=np.zeros((2,90),dtype=np.int64)
    total=np.zeros(2)
    for i in range(0,len(x),512):
        p,q=a[i:i+512],c[i:i+512]
        u,v,h,j=p@ta.T,p@tb.T,q@ta.T,q@tb.T
        # Singular values of each 2 x 2 cross-Gram matrix.
        f,g=np.hypot(u+j,v-h),np.hypot(u-j,v+h)
        for k,s in enumerate(((f+g)/2,abs(f-g)/2)):
            theta=angle(s)
            counts[k]+=np.histogram(theta,bins=90,range=(0,90))[0]
            total[k]+=theta.sum()
    assert (counts.sum(1)==len(x)*len(t)).all()
    return [dict(reference=key,principal=k+1,lower_degree=d,count=n,mean_angle=total[k]/(len(x)*len(t)))
            for k in range(2) for d,n in enumerate(counts[k])]

def geometry(model):
    cache,x,t,w,means,bt=load(model)
    mu,mt=x.mean(0),t.mean(0)
    r=unit(mu)
    B=unit(means)
    write(1,model,[dict(image_R=norm(mu),text_R=norm(mt),gap_distance=norm(mu-mt),gap_angle=angle(r@unit(mt)))])
    np.savez(target(1,model+'.npz'),image=r,text=unit(mt))
    write(2,model,[dict(reference=k,n=len(cache.image_only_noise(k)),R=norm(m)) for k,m in zip(REFS,means)])
    allmeans=np.vstack([mu,means])
    labels=['NIH']+REFS
    u,s,_=np.linalg.svd(allmeans-allmeans.mean(0),full_matrices=False)
    write(3,model+'_pca',dict(input=labels,pc1=u[:,0]*s[0],pc2=u[:,1]*s[1],variance=(s[:2]@s[:2])/(s@s)))
    pd.DataFrame(angle(unit(allmeans)@unit(allmeans).T),index=labels,columns=labels).to_csv(target(3,model+'_angles.csv'))
    pd.DataFrame(B@w.T,index=REFS,columns=NAMES).to_csv(target(10,model+'.csv'))
    global_gap,local,angles=[],[],[]
    T=np.stack(basis(mt,bt))
    for key,b in zip(REFS,B):
        print(model,key,flush=True)
        G=np.stack(basis(r,b))
        lo,hi=angle(np.linalg.svd(G@T.T,compute_uv=False))
        global_gap.append(dict(reference=key,min_angle=lo,max_angle=hi))
        local.extend(local_gap(model,key,x,mu,b,t,bt))
        axis=unit(b-mu)
        z=x-mu-((x-mu)@axis)[:,None]*axis
        residual=norm(x-(x@G.T)@G)
        tilt=angle(norm(z@G.T)/norm(z))
        assert np.max(abs(np.sin(np.radians(tilt))*norm(z)-residual))<1e-7
        np.savez(target(6,f'{model}_{key}.npz'),axis=axis,tilt=tilt,residual=residual,image_ids=nih.ids())
        angles.append(angle(norm(unit(w)@G.T)))
        p,q=basis(x-mu,x-b)
        phi=angle(np.hypot(p@unit(w).T,q@unit(w).T))
        np.savez(target(14,f'{model}_{key}.npz'),angle=phi,image_ids=nih.ids(),items=NAMES)
    write(4,model,global_gap)
    write(5,model,local)
    pd.DataFrame(angles,index=REFS,columns=NAMES).to_csv(target(13,model+'.csv'))

if __name__=='__main__':
    for model in ('chexzero','biovil'):geometry(model)

