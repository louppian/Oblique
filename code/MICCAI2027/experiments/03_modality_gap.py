from paper_common import *

def local_gap(key,x,mu,b,t,bt):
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


def run(model):
    cache,x,t,w,means,bt=load(model)
    mt=t.mean(0)
    T=np.stack(basis(mt,bt))
    gaps,local,summary=[],[],[]
    for key,b in list(zip(REFS,unit(means)))+[('text',bt)]:
        print(model,key,flush=True)
        vec=t if key=='text' else x
        mu=vec.mean(0)
        G=np.stack(basis(unit(mu),b))
        if key!='text':
            lo,hi=angle(np.linalg.svd(G@T.T,compute_uv=False))
            gaps.append(dict(reference=key,min_angle=lo,max_angle=hi))
            local.extend(local_gap(key,x,mu,b,t,bt))
        axis=unit(b-mu)
        z=vec-mu-((vec-mu)@axis)[:,None]*axis
        residual=norm(vec-(vec@G.T)@G)
        tilt=angle(norm(z@G.T)/norm(z))
        err=abs(np.sin(np.radians(tilt))-residual/norm(z))
        assert err.max()<1e-7
        ids=np.arange(len(t)) if key=='text' else nih.ids()
        save(3,f'{model}_{key}_samples',dict(sample_id=ids,axis_distance=norm(z),tilt=tilt,residual=residual,error=err))
        save(3,f'{model}_{key}_axis',dict(dimension=np.arange(len(axis)),axis=axis))
        summary.append(dict(reference=key,tilt=tilt.mean(),residual=residual.mean(),max_sine_error=err.max()))
    save(3,model+'_global_gap',gaps)
    save(3,model+'_local_gap',local)
    save(3,model+'_global_local',summary)

if __name__=='__main__':
    for model in MODELS:run(model)
