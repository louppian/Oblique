from paper_common import *

def run(model):
    cache,x,t,w,means,bt=load(model)
    mu,mt=x.mean(0),t.mean(0)
    r=unit(mu)
    save(2,model+'_original',[dict(image_R=norm(mu),text_R=norm(mt),gap_distance=norm(mu-mt),gap_angle=angle(r@unit(mt)))])
    save(2,model+'_directions',dict(dimension=np.arange(len(r)),image=r,text=unit(mt),
        **dict(zip(REFS,unit(means)))))
    save(2,model+'_references',[dict(reference=k,n=len(cache.image_only_noise(k)),R=norm(m)) for k,m in zip(REFS,means)])
    allmeans=np.vstack([mu,means])
    labels=['NIH']+REFS
    u,s,_=np.linalg.svd(allmeans-allmeans.mean(0),full_matrices=False)
    var=s**2/(s@s)
    save(2,model+'_pca',dict(input=labels,pc1=u[:,0]*s[0],pc2=u[:,1]*s[1],
        pc1_variance=var[0],pc2_variance=var[1],variance=var[:2].sum()))
    angles=pd.DataFrame(angle(unit(allmeans)@unit(allmeans).T),columns=labels)
    angles.insert(0,'input',labels)
    save(2,model+'_angles',angles)

if __name__=='__main__':
    for model in MODELS:run(model)
