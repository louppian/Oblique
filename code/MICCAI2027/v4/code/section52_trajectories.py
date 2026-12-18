"""Results 5.2 — Trajectories and endpoint agreement."""
from geometry import TRAIN,unit,angle,np,REFS,REFERENCE,PATHS as paths
from section_common import banks,stages,save,pd,spearmanr

def run(trajectories=None):
    endpoints,pca,pairs={},[],[]
    for model,cache,frozen,x,w,b in banks(TRAIN):
        mu=frozen['mu']
        anchors=np.vstack([unit(mu),b])
        center=anchors.mean(0)
        _,s,V=np.linalg.svd(anchors-center,full_matrices=False)
        var=s**2/(s@s)
        def project(z,label,k):
            pc=(unit(z)-center)@V[:2].T
            pca.append(pd.DataFrame(dict(model=model,label=label,k=k,x=pc[:,0],y=pc[:,1],pc1=var[0],pc2=var[1])))
        project(anchors,['clean']+REFS,-1)
        for path in paths:
            ref=REFERENCE[path]
            j=REFS.index(ref)
            if trajectories is None:
                vectors,changes=[],[]
                for k,level,z in stages(cache,TRAIN,path,x):
                    vectors.append(z.mean(0))
                    if 0<k<20:changes.append(np.sqrt(np.mean(((z-x)@w.T)**2,axis=0)))
                y=np.mean(changes,axis=0)
            else:
                vectors,y=trajectories[model,path]
            endpoints[path]=unit(vectors[-1]),y
            project(np.array(vectors),path,np.arange(21))
            pca[-1]['angle']=angle(unit(np.array(vectors))@b[j])
        for first,second in [('salt_and_pepper','contrast_increase'),('downscaling','contrast_decrease')]:
            u,y=endpoints[first]
            v,z=endpoints[second]
            rho,p=spearmanr(y,z)
            pairs.append(dict(model=model,path_a=first,path_b=second,endpoint_angle=angle(u@v),rho=rho,p=p))
    frame=pd.concat(pca)
    save(TRAIN,'pca',frame)
    save(TRAIN,'endpoint',frame.query('k==20'))
    save(TRAIN,'shared_reference',pairs)

if __name__=='__main__':run()
