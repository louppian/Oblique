from paper_common import *

def run(model):
    cache,x,t,w,means,bt=load(model)
    r=unit(x.mean(0))
    y=nih.labels(nih.ids()).astype(bool)
    refs=dict(zip(REFS,unit(means)))
    pref=pd.DataFrame(unit(means)@w.T,columns=NAMES)
    pref.insert(0,'reference',REFS)
    save(5,model+'_preference',pref)
    for path,key in REFERENCE.items():
        print(model,path,flush=True)
        b=refs[key]
        q=b@w.T
        agreements,terms=[],[]
        for row,u in sweep(cache,model,path):
            alpha,beta,residual=project(u,r,b)
            s=u@w.T
            agreement=((s>0)==(q>0)).mean(0)
            A=alpha[:,None]*(r@w.T)
            B=beta[:,None]*q
            V=s-A-B
            assert np.allclose(V,(u-alpha[:,None]*r-beta[:,None]*b)@w.T)
            for d,item in enumerate(NAMES):
                agreements.append(dict(row,item=item,preference=q[d],agreement=agreement[d]))
                for label,mask in [('positive',y[:,d]),('negative',~y[:,d])]:
                    terms.append(dict(row,item=item,label=label,mean_term=A[mask,d].mean(),reference_term=B[mask,d].mean(),
                        residual_term=V[mask,d].mean(),margin=s[mask,d].mean()))
        save(5,f'{model}_{path}_agreement',agreements)
        save(5,f'{model}_{path}_decomposition',terms)

if __name__=='__main__':
    for model in MODELS:run(model)
