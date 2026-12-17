from paper_common import *
from sklearn.metrics import roc_auc_score
from scipy.stats._stats import _kendall_dis

def discordance(a,b):
    # Lexicographic ordering excludes ties in a; dense ranks exclude ties in b.
    order=np.lexsort((b,a))
    first=np.cumsum(np.r_[True,np.diff(a[order])!=0],dtype=np.intp)
    second=np.unique(b,return_inverse=True)[1].astype(np.intp)[order]+1
    return int(_kendall_dis(first,second))

def flips(a,b,y):
    return discordance(a,b)-discordance(a[y],b[y])-discordance(a[~y],b[~y])

def ties(a,b,y):
    # sort by a then b; count negatives preceding each positive within equal a
    ix=np.lexsort((b,a))
    a,b,y=a[ix],b[ix],y[ix]
    n=np.r_[0,(~y).cumsum()]
    def bounds(change):
        e=np.r_[0,np.flatnonzero(change)+1,len(y)]
        return np.repeat(n[e[:-1]],np.diff(e)),np.repeat(n[e[1:]],np.diff(e))
    h=a[1:]!=a[:-1]
    l,r=bounds(h)
    i,j=bounds(h|(b[1:]!=b[:-1]))
    return int((i-l)[y].sum()),int((r-j)[y].sum()),int((j-i)[y].sum())

def run(model):
    cache,x,t,w,means,bt=load(model)
    Y=nih.labels(nih.ids()).astype(bool)
    s0=x@w.T
    length=norm(w)
    clean=roc_auc_score(Y,s0,average=None)
    dist=abs(s0)/length
    bins=np.array([np.searchsorted(np.quantile(h,[.2,.4,.6,.8]),h) for h in dist.T]).T
    for path,key in REFERENCE.items():
        print(model,path,flush=True)
        planes=components(x,unit(means)[REFS.index(key)],w)
        cross,ranks=[],[]
        for row,u in sweep(cache,model,path):
            s=u@w.T
            auc=roc_auc_score(Y,s,average=None)
            delta=u-x
            move=norm(delta)
            keep=(s>0)==(s0>0)
            base=move[:,None]<dist
            checks=[]
            for plane in planes:
                part,pro,ext,cos=movement(delta,plane,length)
                bound=pro[:,None]*cos+ext[:,None]*np.sqrt(np.maximum(0,1-cos**2))
                assert (abs(s-s0)/length<=bound+1e-8).all() and (bound<=move[:,None]+1e-8).all()
                cert=bound<dist
                assert (keep|~cert).all() and (cert|~base).all()
                checks.extend([cert,(s0+part>0)!=(s0>0),(s-part>0)!=(s0>0)])
            for d,item in enumerate(NAMES):
                for group in range(6):
                    mask=bins[:,d]==group if group<5 else np.ones(len(x),bool)
                    if not mask.any():continue
                    gc,gi,go,lc,li,lo=[a[mask,d].mean() for a in checks]
                    rate=keep[mask,d].mean()
                    cross.append(dict(row,item=item,distance_bin=group if group<5 else 'all',n=mask.sum(),
                        initial_distance=dist[mask,d].mean(),dist_cert=base[mask,d].mean(),g_cert=gc,l_cert=lc,
                        actual_keep=rate,g_in=gi,g_out=go,inside_flip=li,outside_flip=lo,flip=1-rate))
                y=Y[:,d]
                a,b=s0[:,d],s[:,d]
                n=int(y.sum())*int((~y).sum())
                rev=flips(a,b,y) if move.any() else 0
                pt,nt,tt=ties(b,a,y)
                tp,tn,tt2=ties(a,b,y)
                drop=clean[d]-auc[d]
                # Strict reversal count gives the sum, AUROC loss minus ties gives the difference.
                diff=round(n*drop-(pt+tn-nt-tp)/2)
                f=(rev+diff)//2
                back=rev-f
                assert tt==tt2 and min(f,back)>=0 and abs((f-back+(pt+tn-nt-tp)/2)/n-drop)<1e-10
                ranks.append(dict(row,item=item,pairs=n,reversed_pairs=rev,reverse_rate=rev/n,auc_clean=clean[d],
                    auc=auc[d],auc_drop=drop,pn=f,np=back,pt=pt,nt=nt,tp=tp,tn=tn,tt=tt,
                    tie_transition=(pt+nt+tp+tn)/n,tie_after=(pt+nt+tt)/n))
        save(7,f'{model}_{path}_crossings',cross)
        save(7,f'{model}_{path}_ranks',ranks)

if __name__=='__main__':
    for model in MODELS:run(model)
