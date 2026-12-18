"""Prompt geometry in the NIH -> MIMIC Test pilot, using cached embeddings only."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from dataset import MODELS,MIMIC
from geometry import unit,norm,REFS,REFERENCE,PATHS

def predictors(mu,b,w):
    """Use only NIH clean mean, independent references and paired prompt differences."""
    center=w.mean(1)
    L=norm(center)
    if min(norm(mu),L.min())<1e-12:raise ValueError('Undefined direction')
    r,h=unit(mu),unit(center)
    delta=w-center[:,None,:]
    perp=delta-(delta*h[:,None,:]).sum(-1,keepdims=True)*h[:,None,:]
    uncertainty=np.mean(norm(perp)**2,axis=1)/L**2
    a=h@r
    initial=h-a[:,None]*r
    for ref,v in zip(REFS,b):
        q=h@v
        final=h-q[:,None]*v
        den=norm(initial)*norm(final)
        if np.any(den<1e-12):raise ValueError(f'Undefined tangent direction: {ref}')
        cosine=(initial*final).sum(1)/den
        closed=(1-a*a-q*q+(r@v)*a*q)/np.sqrt((1-a*a)*(1-q*q))
        np.testing.assert_allclose(cosine,closed,atol=1e-12,rtol=1e-10)
        psi=np.degrees(np.arccos(np.clip(cosine,-1,1)))
        yield ref,pd.DataFrame({'Reference Projection':abs(q),
            'Mean Displacement Projection':abs(h@(v-mu)),
            'Prompt Separation':L,'Effective Direction Norm':norm(final),
            'Effective Direction Angle (deg)':psi,'Prompt Direction Uncertainty':uncertainty},
            index=pd.Index(MIMIC,name='item'))

def assess(predictions,obs):
    # Evaluation only. Reconstruct the signed drop using equal weights for stages 1..19.
    steps=pd.read_csv(HERE/'results/mimic_test/steps.csv')
    keys=['model','path','item']
    base=steps[steps.k==0].set_index(keys).auroc
    mid=steps[steps.k.between(1,19)]
    assert not mid.duplicated(keys+['k']).any() and mid.groupby(keys).size().eq(19).all()
    drop=base-mid.groupby(keys).auroc.mean()
    assert len(drop)==585 and np.isfinite(drop).all()
    np.testing.assert_allclose(drop,obs.set_index(keys).loc[drop.index,'auc_drop'],atol=1e-12)
    rows,stats=[],[]
    for model in MODELS:
        for path in PATHS:
            ref=REFERENCE[path]
            z=predictions[model,ref]
            y=drop.loc[(model,path)].loc[MIMIC]
            rows.append(z.assign(model=model,path=path,reference=ref,auc_drop=y).reset_index())
            for metric in z:
                rho,p=spearmanr(z[metric],y)
                stats.append([model,path,ref,metric,len(y),rho,p])
    result=pd.DataFrame(stats,columns=['model','path','reference','metric','n','rho','p'])
    assert len(result)==270 and np.isfinite(result.rho).all()
    wide=result.pivot(index=['model','path'],columns='metric',values='rho')
    np.testing.assert_allclose(wide['Effective Direction Norm'],-wide['Reference Projection'],atol=1e-12)
    by_model=result.groupby(['metric','model']).rho.median().unstack().loc[:,MODELS]
    by_model['median_45']=wide.median()
    by_model['positive_45']=(wide>0).sum()
    for name,frame in [('scores',pd.concat(rows)),('association',result),('summary',by_model.reset_index())]:
        frame.to_csv(HERE/f'auroc_{name}.csv',index=False)
    print(by_model.to_string(float_format='%.4f'))

def run():
    predictions={}
    obs=pd.read_csv(HERE/'results/mimic_test/observed.csv')
    findings,alignments,relations,models=[],[],[],[]
    for model in MODELS:
        root=HERE/'cache'/model
        t=unit(np.load(root/'text/mimic_test/embeddings.npy').astype(float)).reshape(2,14,10,-1)
        w=(t[0]-t[1])[:-1]
        if np.any(norm(w)<1e-12):raise ValueError(model)
        with np.load(root/'nih_planes_mimic13.npz') as f:
            assert f['names'].tolist()==MIMIC
            np.testing.assert_allclose(unit(w.mean(1)),f['mimic_test_h'],atol=1e-10)
            b=f['directions'][:7]
            for ref,z in predictors(f['mu'],b,w):predictions[model,ref]=z
        L=norm(w.mean(1))
        R=norm(unit(w).mean(1))
        A=np.einsum('cp,dkp->cdk',b,unit(w))
        V=A.var(-1,ddof=0)
        data=obs[obs.model==model]
        assert len(data)==117
        means=data.groupby('item')[['normalized_change','auc_drop']].mean().loc[MIMIC]
        findings.append(means.assign(model=model,L=L,R=R,V=V.mean(0)).reset_index())
        for j,ref in enumerate(REFS):
            frame=pd.DataFrame(A[j],columns=[f'pair_{k+1}' for k in range(10)])
            alignments.append(frame.assign(model=model,reference=ref,item=MIMIC,V=V[j]))
        for path in PATHS:
            y=data[data.path==path].set_index('item').loc[MIMIC]
            for key,z in [('L',L),('R',R),('V',V[REFS.index(REFERENCE[path])])]:
                for target in ('normalized_change','auc_drop'):
                    rho,p=spearmanr(z,y[target])
                    relations.append([model,path,key,target,rho,p])
        models.append([model,L.mean(),R.mean(),V.mean(),*means.mean()])
    results=pd.DataFrame(models,columns=['model','L','R','V','normalized_change','auc_drop'])
    corr=pd.DataFrame(relations,columns=['model','path','metric','target','rho','p'])
    med=corr.groupby(['model','target','metric']).rho.median().unstack(['target','metric'])
    med.columns=['rho_'+a+'_'+b for a,b in med.columns]
    results=results.join(med,on='model')
    for key,frame in [('summary',results),('findings',pd.concat(findings)),('alignment',pd.concat(alignments)),('association',corr)]:
        frame.to_csv(HERE/f'prompt_{key}.csv',index=False)
    assess(predictions,obs)
    print(results.to_string(index=False,float_format='%.4f'))
    print(corr.groupby(['target','metric']).rho.median().round(4))
if __name__=='__main__':run()
