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

def run():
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
    print(results.to_string(index=False,float_format='%.4f'))
    print(corr.groupby(['target','metric']).rho.median().round(4))
if __name__=='__main__':run()
