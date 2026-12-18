"""NIH pre-corruption geometry vs relative MIMIC Test AUROC loss, by model and path."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'code'))
from dataset import MODELS,MIMIC
from geometry import unit,norm,EmbeddingCache,REFS,REFERENCE,PATHS

METRICS=['mean_shift','clean_variance','noise_variance','variance_ratio',
         'cov_angle_deg','predicted_reversal']

def corr(x,y):
    return (x*y).sum(0)/np.sqrt((x*x).sum(0)*(y*y).sum(0))

def predict(model):
    cache=EmbeddingCache(model)
    x=unit(cache.image('nih_test').astype(float))
    assert len(x)==25596
    mu=x.mean(0)
    r=unit(mu)
    with np.load(HERE/'cache'/model/'nih_planes_mimic13.npz') as f:
        assert f['names'].tolist()==MIMIC
        np.testing.assert_allclose(mu,f['mu'],atol=1e-12)
        h=f['mimic_test_h']
        directions=f['directions'][:7]
    # Project the centered sample matrix directly, using population covariances.
    residual=x-mu
    clean=residual@h.T
    initial=clean-(residual@r)[:,None]*(h@r)
    vd=(clean**2).mean(0)
    for ref,expected in zip(REFS,directions):
        z=unit(cache.image_only_noise(ref).astype(float))
        center=z.mean(0)
        b=unit(center)
        np.testing.assert_allclose(b,expected,atol=1e-12)
        noise=np.mean(((z-center)@h.T)**2,axis=0)
        q=h@b
        axis=residual@b
        projected=clean-axis[:,None]*q
        vc=axis@axis/len(x)
        cross=clean.T@axis/len(x)
        rho=corr(clean,projected)
        closed=(vd-q*cross)/np.sqrt(vd*(vd-2*q*cross+q*q*vc))
        np.testing.assert_allclose(rho,closed,rtol=0,atol=1e-11)
        # Section 7 uses P_I h. Section 8 uses h. The Gaussian inversion formula
        # describes generic pairs, not the observed positive-negative AUROC loss.
        angle=np.degrees(np.arccos(np.clip(corr(initial,projected),-1,1)))
        reversal=np.arccos(np.clip(rho,-1,1))/np.pi
        yield pd.DataFrame(dict(model=model,reference=ref,item=MIMIC,
            mean_shift=abs(h@(center-mu)),clean_variance=vd,noise_variance=noise,
            variance_ratio=noise/vd,cov_angle_deg=angle,predicted_reversal=reversal,
            rho_pred=rho,q=q,V_c=vc,C_cd=cross,R_I=norm(mu),R_c=norm(center)))

def run():
    scores=pd.concat([f for model in MODELS for f in predict(model)],ignore_index=True)
    assert len(scores)==455 and np.isfinite(scores[METRICS]).all().all()
    # Outcomes are loaded only after computing all predictors.
    raw=pd.read_csv(HERE/'results/mimic_test/steps.csv',float_precision='round_trip')
    keys=['model','path','item']
    auc=raw.pivot(index=keys,columns='k',values='auroc')
    assert auc.shape==(585,21) and (auc[0]>0).all() and not auc.isna().any().any()
    y=pd.DataFrame({'clean_auc':auc[0],'mean_auc':auc.loc[:,1:19].mean(axis=1)})
    y['relative_drop']=(y.clean_auc-y.mean_auc)/y.clean_auc
    prev=pd.read_csv(HERE/'results/mimic_test/observed.csv').set_index(keys)
    np.testing.assert_allclose(y.relative_drop*y.clean_auc,prev.loc[y.index,'auc_drop'],atol=1e-12)
    data=y.reset_index()
    data['reference']=data.path.map(REFERENCE)
    data=data.merge(scores,on=['model','reference','item'],validate='many_to_one')
    assert len(data)==585
    rows=[]
    for (m,path),g in data.groupby(['model','path']):
        assert len(g)==13 and set(g.item)==set(MIMIC)
        for metric in METRICS:
            if g[metric].nunique()==1:
                rho=p=np.nan
            else:
                rho,p=spearmanr(g[metric],g.relative_drop)
            rows.append([m,path,REFERENCE[path],metric,rho,p])
    result=pd.DataFrame(rows,columns=['model','path','reference','metric','rho','p'])
    assert len(result)==len(MODELS)*len(PATHS)*len(METRICS)
    summary=result.groupby(['metric','model']).rho.median().unstack().loc[METRICS,MODELS]
    stats=result.groupby('metric').rho
    summary['median']=stats.median()
    summary['positive']=stats.apply(lambda x:(x>0).sum())
    summary['valid']=stats.count()
    for name,table in [('scores',data),('association',result),('summary',summary.reset_index())]:
        table.to_csv(HERE/f'covariance_{name}.csv',index=False,na_rep='NA')
    print(summary.to_string(float_format='%.4f'))
    print(result.loc[result.rho.isna()].groupby(['reference','metric']).size())

if __name__=='__main__':
    with threadpool_limits(4):run()
