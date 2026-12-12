"""Evaluate saved PN residual maps on the complete NIH test noise paths."""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
import nih_pn_orthogonal_infonce as experiment

torch.set_num_threads(8)
rows=[]
with torch.inference_mode():
    for model in ['chexzero','biovil']:
        bi,bt,text,noise,clean,end,y=experiment.references(model)
        state=torch.load(experiment.OUT/model/'maps.pt',weights_only=True)
        tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda')
        pi,pt=tensor(np.eye(len(bi))-bi@bi.T),tensor(np.eye(len(bt))-bt@bt.T)
        t=(tensor(text)@pt).reshape(2,14,-1).transpose(0,1)
        expected=pd.read_csv(experiment.OUT/model/'comparison.csv')
        for condition in ['before','after']:
            wi=tensor(np.eye(len(bi))) if condition=='before' else state['wi'].cuda()
            wt=tensor(np.eye(len(bt))) if condition=='before' else state['wt'].cuda()
            w=(t@wt.T)@pt;dt=w[:,0]-w[:,1]
            for level in [0,.25,.5,.75,.9,.99,1]:
                u=clean if level==0 else experiment.unit(np.load(experiment.source.OUT/f'{model}_{level:g}.npy').astype(float))
                score=((((tensor(u)@pi)@wi.T)@pi)@dt.T).cpu().numpy()
                ref=expected[(expected.condition==condition)&(expected.level==level)].iloc[0]
                assert np.isclose(np.sqrt(np.mean(score**2)),ref.pn_margin_rms,rtol=1e-5,atol=1e-7)
                auc=roc_auc_score(y,score,average=None)
                rows.extend(dict(model=model,condition=condition,level=level,disease=d,auroc=float(a)) for d,a in zip(experiment.NAMES,auc))
                rows.append(dict(model=model,condition=condition,level=level,disease='macro',auroc=float(auc.mean())))
        print(model,'verified all 14 score RMS values against existing results',flush=True)
result=pd.DataFrame(rows)
result.to_csv(experiment.OUT/'auroc.csv',index=False)
summary=result[result.disease=='macro'].pivot(index=['model','level'],columns='condition',values='auroc')[['before','after']]
summary['change']=summary.after-summary.before
summary.to_csv(experiment.OUT/'auroc_summary.csv')
print(summary.round(6).to_string())
print(result[result.level==0].pivot(index=['model','disease'],columns='condition',values='auroc').round(6).to_string())
