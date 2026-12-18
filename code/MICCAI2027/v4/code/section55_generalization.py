"""Results 5.5 — Internal and external assessment with frozen Train scores."""
from geometry import CLASSES,REFS,np
from section_common import save,conditions,evaluate,pd,ROOT

def run(dataset):
    NAMES=CLASSES[dataset]
    rankings=pd.read_csv(ROOT/'results'/dataset/'rankings.csv',float_precision='round_trip')
    observed=rankings.rename(columns={'observed':'normalized_change'})
    shared,metrics,detail=[],[],[]
    for tag,j,frozen,scores,obs in conditions(dataset,observed):
        y=obs.normalized_change.values
        local=frozen[dataset+'_local']
        common=np.isin(NAMES,['Atelectasis','Cardiomegaly','Consolidation','Edema','Pleural Effusion','Effusion','Pneumonia','Pneumothorax'])
        for method,z in dict(scores,Observed=y).items():
            r,p,o=evaluate(z[common],y[common])
            shared.append(dict(**tag,method=method,rho=r,p=p,overlap=o))
        for method,z in scores.items():
            r,p,o=evaluate(z,y)
            metrics.append(dict(**tag,method=method,rho=r,p=p,overlap=o))
        for method,candidates in [('Gaussian Only',[REFS.index('gaussian')]),('Mismatched',[i for i in range(7) if i!=j]),('Random',range(7,107)),('Matched',[j])]:
            vals=[]
            for i in candidates:
                r,p,o=evaluate(local[i],y)
                detail.append(dict(**tag,method=method,candidate=REFS[i] if i<7 else f'random_{i-7}',rho=r,p=p,overlap=o))
                vals.append([r,o])
            avg=np.mean(vals,0)
            sd=np.std(vals,0,ddof=1) if len(vals)>1 else [0,0]
            metrics.append(dict(**tag,method=method,rho=avg[0],overlap=avg[1],rho_sd=sd[0],overlap_sd=sd[1]))
    save(dataset,'metrics',metrics)
    save(dataset,'common',shared)
    save(dataset,'reference_trials',detail)

if __name__=='__main__':[run(d) for d in CLASSES]
