"""Run after both GPU jobs. Reads final .npy files only. No cache generation."""
from time import perf_counter
import numpy as np
import pandas as pd
from common import (MAIN,MODELS,TRAIN,MIMIC,NIH,CLASSES,PATHS,COMMON,ONLY,METHODS,EmbeddingCache,
                    names,normals,validate,save)
import covariance
import section51_references as references
import section52_trajectories as trajectories
import section53_displacement as displacement
import section54_rankings as ranking
import section55_generalization as generalization
import section56_stability as stability
import section57_classification as classification
import table
import figure

def source(cache,signature,ids,sampler):
    bank=normals(cache)
    items=list(dict.fromkeys(names(MIMIC)+names(NIH)))
    h=np.vstack([bank[MIMIC],bank[NIH][[names(NIH).index(n) for n in ONLY]]])
    start=perf_counter()
    root=covariance.fit(cache,signature,ids,h,sampler)
    seconds=perf_counter()-start
    start=perf_counter()
    scores=covariance.freeze(root,bank)
    projection=perf_counter()-start
    with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
        M,clean=g['path_cov'],g['clean_cov']
        anchors,outputs=references.run(cache,g['mu'],h,items)
        ev=outputs['endpoint_variance']
        ev['clean_variance']=np.tile(covariance.project(clean,h),7)
        ev['endpoint_variance']=ev.clean_variance+ev.noise_variance
        outputs.update(trajectories.run(t,anchors,h,items,clean,M))
        outputs.update(displacement.run(t,M,h,items))
        outputs['cost']=pd.DataFrame([dict(fit_or_reload_seconds=seconds,freeze_seconds=projection,
            matrix_bytes=M.nbytes,float32_bytes=M.size*4)])
        samples=t['samples']
    result={}
    for target in CLASSES:
        sample=samples[:,:,[items.index(n) for n in names(target)]].transpose(1,0,2)
        np.testing.assert_allclose(sample[-1],scores[target][-1],atol=1e-10)
        result[target]=(bank[target],scores[target],sample)
    return outputs,result

def target_frame(cache,target,pred,labels,aux,tag):
    h,scores,samples=pred
    steps=classification.run(cache,target,h,labels)
    keys=['model','path','item']
    obs=steps.query('0<k<20').drop(columns=['k','level']).groupby(keys,as_index=False).mean(numeric_only=True)
    actual=obs.pivot(index='path',columns='item',values='variance').loc[PATHS,names(target)].to_numpy()
    trials=stability.run(tag,cache.model,target,samples,actual)
    frame=pd.DataFrame(dict(path=np.repeat(PATHS,len(h)),item=names(target)*9,
                            **{m:v.ravel() for m,v in zip(METHODS,scores)}))
    d=obs.merge(frame,on=['path','item'],validate='1:1').merge(
        aux[['path','item','Trajectory','Pair']],on=['path','item'],validate='1:1')
    if len(d)!=9*len(h):raise ValueError(target)
    cohorts=[d.assign(cohort='full'),d[d.item.isin(COMMON)].assign(cohort='common7')]
    if target==NIH:cohorts.append(d[d.item.isin(ONLY)].assign(cohort='nih_only7'))
    return steps,obs,pd.concat(cohorts).assign(study='main',source=TRAIN,target=target),trials

def main():
    base={}
    keys={}
    for m in MODELS:
        for dataset in [TRAIN,*CLASSES]:
            print('Validating',m,dataset,flush=True)
            try:
                keys[m,dataset]=validate(EmbeddingCache(m),dataset,base)
            except FileNotFoundError as e:
                raise SystemExit(f'Waiting for completed {m} {dataset} cache: {e.filename}') from e
    if np.intersect1d(base[TRAIN][1],base[MIMIC][1]).size:raise ValueError('Train/Test patient overlap')
    tag,sampler=stability.samples(base[TRAIN][1])
    sources={}
    frozen={}
    for m in MODELS:
        print('Estimating',m,flush=True)
        report,frozen[m]=source(EmbeddingCache(m),keys[m,TRAIN],base[TRAIN][0],sampler)
        for key,frame in report.items():
            sources.setdefault(key,[]).append(frame.assign(study='main',source=TRAIN,target=TRAIN,
                                                           cohort='source',model=m))
    for key,frames in sources.items():save(MAIN/TRAIN,key,pd.concat(frames))
    trials=[]
    all_data=[]
    for target in CLASSES:
        steps,obs=[],[]
        for i,m in enumerate(MODELS):
            s,o,d,t=target_frame(EmbeddingCache(m),target,frozen[m][target],base[target][2],
                                 sources['trajectory_scores'][i],tag)
            steps.append(s)
            obs.append(o)
            trials.extend(t)
            all_data.append(d)
        for key,frames in [('steps',steps),('observed',obs)]:
            save(MAIN/target,key,pd.concat(frames).assign(study='main',source=TRAIN,target=target,cohort='full'))
    save(MAIN,'datasets',[dict(target=d,images=len(v[0]),patients=len(np.unique(v[1]))) for d,v in base.items()])
    stability.summarize(trials)
    metrics,_,_=ranking.run(MAIN,pd.concat(all_data),METHODS)
    generalization.run(MAIN,metrics)
    table.run(MAIN)
    figure.run(MAIN)

if __name__=='__main__':main()
