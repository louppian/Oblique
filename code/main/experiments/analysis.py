"""Evaluate the frozen Train estimates on MIMIC Test and NIH Test."""
from importlib import import_module
from time import perf_counter
import numpy as np
import pandas as pd
from common import (MAIN,MODELS,TRAIN,MIMIC,NIH,CLASSES,PATHS,COMMON,ONLY,METHODS,
                    names,normals,save_report_inputs,EmbeddingCache,save)
from utils.geometry import project
import section51_references as references
import section52_trajectories as trajectories
import section53_displacement as displacement
import section54_rankings as ranking
import section55_generalization as generalization
import section57_classification as classification

estimation=import_module('utils.5_train_estimation')

def source(cache):
    g,t=estimation.load(cache)
    bank=normals(cache)
    items=names(MIMIC)+ONLY
    h=np.vstack([bank[MIMIC],bank[NIH][[names(NIH).index(n) for n in ONLY]]])
    mu,M=g['mu'],g['path_cov']
    start=perf_counter()
    clean=project(g['clean_cov'],h)
    fixed=np.stack([np.sqrt(np.maximum(clean+(h@mu)**2,0)),clean,project(g['mean_cov'],h)])
    path=project(M,h)
    scores=np.concatenate([np.broadcast_to(fixed[:,None,:],(3,*path.shape)),path[None]])
    result={target:(bank[target],scores[:,:,[items.index(n) for n in names(target)]]) for target in CLASSES}
    elapsed=perf_counter()-start
    anchors,outputs=references.run(cache,mu,h,items)
    ev=outputs['endpoint_variance']
    ev['clean_variance']=ev.item.map(dict(zip(items,clean)))
    ev['endpoint_variance']=ev.clean_variance+ev.noise_variance
    outputs['endpoint_ranks']=references.compare(ev)
    t['mean_change']=(t['center']-mu)@h.T
    t['image_var']=project(t['cov'],h)
    t['paired_cov']=project(t['cross'],h)
    t['variance']=np.maximum(t['image_var']+clean-2*t['paired_cov'],0)
    t['rms2']=t['mean_change']**2+t['variance']
    outputs.update(trajectories.run(t,anchors,h,items,clean,M))
    outputs.update(displacement.run(t,M,h,items))
    outputs['cost']=pd.DataFrame([dict(fit_or_reload_seconds=float(g['fit_seconds']),freeze_seconds=elapsed,
        matrix_bytes=M.nbytes,float32_bytes=M.size*4)])
    return outputs,result,(len(g['patients']),int(g['count']))

def target_frame(cache,target,pred,labels,aux):
    h,scores=pred
    steps=classification.run(cache,target,h,labels)
    keys=['model','path','item']
    obs=steps.query('0<k<20').drop(columns=['k','level']).groupby(keys,as_index=False).mean(numeric_only=True)
    frame=pd.DataFrame(dict(path=np.repeat(PATHS,len(h)),item=names(target)*9,
                            **{m:v.ravel() for m,v in zip(METHODS,scores)}))
    d=obs.merge(frame,on=['path','item'],validate='1:1').merge(
        aux[['path','item','Trajectory','Pair']],on=['path','item'],validate='1:1')
    if len(d)!=9*len(h):raise ValueError(target)
    cohorts=[d.assign(cohort='full'),d[d.item.isin(COMMON)].assign(cohort='common7')]
    if target==NIH:cohorts.append(d[d.item.isin(ONLY)].assign(cohort='nih_only7'))
    return steps,obs,pd.concat(cohorts).assign(study='main',source=TRAIN,target=target)

def main():
    counts={}
    sources={}
    frozen={}
    for m in MODELS:
        cache=EmbeddingCache(m)
        print('Loading Train estimates',m,flush=True)
        report,frozen[m],counts[TRAIN]=source(cache)
        for key,frame in report.items():
            sources.setdefault(key,[]).append(frame.assign(study='main',source=TRAIN,target=TRAIN,
                                                           cohort='source',model=m))
    for key,frames in sources.items():save(MAIN/TRAIN,key,pd.concat(frames))
    ranks=pd.concat(sources['endpoint_ranks'])
    summary=ranks.groupby('label_set').agg(mean_rho=('rho','mean'),valid=('rho','count'),
        identical=('identical','sum'),conditions=('path','size')).reset_index()
    summary['changed']=summary.conditions-summary.identical
    save(MAIN/TRAIN,'endpoint_summary',summary)
    all_data=[]
    for target in CLASSES:
        steps,obs=[],[]
        for i,m in enumerate(MODELS):
            cache=EmbeddingCache(m)
            labels=cache.labels(target)
            if i==0:counts[target]=len(np.unique(cache.patients(target))),len(labels)
            s,o,d=target_frame(cache,target,frozen[m][target],labels,sources['trajectory_scores'][i])
            steps.append(s)
            obs.append(o)
            all_data.append(d)
        for key,frames in [('steps',steps),('observed',obs)]:
            save(MAIN/target,key,pd.concat(frames).assign(study='main',source=TRAIN,target=target,cohort='full'))
    # Study counts from the AP/PA split metadata in Table 1B.
    splits={TRAIN:(213365,'Estimation'),MIMIC:(3041,'Internal validation'),NIH:(None,'External validation')}
    save(MAIN,'datasets',[dict(target=d,patients=counts[d][0],studies=studies,images=counts[d][1],role=role)
                          for d,(studies,role) in splits.items()])
    metrics,_,_=ranking.run(MAIN,pd.concat(all_data),METHODS)
    generalization.run(MAIN,metrics)
    from models.image_encoder import SIZES,DIMS,canonical
    arch=['ViT-B/32','ResNet-50','ResNet-50 + Transformer','ResNet-50','Swin-Tiny']
    text=['CLIP Transformer','CXR-BERT','CXR-BERT','BioClinicalBERT','BioClinicalBERT']
    model=pd.DataFrame([[canonical(m),a,t,DIMS[canonical(m)],SIZES[canonical(m)]] for m,a,t in zip(MODELS,arch,text)],
                       columns=['Model','Image','Text','Dim','Input'])
    save(MAIN,'models',model)
    save_report_inputs(MAIN)

if __name__=='__main__':main()
