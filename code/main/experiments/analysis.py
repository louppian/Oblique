"""Evaluate the frozen Train estimates on MIMIC Test and NIH Test."""
from importlib import import_module
import numpy as np
import pandas as pd
from common import (MAIN,MODELS,TRAIN,MIMIC,NIH,CLASSES,PATHS,COMMON,ONLY,METHODS,
                    names,validation,save_report_inputs,EmbeddingCache,save)
from utils.geometry import project
import section51_references as references
import section52_trajectories as trajectories
import section53_displacement as displacement
import section54_rankings as ranking
import section55_generalization as generalization
import section56_stability as stability
import section57_classification as classification

estimation=import_module('utils.6_train_estimation')

def source(cache):
    bank,scores,tag,patients,count,ids_hash,times=estimation.load(cache)
    root=estimation.directory(cache)
    items=list(dict.fromkeys(names(MIMIC)+names(NIH)))
    h=estimation.directions(bank)
    with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
        M,clean=g['path_cov'],g['clean_cov']
        anchors,outputs=references.run(cache,g['mu'],h,items)
        ev=outputs['endpoint_variance']
        ev['clean_variance']=np.tile(project(clean,h),7)
        ev['endpoint_variance']=ev.clean_variance+ev.noise_variance
        outputs['endpoint_ranks']=references.compare(ev)
        outputs.update(trajectories.run(t,anchors,h,items,clean,M))
        outputs.update(displacement.run(t,M,h,items))
        outputs['cost']=pd.DataFrame([dict(fit_or_reload_seconds=times[0],freeze_seconds=times[1],
            matrix_bytes=M.nbytes,float32_bytes=M.size*4)])
        samples=t['samples']
    result={}
    for target in CLASSES:
        sample=samples[:,:,[items.index(n) for n in names(target)]].transpose(1,0,2)
        np.testing.assert_allclose(sample[-1],scores[target][-1],atol=1e-10)
        result[target]=(bank[target],scores[target],sample)
    return outputs,result,tag,patients,count,ids_hash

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
    sources={}
    frozen={}
    tag=None
    for m in MODELS:
        cache=EmbeddingCache(m)
        print('Loading Train estimates',m,flush=True)
        report,frozen[m],tags,patients,count,ids_hash=source(cache)
        if tag is None:
            tag,train_patients,train_count,train_hash=tags,patients,count,ids_hash
        if (tags,count,ids_hash)!=(tag,train_count,train_hash):
            raise ValueError(f'Train cohort or sampling mismatch: {m}')
        np.testing.assert_array_equal(patients,train_patients)
        for key,frame in report.items():
            sources.setdefault(key,[]).append(frame.assign(study='main',source=TRAIN,target=TRAIN,
                                                           cohort='source',model=m))
    for key,frames in sources.items():save(MAIN/TRAIN,key,pd.concat(frames))
    ranks=pd.concat(sources['endpoint_ranks'])
    summary=ranks.groupby('label_set').agg(mean_rho=('rho','mean'),valid=('rho','count'),
        identical=('identical','sum'),conditions=('path','size')).reset_index()
    summary['changed']=summary.conditions-summary.identical
    save(MAIN/TRAIN,'endpoint_summary',summary)
    trials=[]
    all_data=[]
    for target in CLASSES:
        steps,obs=[],[]
        for i,m in enumerate(MODELS):
            cache=EmbeddingCache(m)
            validation.validate(cache,target,base)
            if target==MIMIC and np.intersect1d(train_patients,base[MIMIC][1]).size:
                raise ValueError('Train/Test patient overlap')
            s,o,d,t=target_frame(cache,target,frozen[m][target],base[target][2],
                                 sources['trajectory_scores'][i],tag)
            steps.append(s)
            obs.append(o)
            trials.extend(t)
            all_data.append(d)
        for key,frames in [('steps',steps),('observed',obs)]:
            save(MAIN/target,key,pd.concat(frames).assign(study='main',source=TRAIN,target=target,cohort='full'))
    # Study counts from the AP/PA split metadata in Table 1B.
    splits={TRAIN:(213365,'Estimation'),MIMIC:(3041,'Internal validation'),NIH:(None,'External validation')}
    save(MAIN,'datasets',[dict(target=d,patients=len(train_patients) if d==TRAIN else len(np.unique(base[d][1])),
        studies=studies,images=train_count if d==TRAIN else len(base[d][0]),role=role) for d,(studies,role) in splits.items()])
    stability.summarize(trials)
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
