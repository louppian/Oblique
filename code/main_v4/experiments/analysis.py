"""Predict from frozen Train moments and clean Test images, then measure outcomes."""
from importlib import import_module
import numpy as np
import pandas as pd
from common import MAIN,MODELS,TRAIN,MIMIC,NIH,CLASSES,EmbeddingCache,save,save_report_inputs
import section51_geometry as geometry
import section52_references as references
import section53_prediction as prediction
import section54_generalization as generalization
import section55_classification as classification

estimation=import_module('utils.5_train_estimation')


def train(caches):
    folder=MAIN/TRAIN
    roots={m:estimation.directory(c) for m,c in caches.items()}
    def collect(reports):
        for key in next(iter(reports.values())):
            frame=pd.concat([report[key].assign(model=m) for m,report in reports.items()],ignore_index=True)
            save(folder,key,frame)

    print('5.1 MIMIC Train geometry',flush=True)
    steps,endpoints=[],[]
    for m,root in roots.items():
        with np.load(root/'trajectories.npz') as t:
            frame,pairs=geometry.run(t)
        steps.append(frame.assign(model=m))
        endpoints.append(pairs.assign(model=m))
    steps=pd.concat(steps,ignore_index=True)
    save(folder,'endpoint_angles',pd.concat(endpoints,ignore_index=True))
    save(folder,'geometry_summary',steps.groupby(['path','k'],sort=False,as_index=False).median(numeric_only=True))

    print('5.2 Independent references',flush=True)
    noise,reports={},{}
    angles=[]
    for m,root in roots.items():
        with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
            noise[m],reports[m]=references.run(caches[m],g['mu'],t['directions'])
        angles.append(reports[m].pop('reference_steps').assign(model=m))
    collect(reports)
    refs=pd.concat([r['concentration'] for r in reports.values()])
    save(folder,'concentration_summary',refs.groupby('reference',sort=False,as_index=False).R.median())
    steps=steps.merge(pd.concat(angles),on=['model','path','k'],validate='1:1')
    save(folder,'trajectory_steps',steps)
    save(folder,'reference_summary',steps.groupby(['path','reference','k'],sort=False,as_index=False).angle.median())

    print('5.3.1 Train and clean Test predictions',flush=True)
    banks,reports={},{}
    scores={q:[] for q in CLASSES}
    for m,root in roots.items():
        print('  Predicting',m,flush=True)
        with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
            banks[m],by_target,reports[m]=prediction.predict(caches[m],g,t,noise.pop(m))
        for target,frame in by_target.items():scores[target].append(frame.assign(model=m))
    collect(reports)
    ranks=pd.concat([r['endpoint_ranks'] for r in reports.values()])
    summary=ranks.groupby('label_set',as_index=False).agg(mean_rho=('rho','mean'),valid=('rho','count'),
        identical=('identical','sum'),conditions=('path','size'))
    summary['changed']=summary.conditions-summary.identical
    save(folder,'endpoint_summary',summary)
    for target,parts in scores.items():
        scores[target]=pd.concat(parts,ignore_index=True)
        save(MAIN/target,'predictions',scores[target])
    return banks,scores


def evaluate(caches,banks,scores,target):
    rows=[classification.observe(c,target,banks[m][target]) for m,c in caches.items()]
    clean,steps,observed=[pd.concat(parts,ignore_index=True).assign(study='main',source=TRAIN,target=target)
                          for parts in zip(*rows)]
    for key,frame in [('clean',clean),('steps',steps),('observed',observed)]:
        save(MAIN/target,key,frame)
    return prediction.cohorts(observed,scores,target)


def study_inputs():
    from dataloader import nih
    from models.image_encoder import SIZES,DIMS,canonical
    frontal=import_module('utils.2_data_validation')._frontal()
    datasets=[]
    for target,split,role in [(TRAIN,'train','Estimation'),(MIMIC,'test','Internal validation')]:
        rows=frontal[frontal.split==split]
        datasets.append(dict(target=target,patients=rows.subject_id.nunique(),studies=rows.study_id.nunique(),
                             images=len(rows),role=role))
    patients=nih.metadata().loc[nih.ids(),'Patient ID']
    datasets.append(dict(target=NIH,patients=patients.nunique(),studies=None,images=len(patients),role='External validation'))
    save(MAIN,'datasets',datasets)
    arch=['ViT-B/32','ResNet-50','ResNet-50 + Transformer','ResNet-50','Swin-Tiny']
    text=['CLIP Transformer','CXR-BERT','CXR-BERT','BioClinicalBERT','BioClinicalBERT']
    model=pd.DataFrame([[canonical(m),a,t,DIMS[canonical(m)],SIZES[canonical(m)]] for m,a,t in zip(MODELS,arch,text)],
                       columns=['Model','Image','Text','Dim','Input'])
    save(MAIN,'models',model)


def main():
    caches={m:EmbeddingCache(m) for m in MODELS}
    banks,scores=train(caches)
    study_inputs()
    print('5.3.2 Test margins and classification measurements',flush=True)
    data=pd.concat([evaluate(caches,banks,scores[target],target) for target in CLASSES],ignore_index=True)
    summarize(data)


def summarize(data):
    metrics,shifts=prediction.rankings(MAIN,data)
    print('5.4-5.5 Classification metrics, matched comparisons and transfer',flush=True)
    classification_metrics=classification.report(MAIN,data)
    generalization.run(MAIN,metrics,classification_metrics,shifts)
    save_report_inputs(MAIN)
    print('Saved',MAIN,flush=True)


if __name__=='__main__':
    main()
