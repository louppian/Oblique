"""Outline v5. Freeze label-free predictions before the diagnostic and observed evaluation."""
from importlib import import_module
import numpy as np
import pandas as pd
from common import MAIN,MODELS,TRAIN,MIMIC,NIH,CLASSES,LABELED,EmbeddingCache,save,save_report_inputs
import section51_geometry as geometry
import section52_prediction as prediction
import section53_generalization as generalization
import section54_classification as classification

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

    print('5.1 Independent references',flush=True)
    noise,reports={},{}
    angles=[]
    for m,root in roots.items():
        with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
            noise[m],reports[m]=geometry.references(caches[m],g['mu'],t['directions'])
        angles.append(reports[m].pop('reference_steps').assign(model=m))
    collect(reports)
    refs=pd.concat([r['concentration'] for r in reports.values()])
    save(folder,'concentration_summary',refs.groupby('reference',sort=False,as_index=False).R.median())
    steps=steps.merge(pd.concat(angles),on=['model','path','k'],validate='1:1')
    save(folder,'trajectory_steps',steps)
    save(folder,'reference_summary',steps.groupby(['path','reference','k'],sort=False,as_index=False).angle.median())

    print('5.2 Label-free predictions from names alone and with clean images',flush=True)
    banks,reports,inputs={},{},{}
    scores={q:[] for q in CLASSES}
    for m,root in roots.items():
        print('  Predicting',m,flush=True)
        with np.load(root/'geometry.npz') as g,np.load(root/'trajectories.npz') as t:
            banks[m],by_target,inputs[m],reports[m]=prediction.predict(caches[m],g,t,noise.pop(m))
        for target,frame in by_target.items():scores[target].append(frame.assign(model=m))
    collect(reports)
    ranks=pd.concat([r['endpoint_ranks'] for r in reports.values()])
    summary=ranks.groupby('label_set',as_index=False).agg(mean_rho=('rho','mean'),valid=('rho','count'),
        identical=('identical','sum'),conditions=('path','size'))
    summary['changed']=summary.conditions-summary.identical
    save(folder,'endpoint_summary',summary)
    scores={target:pd.concat(parts,ignore_index=True) for target,parts in scores.items()}
    return banks,scores,inputs


def diagnose(caches,inputs,scores):
    """Add input 3 only after inputs 1 and 2 are fixed for both Test sets."""
    print('5.4 Clean-label diagnostic on the full finding sets',flush=True)
    keys=['model','path','item']
    predictions={}
    for target in CLASSES:
        parts=[generalization.diagnostic(target,c.labels(target),*inputs[m][target]).assign(model=m)
               for m,c in caches.items()]
        frame=pd.concat(parts,ignore_index=True)
        merged=scores[target].merge(frame[keys+[LABELED]],on=keys,validate='1:1')
        if len(merged)!=len(frame) or len(merged)!=len(scores[target]):
            raise ValueError(f'Unmatched diagnostic predictions for {target}')
        save(MAIN/target,'diagnostic',frame)
        save(MAIN/target,'predictions',merged)
        predictions[target]=merged
    return predictions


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
    banks,scores,inputs=train(caches)
    predictions=diagnose(caches,inputs,scores)
    del inputs
    study_inputs()
    print('5.4 Observed Test margins, decision flips and AUROC',flush=True)
    data=pd.concat([evaluate(caches,banks,predictions[target],target) for target in CLASSES],ignore_index=True)
    summarize(data)


def summarize(data):
    print('5.2-5.4 Finding ranks, matched comparisons and classification',flush=True)
    shifts=prediction.rankings(MAIN,data)
    generalization.run(MAIN,data,shifts)
    classification.report(MAIN,data)
    save_report_inputs(MAIN)
    print('Saved',MAIN,flush=True)


if __name__=='__main__':
    main()
