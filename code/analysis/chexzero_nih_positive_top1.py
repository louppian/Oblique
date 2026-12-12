from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/analysis/chexzero_nih_positive_top1';OUT.mkdir(parents=True,exist_ok=True);threadpool_limits(8)
NAMES=np.array(['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia'])
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
a=np.load(ROOT/'cache/chexzero/nih_test/embeddings.npz'); old=np.load(ROOT/'results/analysis/chexzero_nih_uncertainty/evaluation.npz'); assert np.array_equal(a['image_ids'],old['image_ids'])
scores=unit(a['images'].astype(float))@unit(a['texts'][:14].astype(float)).T;pred=scores.argmax(1);y=old['labels'];correct=y[np.arange(len(y)),pred];has_disease=y.any(1);A=old['A'];E=old['E']
frame=pd.DataFrame(dict(image_id=a['image_ids'],true_labels=['|'.join(NAMES[row]) if row.any() else 'No Finding' for row in y],prediction=NAMES[pred],prediction_cosine=scores[np.arange(len(y)),pred],correct=correct,A=A,E=E));frame.to_csv(OUT/'samples.csv',index=False,float_format='%.10g')
rows=[]
for group,mask in [('All NIH test',np.ones(len(y),bool)),('At least one of 14 diseases',has_disease)]:
    for metric,values in [('A',A),('E',E)]:
        good=values[mask&correct];bad=values[mask&~correct];rows.append(dict(group=group,metric=metric,N=int(mask.sum()),N_correct=len(good),N_error=len(bad),correct_mean=good.mean(),error_mean=bad.mean(),difference=bad.mean()-good.mean(),correct_median=np.median(good),error_median=np.median(bad),error_higher_AUROC=roc_auc_score(~correct[mask],values[mask])))
result=pd.DataFrame(rows);result.to_csv(OUT/'comparison.csv',index=False,float_format='%.10g');print(result.to_string(index=False));print('No Finding',int((~has_disease).sum()));print('prompts',a['prompts'][:14].tolist())
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,metric,values in zip(axes,['A','E'],[A,E]):
    ax.boxplot([values[correct],values[~correct]],tick_labels=['Correct','Error'],showfliers=False,showmeans=True);ax.set(title=f'{metric}: error-higher AUROC {roc_auc_score(~correct,values):.4f}',ylabel=metric)
fig.suptitle('CheXzero NIH: nearest positive disease text (14 candidates)');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
(OUT/'protocol.txt').write_text('Same frozen encoder, mean, independent RGB uniform noise direction and A/E arrays as chexzero_nih_uncertainty. Only prediction rule changes.\nCandidate texts: '+', '.join(a['prompts'][:14].tolist())+'\nTop-1 positive text by cosine. A prediction is correct when its disease occurs in the NIH multi-label ground truth. Each image contributes once.\nAll 25596 official test images retained. No Finding images have no positive disease among these 14 candidates and thus count as errors under this rule. A separate row restricted to images with at least one of the 14 diseases makes this effect explicit.\n',encoding='utf-8')
