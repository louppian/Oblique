from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];CACHE=ROOT/'cache/chexzero/nih_test';OUT=ROOT/'results/analysis/chexzero_nih_templates300';OUT.mkdir(parents=True,exist_ok=True);threadpool_limits(8)
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
sys.path.insert(0,str(ROOT/'code'))
from models import chexzero
from data.nih import labels as nih_labels,prompts300,metadata
NAMES=np.array(['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia','No Finding'])
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
# Reuse the exact established 300 NIH strings, including the explicit No Finding pairs.
prompts=np.array(prompts300());assert len(prompts)==300
if not (CACHE/'templates300.npz').exists():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(8);model=chexzero.load().requires_grad_(False);tokens=chexzero.tokenize(prompts,model.context_length)
    with torch.inference_mode():texts=torch.cat([F.normalize(model.encode_text(batch.cuda()).float(),dim=-1) for batch in tokens.split(100)]).cpu().numpy()
    save_arrays(CACHE/'templates300.npz',texts=texts,prompts=prompts);del model
text_cache=np.load(CACHE/'templates300.npz');assert np.array_equal(text_cache['prompts'],prompts)
text=unit(text_cache['texts'].astype(float)).reshape(2,15,10,-1);a=np.load(CACHE/'embeddings.npz');old=np.load(ROOT/'results/analysis/chexzero_nih_uncertainty/evaluation.npz');assert np.array_equal(a['image_ids'],old['image_ids'])
x=unit(a['images'].astype(float));positive=x@text[0].mean(1).T;negative=x@text[1].mean(1).T;scores=positive-negative;pred=scores.argmax(1)
# Check averaging the ten paired cosine differences against the efficient matrix form.
assert np.max(abs(scores[:3]-np.einsum('nd,ckd->nck',x[:3],text[0]-text[1]).mean(2)))<1e-12
meta=metadata().loc[a['image_ids']];labels=meta['Finding Labels'].str.split('|').map(set);y=nih_labels(a['image_ids']);assert np.array_equal(y[:,:14],old['labels']);assert np.array_equal(y[:,14],~y[:,:14].any(1))
correct=y[np.arange(len(y)),pred];A=old['A'];E=old['E'];frame=pd.DataFrame(dict(image_id=a['image_ids'],true_labels=meta['Finding Labels'].to_numpy(),prediction=NAMES[pred],prediction_mean_margin=scores[np.arange(len(y)),pred],correct=correct,A=A,E=E));frame.to_csv(OUT/'samples.csv',index=False,float_format='%.10g')
rows=[]
for metric,values in [('A',A),('E',E)]:
    good=values[correct];bad=values[~correct];rows.append(dict(metric=metric,N=len(y),N_correct=int(correct.sum()),N_error=int((~correct).sum()),accuracy=correct.mean(),correct_mean=good.mean(),error_mean=bad.mean(),difference=bad.mean()-good.mean(),correct_median=np.median(good),error_median=np.median(bad),error_higher_AUROC=roc_auc_score(~correct,values)))
result=pd.DataFrame(rows);result.to_csv(OUT/'comparison.csv',index=False,float_format='%.10g');print(result.to_string(index=False),flush=True)
cm=y.astype(np.int64).T@np.eye(15,dtype=np.int64)[pred];assert cm.sum()==y.sum() and np.array_equal(cm.sum(1),y.sum(0));norm=cm/cm.sum(1,keepdims=True)
pd.DataFrame(cm,index=NAMES,columns=NAMES).rename_axis('True label').to_csv(OUT/'confusion_counts.csv');pd.DataFrame(norm,index=NAMES,columns=NAMES).rename_axis('True label').to_csv(OUT/'confusion_row_normalized.csv',float_format='%.8f')
for values,name,title in [(cm,'confusion_counts','Count'),(norm,'confusion_row_normalized','Row percentage')]:
    fig,ax=plt.subplots(figsize=(15,12));im=ax.imshow(values,cmap='Blues',vmin=0,vmax=values.max() if name=='confusion_counts' else 1)
    for i in range(15):
        for j in range(15):
            s=str(cm[i,j]) if name=='confusion_counts' else f'{100*norm[i,j]:.1f}';ax.text(j,i,s,ha='center',va='center',fontsize=8,color='white' if values[i,j]>(values.max() if name=='confusion_counts' else 1)*.55 else 'black')
    ax.set(xticks=np.arange(15),yticks=np.arange(15),xticklabels=NAMES,yticklabels=NAMES,xlabel='Predicted top-1 mean positive-negative margin',ylabel='True NIH label',title=f'CheXzero NIH / 300 texts, 10 pairs per class / {title}\nMulti-label images contribute once per true label');plt.setp(ax.get_xticklabels(),rotation=55,ha='right');fig.colorbar(im,ax=ax,fraction=.035);fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,metric,values in zip(axes,['A','E'],[A,E]):
    ax.boxplot([values[correct],values[~correct]],tick_labels=['Correct','Error'],showfliers=False,showmeans=True);ax.set(title=f'{metric}: error-higher AUROC {roc_auc_score(~correct,values):.4f}',ylabel=metric)
fig.suptitle('CheXzero NIH: maximum mean margin over 10 template pairs per class');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
pd.DataFrame(dict(label=NAMES,true_N=y.sum(0),predicted_N=np.bincount(pred,minlength=15),correct_N=np.diag(cm))).to_csv(OUT/'class_counts.csv',index=False)
pd.DataFrame([dict(label=name,template=k+1,positive=prompts[j*10+k],negative=prompts[150+j*10+k]) for j,name in enumerate(NAMES) for k in range(10)]).to_csv(OUT/'template_pairs.csv',index=False)
save_arrays(OUT/'evaluation.npz',image_ids=a['image_ids'],labels=y,prediction=pred,scores=scores,positive_mean_cosine=positive,negative_mean_cosine=negative,correct=correct,A=A,E=E)
(OUT/'protocol.txt').write_text('Frozen CheXzero checkpoint and unchanged NIH image embeddings, mean direction, independent RGB U(0,1) noise direction, A and E.\nExact existing NIH template set reused from cache/clip/nih_test_vitl14_224/embeddings.npz prompts: 2 polarities x 15 labels x 10 templates = 300 strings / 150 pairs. Re-encoded with CheXzero. For each label score=mean over ten paired positive-minus-negative cosines; each text individually normalized; averaged vectors kept at their original norm to preserve mean-cosine definition. Choose maximum across 15 scores. No Finding uses explicit normal-versus-abnormal template pairs from the existing set. Exact strings saved in template_pairs.csv.\nCorrect iff predicted label belongs to ground-truth labels. A/E and accuracy count each image once. Confusion rows=true label, columns=prediction; multi-label images contribute once in every true-label row, so off-diagonal cells may represent an image correctly predicted as another annotated disease.\n',encoding='utf-8')
print('No Finding: true',int(y[:,14].sum()),'predicted',int((pred==14).sum()),'correct',int(cm[14,14]),flush=True)
