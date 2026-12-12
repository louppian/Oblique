from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/analysis/chexzero_nih_positive15';OUT.mkdir(parents=True,exist_ok=True);CACHE=ROOT/'cache/chexzero/nih_test';threadpool_limits(8)
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.embedding_cache import save_array,collect
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
sys.path.insert(0,str(ROOT/'code'))
from models import chexzero
from data.nih import labels as nih_labels,prompts300,metadata
NAMES=np.array(['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia','No Finding'])
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
a=np.load(CACHE/'embeddings.npz');old=np.load(ROOT/'results/analysis/chexzero_nih_uncertainty/evaluation.npz');assert np.array_equal(a['image_ids'],old['image_ids'])
if not (CACHE/'no_finding_text.npy').exists():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(8);model=chexzero.load().requires_grad_(False);tokens=chexzero.tokenize(['No Finding'],model.context_length)
    with torch.inference_mode():text=F.normalize(model.encode_text(tokens.cuda()).float(),dim=-1).cpu().numpy()
    save_array(CACHE/'no_finding_text.npy',text);del model
t=np.concatenate([a['texts'][:14],np.load(CACHE/'no_finding_text.npy')]);scores=unit(a['images'].astype(float))@unit(t.astype(float)).T;pred=scores.argmax(1)
meta=metadata().loc[a['image_ids']];labels=meta['Finding Labels'].str.split('|').map(set);y=nih_labels(a['image_ids']);assert np.array_equal(y[:,:14],old['labels']);assert np.array_equal(y[:,14],~y[:,:14].any(1))
correct=y[np.arange(len(y)),pred];A=old['A'];E=old['E'];frame=pd.DataFrame(dict(image_id=a['image_ids'],true_labels=meta['Finding Labels'].to_numpy(),prediction=NAMES[pred],prediction_cosine=scores[np.arange(len(y)),pred],correct=correct,A=A,E=E));frame.to_csv(OUT/'samples.csv',index=False,float_format='%.10g')
rows=[]
for metric,values in [('A',A),('E',E)]:
    good=values[correct];bad=values[~correct];rows.append(dict(metric=metric,N=len(y),N_correct=int(correct.sum()),N_error=int((~correct).sum()),accuracy=correct.mean(),correct_mean=good.mean(),error_mean=bad.mean(),difference=bad.mean()-good.mean(),correct_median=np.median(good),error_median=np.median(bad),error_higher_AUROC=roc_auc_score(~correct,values)))
result=pd.DataFrame(rows);result.to_csv(OUT/'comparison.csv',index=False,float_format='%.10g');print(result.to_string(index=False),flush=True)
# Each ground-truth label contributes one count to its row and the image's top-1 column.
cm=y.astype(np.int64).T@np.eye(15,dtype=np.int64)[pred];assert cm.sum()==y.sum() and np.array_equal(cm.sum(1),y.sum(0));norm=cm/cm.sum(1,keepdims=True)
pd.DataFrame(cm,index=NAMES,columns=NAMES).rename_axis('True label').to_csv(OUT/'confusion_counts.csv');pd.DataFrame(norm,index=NAMES,columns=NAMES).rename_axis('True label').to_csv(OUT/'confusion_row_normalized.csv',float_format='%.8f')
for values,name,title in [(cm,'confusion_counts','Count'),(norm,'confusion_row_normalized','Row percentage')]:
    fig,ax=plt.subplots(figsize=(15,12));im=ax.imshow(values,cmap='Blues',vmin=0,vmax=values.max() if name=='confusion_counts' else 1)
    for i in range(15):
        for j in range(15):
            s=str(cm[i,j]) if name=='confusion_counts' else f'{100*norm[i,j]:.1f}';ax.text(j,i,s,ha='center',va='center',fontsize=8,color='white' if values[i,j]>(values.max() if name=='confusion_counts' else 1)*.55 else 'black')
    ax.set(xticks=np.arange(15),yticks=np.arange(15),xticklabels=NAMES,yticklabels=NAMES,xlabel='Predicted top-1 positive text',ylabel='True NIH label',title=f'CheXzero NIH / 15 positive candidates / {title}\nMulti-label images contribute once per true label');plt.setp(ax.get_xticklabels(),rotation=55,ha='right');fig.colorbar(im,ax=ax,fraction=.035);fig.tight_layout();fig.savefig(OUT/(name+'.png'),dpi=160);plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,4))
for ax,metric,values in zip(axes,['A','E'],[A,E]):
    ax.boxplot([values[correct],values[~correct]],tick_labels=['Correct','Error'],showfliers=False,showmeans=True);ax.set(title=f'{metric}: error-higher AUROC {roc_auc_score(~correct,values):.4f}',ylabel=metric)
fig.suptitle('CheXzero NIH: top-1 of 15 positive texts including No Finding');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
print('Confusion label counts',cm.sum(),'No Finding true',int(y[:,14].sum()),'predicted',int((pred==14).sum()),'correct',int(cm[14,14]),flush=True)
save_arrays(OUT/'evaluation.npz',image_ids=a['image_ids'],labels=y,prediction=pred,scores=scores,correct=correct,A=A,E=E,texts=t)
(OUT/'protocol.txt').write_text('CheXzero official frozen checkpoint and cached NIH test images unchanged. Same fixed image mean, RGB independent uniform noise direction, A and E as previous analysis. Only add text No Finding to the 14 positive disease candidates, encoded with the same checkpoint.\nTop-1 cosine among 15 positive texts. Correct iff prediction is one of the annotated NIH labels. Each image contributes once to A/E comparison and accuracy.\nConfusion matrix rows=ground-truth labels, columns=top-1 predictions. Multi-label images contribute once in each true-label row. Thus total matrix counts equal total label occurrences, and off-diagonal cells can include a prediction that matches another true label on the same image. Image-level correctness comes from samples.csv, not trace(matrix)/sum(matrix). Counts and row-normalized matrix both supplied.\n',encoding='utf-8')
