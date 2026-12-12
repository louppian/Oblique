from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/analysis/coco_cifar_uncertainty_errors'; OUT.mkdir(parents=True,exist_ok=True)
threadpool_limits(8)
CONDITIONS=[('CIFAR-10 CLIP L/14','cifar10_vitl14','vit-l-14'),('CIFAR-100 CLIP B/16','cifar100_vitb16','vit-b-16'),('COCO CLIP L/14','coco_val_vitl14_224','vit-l-14'),('COCO SigLIP B/16','coco_val_siglip_vitb16','vit-b-16-siglip')]
def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
rows=[]; fig,axes=plt.subplots(2,4,figsize=(15,8))
for col,(name,cache,model) in enumerate(CONDITIONS):
    a=np.load(ROOT/'cache/clip'/cache/'embeddings.npz'); x=unit(a['images'].astype(float)); t=unit(a['texts'].astype(float)); noise=unit(np.load(ROOT/'cache/clip'/('decomposition_noise_'+model)/'image_noise.npy').astype(float))
    r=unit(x.mean(0)); b=unit(noise.mean(0)); g=r@b; A=(1-(x@r-x@b)/(1-g))/2
    old=pd.read_csv(ROOT/'results/analysis/coco_cifar_direction_metrics'/(cache+'_samples.csv')); assert np.array_equal(old.row,np.arange(len(x)))
    E=old.E_k20.to_numpy(); pred=np.concatenate([(x[start:start+512]@t.T).argmax(1) for start in range(0,len(x),512)])
    correct=a['caption_image'][pred]==np.arange(len(x)) if 'caption_image' in a else pred==a['labels']; error=~correct
    previous=pd.read_csv(ROOT/'code/analysis/NIH_VIT-L_14_224/comparison/plane_residual.csv'); expected=previous[(previous.condition.str.replace(' ·','',regex=False)==name)&(previous.group=='all')].accuracy.iloc[0]
    assert abs(correct.mean()-expected)<5.1e-5
    frame=pd.DataFrame({'condition':name,'row':np.arange(len(x)),'image_id':a['image_ids'] if 'image_ids' in a else np.arange(len(x)),'correct':correct,'prediction_index':pred,'A':A,'E_k20':E})
    frame.to_csv(OUT/(cache+'_samples.csv'),index=False,float_format='%.10g')
    for row,(metric,values) in enumerate([('A',A),('E',E)]):
        good=values[correct]; bad=values[error]; auc=roc_auc_score(error,values)
        rows.append(dict(condition=name,metric=metric,N_correct=len(good),N_error=len(bad),correct_mean=good.mean(),error_mean=bad.mean(),mean_difference=bad.mean()-good.mean(),correct_median=np.median(good),error_median=np.median(bad),median_difference=np.median(bad)-np.median(good),correct_q25=np.quantile(good,.25),correct_q75=np.quantile(good,.75),error_q25=np.quantile(bad,.25),error_q75=np.quantile(bad,.75),error_higher_AUROC=auc))
        ax=axes[row,col]; plot=ax.boxplot([good,bad],tick_labels=['Correct','Error'],showfliers=False,patch_artist=True,showmeans=True)
        for patch,color in zip(plot['boxes'],['#77aadd','#ee8866']): patch.set_facecolor(color)
        ax.set(title=f'{name}\n{metric}: AUROC {auc:.4f}',ylabel=metric); ax.grid(axis='y',alpha=.2)
    print(name,'correct',correct.sum(),'error',error.sum(),flush=True)
summary=pd.DataFrame(rows); summary.to_csv(OUT/'comparison.csv',index=False,float_format='%.10g'); print(summary.to_string(index=False),flush=True)
fig.suptitle('Do errors receive higher geometric uncertainty?\nFrozen encoder, mean and independent RGB uniform noise reference',fontsize=14); fig.tight_layout(rect=[0,0,1,.93]); fig.savefig(OUT/'comparison.png',dpi=180); plt.close(fig)
(OUT/'protocol.txt').write_text('A=(1-alpha+beta)/2=1-h, raw values retained. E=mean of 1-q dot q_neighbor for k=20. Current dataset is the reference, with self excluded. Existing E values reused from the verified exact-neighbor calculation.\nEncoder, mean direction and existing independent RGB U(0,1) 1000-image noise direction are fixed per condition. Mean matches the existing plane_residual analysis.\nCIFAR: original frozen image/text cosine argmax versus class label. COCO: original cosine top-1 caption belongs to the query image. All 25014 captions are candidates. Original correctness agrees with existing plane_residual results.\nFor each metric compare correct and error distributions. Difference=error minus correct. AUROC=P(metric(error)>metric(correct))+0.5*P(tie); 0.5 is chance, greater than 0.5 means errors tend to receive higher uncertainty. Direction remains higher=more uncertain for both A and E.\nThese results evaluate association of the proposed uncertainty proxies with prediction errors. Cause-specific aleatoric/epistemic validation requires observation ambiguity and training-support interventions. This analysis keeps the encoder and data fixed.\nBoxplots show median, interquartile range and 1.5-IQR whiskers; triangles mark means; outliers omitted from plot only. CSV retains all samples.\n',encoding='utf-8')
