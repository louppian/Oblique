from pathlib import Path
import sys,json,hashlib,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
from torchvision.transforms.functional import resize
from torchvision.transforms import InterpolationMode
from PIL import Image
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; CACHE=ROOT/'cache/chexzero/nih_test'; OUT=ROOT/'results/analysis/chexzero_nih_uncertainty'; WEIGHT=ROOT/'ckpt/CheXzero/best_64_0.0001_original_35000_0.864.pt'
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.embedding_cache import collect,get_arrays
from data.cache import save_arrays
sys.path.insert(0,str(ROOT/'code'))
from data.noise import uniform,rgb
from data import nih
from models import chexzero
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia']
TERMS=['Atelectasis','Cardiomegaly','Pleural Effusion','Infiltration','Lung Mass','Lung Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural Thickening','Hernia']
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
class NIHImages(Dataset):
    def __init__(self,paths,resolution):self.paths=paths;self.resolution=resolution
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as image:raw=np.asarray(image.convert('L'),dtype=np.float32)
        return chexzero.preprocess(raw,self.resolution)


def main():
    CACHE.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True); threadpool_limits(8);torch.set_num_threads(8)
    ids=nih.ids(); assert len(ids)==25596 and len(np.unique(ids))==len(ids)
    prompts=TERMS+['no '+s for s in TERMS]
    def build_embeddings():
        model=chexzero.load().requires_grad_(False);resolution=int(model.visual.input_resolution)
        lookup=nih.paths();paths=[lookup[s] for s in ids];tokens=chexzero.tokenize(prompts,model.context_length)
        start=time.time(); parts=[]
        with torch.inference_mode():
            text=F.normalize(model.encode_text(tokens.cuda()).float(),dim=-1).cpu().numpy()
            for i,batch in enumerate(DataLoader(NIHImages(paths,resolution),batch_size=64,num_workers=6,pin_memory=True)):
                parts.append(F.normalize(model.encode_image(batch.cuda(non_blocking=True)).float(),dim=-1))
                if (i+1)%40==0:print('Images',min((i+1)*64,len(ids)),'/',len(ids),'seconds',round(time.time()-start),flush=True)
            images=torch.cat(parts).cpu().numpy(); del parts
            rng=np.random.default_rng(np.random.SeedSequence([0,1101])); parts=[]
            for start in range(0,1000,64):
                pixels=rgb(uniform(rng,(min(64,1000-start),resolution,resolution),'nih')); batch=torch.from_numpy(pixels).permute(0,3,1,2).cuda(); parts.append(F.normalize(model.encode_image((batch*255-101.48761)/83.43944).float(),dim=-1))
            noise=torch.cat(parts).cpu().numpy()
        arrays=dict(images=images, texts=text, image_ids=ids, noise=noise, prompts=np.array(prompts), resolution=resolution)
        del model,parts;torch.cuda.empty_cache()
        return arrays
    get_arrays(CACHE / 'embeddings.npz',build_embeddings)
    a=np.load(CACHE/'embeddings.npz'); assert np.array_equal(a['image_ids'],ids) and a['prompts'].tolist()==prompts
    x=unit(a['images'].astype(float));t=unit(a['texts'].astype(float));noise=unit(a['noise'].astype(float));r=unit(x.mean(0));b=unit(noise.mean(0));g=r@b;c=x@r;n=x@b;alpha=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g);A=(1-alpha+beta)/2;v=x-alpha[:,None]*r-beta[:,None]*b;length=np.linalg.norm(v,axis=1);q=unit(v)
    assert length.min()>1e-8 and max(abs(q@r).max(),abs(q@b).max())<1e-10
    assert np.max(abs(A-(1-(c-n)/(1-g))/2))<1e-12
    with torch.inference_mode():
        qt=torch.tensor(q,device='cuda',dtype=torch.float32); parts=[]
        for start in range(0,len(q),512):
            sim=qt[start:start+512]@qt.T; sim[torch.arange(len(sim),device='cuda'),start+torch.arange(len(sim),device='cuda')]=-torch.inf;parts.append(1-sim.topk(20,dim=1).values.mean(1))
        E=torch.cat(parts).cpu().numpy()
    # Independent float64 check of exact neighbor values at fixed rows.
    checked=np.array([0,len(q)//2,len(q)-1]); sim=q[checked]@q.T;sim[np.arange(3),checked]=-np.inf; assert np.max(abs(E[checked]-(1-np.partition(sim,-20,axis=1)[:,-20:].mean(1))))<2e-6
    meta=nih.metadata().loc[ids];y=nih.labels(ids,False);margin=x@t[:14].T-x@t[14:].T;pred=margin>=0;error=pred!=y
    save_arrays(OUT/'evaluation.npz',image_ids=ids,labels=y,prediction=pred,margin=margin,A=A,E=E,mean_direction=r,noise_direction=b,alpha=alpha,beta=beta,residual_norm=length)
    samples=pd.DataFrame(dict(image_id=ids,patient_id=meta['Patient ID'].to_numpy(),A=A,E=E))
    rows=[];groups=[];performance=[]
    def compare(disease,err,aa,ee):
        for metric,values in [('A',aa),('E',ee)]:
            good=values[~err];bad=values[err];rows.append(dict(disease=disease,metric=metric,N_correct=len(good),N_error=len(bad),correct_mean=good.mean(),error_mean=bad.mean(),difference=bad.mean()-good.mean(),correct_median=np.median(good),error_median=np.median(bad),error_higher_AUROC=roc_auc_score(err,values)))
    for j,name in enumerate(NAMES):
        samples[name+'_label']=y[:,j]; samples[name+'_prediction']=pred[:,j];samples[name+'_margin']=margin[:,j];samples[name+'_correct']=~error[:,j]; compare(name,error[:,j],A,E)
        performance.append(dict(disease=name,N_positive=int(y[:,j].sum()),classification_AUROC=roc_auc_score(y[:,j],margin[:,j]),TP=int((y[:,j]&pred[:,j]).sum()),TN=int((~y[:,j]&~pred[:,j]).sum()),FP=int((~y[:,j]&pred[:,j]).sum()),FN=int((y[:,j]&~pred[:,j]).sum())))
        for group,mask in [('TP',y[:,j]&pred[:,j]),('TN',~y[:,j]&~pred[:,j]),('FP',~y[:,j]&pred[:,j]),('FN',y[:,j]&~pred[:,j])]:
            groups.append(dict(disease=name,group=group,N=int(mask.sum()),A_mean=A[mask].mean(),A_median=np.median(A[mask]),E_mean=E[mask].mean(),E_median=np.median(E[mask])))
    compare('All image-disease decisions',error.ravel(),np.repeat(A,14),np.repeat(E,14))
    result=pd.DataFrame(rows);result.to_csv(OUT/'comparison.csv',index=False,float_format='%.10g');pd.DataFrame(groups).to_csv(OUT/'TP_TN_FP_FN.csv',index=False,float_format='%.10g');pd.DataFrame(performance).to_csv(OUT/'classification.csv',index=False,float_format='%.10g');samples.to_csv(OUT/'samples.csv',index=False,float_format='%.10g')
    fig,axes=plt.subplots(1,2,figsize=(13,6)); colors=['#3876b6','#c64f3d']
    for ax,metric in zip(axes,['A','E']):
        data=result[(result.metric==metric)&(result.disease!='All image-disease decisions')];ax.barh(data.disease,data.error_higher_AUROC,color=colors[metric=='E']);ax.axvline(.5,color='black',linestyle='--');ax.invert_yaxis();ax.set(xlim=(0,1),xlabel='Error-higher AUROC',title=metric)
    fig.suptitle('Frozen CheXzero / NIH official test / 1ch grayscale uniform noise');fig.tight_layout();fig.savefig(OUT/'comparison.png',dpi=180);plt.close(fig)
    digest=hashlib.sha256(WEIGHT.read_bytes()).hexdigest();protocol=dict(checkpoint=str(WEIGHT),checkpoint_sha256=digest,checkpoint_source='https://drive.google.com/file/d/1IEdILq06WgbVMBIz2DSyu8oDSJEGlSvh/view',source='https://github.com/rajpurkarlab/CheXzero',N=len(ids),resolution=int(a['resolution']),encoder='single frozen official CheXzero checkpoint; eval; no fitting',preprocessing='official 320px aspect-preserving LANCZOS resize and zero padding; grayscale repeated RGB; normalize raw pixels using mean 101.48761 and std 83.43944; resize bicubic if checkpoint resolution differs',noise='1000 single-channel U(0,1) images, repeated across model input channels at encoder resolution; multiply 255 then same channel normalization; SeedSequence([0,1101])',geometry='mean of NIH test unit embeddings and mean of noise unit embeddings fixed; A=(1-alpha+beta)/2; no clipping',E='k=20 exact nearest residual directions among current 25596 test images, self excluded',prediction='14 diseases, positive TERM versus no TERM cosine, threshold margin >= 0 (pair-softmax >=0.5); fixed without test-label tuning',prompts=prompts,comparison='correct/error per disease; pooled unit=image-disease decision; AUROC higher means errors receive higher A or E; separate TP/TN/FP/FN summaries included',mean_noise_cosine=float(g),noise_concentration=float(np.linalg.norm(noise.mean(0))))
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8');print(result.to_string(index=False),flush=True)
if __name__=='__main__':main()
