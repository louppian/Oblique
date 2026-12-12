from pathlib import Path
import numpy as np,pandas as pd,torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[4];OUT=Path(__file__).parent
import sys
sys.path.insert(0,str(ROOT/'code/utils'))
from image_noise_cache import clip_noise
threadpool_limits(8);torch.set_num_threads(8)
conditions=[("CIFAR-10 · CLIP L/14","cifar10_vitl14","vit-l-14"),("CIFAR-100 · CLIP B/16","cifar100_vitb16","vit-b-16"),("COCO · CLIP L/14","coco_val_vitl14_224","vit-l-14"),("COCO · SigLIP B/16","coco_val_siglip_vitb16","vit-b-16-siglip"),("A-OKVQA · CLIP B/16","aokvqa_vitb16","vit-b-16"),("A-OKVQA · SigLIP B/16","aokvqa_siglip_vitb16","vit-b-16-siglip"),("NIH · CLIP L/14","nih_test_vitl14_224","vit-l-14")]
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
rows=[];plots=[]
for name,cache,model in conditions:
    a=np.load(ROOT/"cache/clip"/cache/"embeddings.npz");x=unit(a["images"].astype(float));t=unit(a["texts"].astype(float));noise=unit(clip_noise(model,"nih" if "nih" in cache else "natural").astype(float))
    r=unit(x.mean(0));b=unit(noise.mean(0));g=r@b;e=unit(r-g*b);m=unit(r-b)
    xb=x@b;xe=x@e;v=x-xb[:,None]*b-xe[:,None]*e;length=np.linalg.norm(v,axis=1);z=x@m;h=(1+(x@r-xb)/(1-g))/2
    record=dict(condition=name,group="all",N=len(x),m_mean=z.mean(),m_std=z.std(),h_mean=h.mean(),h_std=h.std(),residual_mean=length.mean(),plane_energy=np.mean(xb**2+xe**2),residual_energy=np.mean(length**2))
    if cache.startswith("nih"):
        rows.append(record);plots.append((name,h,length,None,None));continue
    if t.ndim==3:
        scores=np.einsum("nd,nkd->nk",x,t);good=a["labels"];correct=scores.argmax(1)==good;wrong=scores.copy();wrong[np.arange(len(x)),good]=-np.inf;bad=wrong.argmax(1);tp=t[np.arange(len(x)),good];tn=t[np.arange(len(x)),bad]
    else:
        with torch.inference_mode():scores=(torch.as_tensor(x,dtype=torch.float32,device="cuda")@torch.as_tensor(t.T,dtype=torch.float32,device="cuda")).cpu().numpy()
        if "caption_image" in a:
            correct=a["caption_image"][scores.argmax(1)]==np.arange(len(x));valid=a["caption_image"][None,:]==np.arange(len(x))[:,None];good=np.where(valid,scores,-np.inf).argmax(1);scores[valid]=-np.inf;bad=scores.argmax(1)
        else:
            good=a["labels"];correct=scores.argmax(1)==good;scores[np.arange(len(x)),good]=-np.inf;bad=scores.argmax(1)
        tp=t[good];tn=t[bad]
        del scores
    delta=tp-tn;plane=xb*(delta@b)+xe*(delta@e);res=np.einsum("nd,nd->n",v,delta);margin=np.einsum("nd,nd->n",x,delta);assert np.max(abs(plane+res-margin))<1e-10
    vp=tp-(tp@b)[:,None]*b-(tp@e)[:,None]*e;vn=tn-(tn@b)[:,None]*b-(tn@e)[:,None]*e
    qdelta=np.einsum("nd,nd->n",unit(v),unit(vp)-unit(vn))
    def add(mask,base):
        rows.append(dict(base,N=int(mask.sum()),m_mean=z[mask].mean(),m_std=z[mask].std(),h_mean=h[mask].mean(),h_std=h[mask].std(),residual_mean=length[mask].mean(),plane_energy=np.mean((xb**2+xe**2)[mask]),residual_energy=np.mean(length[mask]**2),accuracy=correct[mask].mean(),margin=margin[mask].mean(),plane_margin=plane[mask].mean(),residual_margin=res[mask].mean(),residual_direction_margin=qdelta[mask].mean()))
    add(np.ones(len(x),bool),record)
    for flag in [True,False]:add(correct==flag,dict(condition=name,group="correct" if flag else "error"))
    bins=np.array_split(np.argsort(z),5)
    for k,indices in enumerate(bins):
        mask=np.zeros(len(x),bool);mask[indices]=True;add(mask,dict(condition=name,group=f"m_Q{k+1}"))
        for flag in [True,False]:
            selected=mask & (correct==flag)
            if selected.any():add(selected,dict(condition=name,group=f"m_Q{k+1}_"+("correct" if flag else "error")))
    plots.append((name,h,length,correct,bins));print(name,float(correct.mean()),flush=True)
pd.DataFrame(rows).to_csv(OUT/"plane_residual.csv",index=False,float_format="%.4f")
plt.rcParams.update({"font.family":"Malgun Gothic","axes.unicode_minus":False,"font.size":10})
fig,axes=plt.subplots(2,4,figsize=(19,10),sharex=True,sharey=True)
for ax,(name,z,length,correct,bins) in zip(axes.flat,plots):
    ax.hexbin(z,length,gridsize=55,mincnt=1,bins="log",cmap="Blues",extent=(0,1.4,0,1))
    if bins is not None:
        for idx in bins:
            ax.scatter(z[idx].mean(),length[idx].mean(),c="darkorange",s=24)
        ax.text(.03,.97,"座標" if False else "좌표 하위→상위 5분위 정확도\n"+" / ".join(f"{correct[idx].mean()*100:.4f}" for idx in bins)+" %",transform=ax.transAxes,va="top",fontsize=8)
    ax.scatter([0,1],[0,0],c=["gray","red"],marker="|",s=100,clip_on=False)
    ax.set_title(name);ax.set_xlabel("노이즈→평균 평면 좌표 h (노이즈 0, 평균 1)");ax.set_ylabel("평균–노이즈 평면 밖 잔차 크기");ax.set_xlim(0,1.4);ax.set_ylim(0,1);ax.xaxis.set_major_formatter(FormatStrFormatter("%.4f"));ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
axes.flat[-1].axis("off");axes.flat[-1].text(.05,.85,"파랑: 전체 영상의 평면 좌표–잔차 분포\n주황: 평면 좌표 5분위별 평균 위치와 정확도\n\n각 조건의 이미지 평균–노이즈 평면 사용\nNIH: 기하만 표시\nCOCO: 해당 영상 캡션 검색 1위\nA-OKVQA: 원래 보기 4개 중 정답\nCIFAR: 클래스 선택\n\n좌표의 절대값은 모델·참조 집합에 의존",transform=axes.flat[-1].transAxes,va="top",fontsize=12)
fig.suptitle("평균–노이즈 평면 위치와 잔차를 함께 읽기",fontsize=20);fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(OUT/"plane_residual.png",dpi=180);plt.close(fig)
