from pathlib import Path
import sys,json
import numpy as np
import torch,open_clip
from PIL import Image
from torch.utils.data import Dataset,DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
ROOT=Path(__file__).resolve().parents[4]
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
from data.embedding_cache import collect,get_arrays
from data.cache import save_arrays
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code/utils'))
from three_term_decomposition import analyze,unit
from image_noise_cache import clip_noise
from modality_gap_reproduction import markdown_table
import pandas as pd

class NIHImages(Dataset):
    def __init__(self,paths,transform):self.paths,self.transform=paths,transform
    def __len__(self):return len(self.paths)
    def __getitem__(self,i):
        with Image.open(self.paths[i]) as image:return self.transform(image.convert('RGB'))

def coordinates(x,r,b):
    gamma=r@b;c=x@r;n=x@b
    alpha=(c-gamma*n)/(1-gamma**2);beta=(n-gamma*c)/(1-gamma**2)
    residual=x-alpha[:,None]*r-beta[:,None]*b
    assert max(abs(residual@r).max(),abs(residual@b).max())<1e-10
    return np.degrees(np.arctan2((c-gamma*n)/np.sqrt(1-gamma**2),n)),np.linalg.norm(residual,axis=1)

def main():
    from threadpoolctl import threadpool_limits
    threadpool_limits(8);torch.set_num_threads(8)
    cache=ROOT/'cache/clip/nih_test_vitl14_224';cache.mkdir(parents=True,exist_ok=True)
    from data import nih
    ids=nih.ids().tolist();assert len(ids)==25596 and len(set(ids))==25596
    def build_embeddings():
        lookup=nih.paths();paths=[lookup[n] for n in ids]
        from models.clip import load
        model,transform,_=load('ViT-L-14')
        model.eval().requires_grad_(False);images=[]
        with torch.inference_mode(),torch.autocast('cuda'):
            for j,batch in enumerate(DataLoader(NIHImages(paths,transform),batch_size=64,num_workers=6,pin_memory=True)):
                images.append(model.encode_image(batch.cuda(non_blocking=True),normalize=True).float().cpu().numpy())
                if j%50==49:print('NIH images',sum(len(x) for x in images),'/',len(ids),flush=True)
        arrays=dict(images=np.concatenate(images), image_ids=ids)
        del model;torch.cuda.empty_cache()
        return arrays
    get_arrays(cache / 'embeddings.npz',build_embeddings)
    source=[('CIFAR-10','cifar10_vitl14','#2767c4'),('COCO','coco_val_vitl14_224','#d97724'),('NIH','nih_test_vitl14_224','#b32955')]
    noises=[clip_noise('ViT-L-14',name.lower()) for name,_,_ in source]
    images=[unit(np.load(ROOT/'cache/clip'/p/'embeddings.npz')['images']) for _,p,_ in source]
    results=[analyze(x,n) for x,n in zip(images,noises)];r,b=results[1][2][:2]
    shared=[coordinates(x,r,b) for x in images]
    rows=[]
    for (name,_,_),x,d,(angle,length) in zip(source,images,results,shared):
        s=d[3];rows.append(dict(dataset=name,N=len(x),mean_concentration=s['R'],noise_concentration=s['noise_R'],mean_noise_angle=s['theta'],mean_noise_cos=s['noise_cos'][0],alpha_std=s['alpha'][1],beta_std=s['beta'][1],residual_mean=s['residual'][0],residual_std=s['residual'][1],residual_variance=s['variance'],own_angle_std=s['angle'][1],coco_plane_angle_mean=float(angle.mean()),coco_plane_residual_mean=float(length.mean())))
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'metrics.csv',index=False,float_format='%.4f')
    plt.rcParams['font.family']='Malgun Gothic';plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,3,figsize=(15,8),constrained_layout=True)
    for j,((name,_,color),d) in enumerate(zip(source,results)):
        for ax,z,label in [(axes[0,j],d[0],'노이즈에서 멀어짐 (°)'),(axes[1,j],d[1],'잔차 크기')]:
            ax.hist(z,bins=60,density=True,color=color,alpha=.8);ax.set(xlabel=label,ylabel='밀도');ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'));ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
        axes[0,j].set_title(f'{name} · {len(d[0]):,}');axes[0,j].set_xlim(0,100);axes[1,j].set_xlim(0,1)
    fig.suptitle('동일 OpenAI CLIP ViT-L/14 224px · 각 데이터의 평균–노이즈 평면');fig.savefig(OUT/'figure1.png',dpi=170);plt.close(fig)
    for number,values,title in [(2,[(d[0],d[1]) for d in results],'각 데이터의 평균–노이즈 평면'),(3,shared,'공통 COCO 평균–노이즈 평면')]:
        fig,axes=plt.subplots(1,3,figsize=(15,5),sharex=True,sharey=True,constrained_layout=True)
        for ax,(name,_,color),(angle,length),d in zip(axes,source,values,results):
            ax.scatter(angle,length,s=2,alpha=.15,color=color,rasterized=True,edgecolors='none');ax.axvline(0,color='gray');ax.axvline(d[3]['theta'] if number==2 else results[1][3]['theta'],ls='--',color='black')
            ax.set(xlim=(-10,130),ylim=(0,1),xlabel='노이즈에서 멀어짐 (°)',ylabel='잔차 크기',title=f'{name} · {len(angle):,}');ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'));ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'));ax.tick_params(labelleft=True)
        fig.suptitle('동일 CLIP ViT-L/14 224px · '+title);fig.savefig(OUT/f'figure{number}.png',dpi=170);plt.close(fig)
    relationships=[]
    for i in range(3):
        for j in range(i+1,3):
            relationships.append(dict(pair=source[i][0]+' / '+source[j][0],mean_direction_angle=float(np.degrees(np.arccos(np.clip(results[i][2][0]@results[j][2][0],-1,1))))))
    report='# NIH와 자연영상: 동일 CLIP 비교\n\nOpenAI CLIP ViT-L/14, 224px, 동일 체크포인트·전처리·정규화. NIH 공식 test 25,596장, CIFAR-10 test 10,000장, COCO val2017 5,000장을 사용했다. NIH 회색조 영상을 RGB 세 채널로 변환한 뒤 동일 전처리를 적용했다. 이미지 노이즈 기준은 같은 모델의 균등 픽셀 노이즈 1,000개를 공유한다.\n\n'+markdown_table(frame)+'\n\n## 데이터 평균 방향 사이 각도\n\n'+markdown_table(pd.DataFrame(relationships))+'\n\n## 그림 1: 분포\n\n![분포](figure1.png)\n\n## 그림 2: 각 데이터의 평면\n\n![개별 평면](figure2.png)\n\n## 그림 3: 공통 COCO 평면\n\n![공통 평면](figure3.png)\n\n점선은 그림 2에서 각 데이터의 평균 방향, 그림 3에서 COCO 평균 방향이다. 공통 평면의 잔차는 데이터 자체의 퍼짐과 COCO 평면에서 벗어난 평균 방향을 함께 반영한다. 이 비교는 NIH 흉부 X-ray와 두 자연영상 데이터셋 사이의 관측이며, 의료영상 전체로 일반화할 때는 다른 영상 종류의 확인이 필요하다.\n'
    ar.write(OUT, 'decomposition', report)
    (cache/'metadata.json').write_text(json.dumps(dict(model='OpenAI ViT-L-14',resolution=224,split='official NIH test',images=len(ids),checkpoint_sha256='b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836'),indent=2),encoding='utf-8')
    print(frame.to_string(index=False,float_format=lambda x:f'{x:.4f}'),flush=True)
    print(relationships,flush=True)

if __name__=='__main__':main()
