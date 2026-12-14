"""NIH: identical random positive/negative pairs for T2I and I2T."""
from pathlib import Path
import os,sys,json,time
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
from data.embedding_cache import open_array,save_array,write_rows
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
sys.path[:0]=[str(ROOT/'third_party'),str(ROOT/'code/utils')]
import numpy as np,pandas as pd,torch
import torch.nn.functional as F
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from easydict import EasyDict
from threadpoolctl import threadpool_limits
from models.carzero_cross_attention import CrossAttn
CACHE=ROOT/'cache/carzero/nih_crossattn_label_pairs';CACHE.mkdir(parents=True,exist_ok=True)

sys.path.insert(0,str(ROOT/'code'))
from models.carzero import load_model
from data.noise import uniform

@torch.inference_mode()
def extract():
    from CARZero import builder
    torch.set_num_threads(8)
    with np.load(ROOT/'cache/carzero/nih/text.npz') as z:
        texts=z['texts'];disease=z['disease'];polarity=z['polarity']
    with np.load(ROOT/'cache/carzero/nih/all_image.npz') as z:ids=z['ids']
    rng=np.random.default_rng(0)
    bank=np.stack([np.flatnonzero((disease==d)&(polarity==s)) for d in range(15) for s in ['pos','neg']]);assert bank.shape==(30,10)
    from encoders import NIH_CLASSES
    from data import nih
    labels=nih.metadata().loc[ids,'Finding Labels']
    names=NIH_CLASSES+['No Finding'];lookup={name:i for i,name in enumerate(names)}
    entries=[(i,lookup[d.replace('_',' ')]) for i,label in enumerate(labels) for d in label.split('|')]
    image_index,entry_disease=np.asarray(entries,dtype=np.int64).T
    unique_images=len(ids);ids=ids[image_index]
    # Each actual image-label entry has exactly one positive and one negative text.
    slots=entry_disease[:,None]*2+np.arange(2)
    choices=bank[slots,rng.integers(10,size=(len(ids),2))]
    assert np.array_equal(disease[choices[:,0]],entry_disease) and np.array_equal(disease[choices[:,1]],entry_disease)
    assert np.all(polarity[choices[:,0]]=='pos') and np.all(polarity[choices[:,1]]=='neg')
    save_arrays(CACHE/'pairs.npz',ids=ids,image_index=image_index,disease=entry_disease,texts=texts,choices=choices)
    print(f'Unique images {unique_images}; image-label entries {len(ids)}; pairs {choices.size}',flush=True)
    model=load_model();hook=CrossAttn(model);tok=model.process_text(list(texts),'cuda')
    tl,tg,_=model.text_encoder_forward(*(tok[k] for k in ('caption_ids','attention_mask','token_type_ids')))
    paths=nih.paths();assert all(str(i) in paths for i in ids)
    files=[open_array(CACHE / (name + '.npy'),(len(ids) * 2, 768),dtype='float32',resume=False) for name in ['T2I','I2T']]
    start=time.time()
    with ThreadPoolExecutor(8) as pool:
        for j in range(0,len(ids),192):
            x=torch.stack(list(pool.map(model.process_single_img,[paths[str(i)] for i in ids[j:j+192]]))).cuda();il,ig=model.image_encoder_forward(x)
            selected=torch.as_tensor(choices[j:j+len(x)].reshape(-1),device='cuda');owner=torch.arange(len(x),device='cuda').repeat_interleave(2)
            for offset in range(0,len(selected),384):
                ix=selected[offset:offset+384];im=owner[offset:offset+384]
                output=hook.encoded(il[im],ig[im],tl[ix],tg[ix],tok['attention_mask'][ix])
                if j==0 and offset==0:
                    # The paired decoder must agree with the ordinary one-pair fusion call.
                    for direction in range(2):
                        if direction==0:memory=torch.cat((ig[:1,None],il[:1].flatten(2).transpose(1,2)),1);query=tg[ix[:1]];mask=None
                        else:
                            memory=torch.cat((tg[ix[:1],None],tl[ix[:1]].transpose(1,2)),1);query=ig[:1]
                            mask=~torch.cat((torch.ones((1,1),device='cuda',dtype=torch.bool),tok['attention_mask'][ix[:1]].bool()),1)
                        model.fusion_module(memory,query,attention_mask=mask)
                        torch.testing.assert_close(output[direction][:1],F.normalize(hook.output[0],dim=-1),rtol=1e-4,atol=1e-4)
                    print('Verified paired T2I/I2T against original fusion',flush=True)
                for f,v in zip(files,output):write_rows(f,slice(j*2+offset,j*2+offset+len(ix)),v)
            if j%3072==0:print(f'Images {j+len(x)}/{len(ids)}, pairs {(j+len(x))*2}, seconds {time.time()-start:.0f}',flush=True)
    for f in files:f.flush()
    # 1000 grayscale images, each paired with one positive-length and one negative-length random token text.
    chosen=choices[rng.choice(len(ids),1000,replace=False)].reshape(-1)
    token_ids=tok['caption_ids'].cpu().numpy()[chosen].copy();attention=tok['attention_mask'].cpu().numpy()[chosen]
    allowed=np.setdiff1d(np.arange(len(model.tokenizer)),np.asarray(model.tokenizer.all_special_ids))
    body=(attention>0)&~np.isin(token_ids,model.tokenizer.all_special_ids)
    from data.token_cache import uniform_tokens
    token_ids,_=uniform_tokens(token_ids,model.tokenizer.all_special_ids,allowed,attention_mask=attention,rng=rng)
    save_arrays(CACHE/'noise_tokens.npz',tokens=token_ids,attention_mask=attention,choices=chosen,lengths=body.sum(1),compressed=True)
    transform=builder.build_transformation(model.cfg,split='test');noise=[[],[]];rng=np.random.default_rng(0)
    for j in range(0,1000,24):
        pixels=(uniform(rng,(min(24,1000-j),224,224),'nih')[...,0]*255).astype('uint8')
        x=torch.stack([transform(Image.fromarray(model._resize_img(p,model.cfg.data.image.imsize)).convert('RGB')) for p in pixels]).cuda();il,ig=model.image_encoder_forward(x)
        owner=torch.arange(len(x),device='cuda').repeat_interleave(2)
        for offset in range(0,len(owner),384):
            ix=slice(j*2+offset,j*2+min(offset+384,len(owner)));im=owner[offset:offset+384]
            tokens=torch.tensor(token_ids[ix],device='cuda');mask=torch.tensor(attention[ix],device='cuda');types=torch.zeros_like(tokens)
            nl,ng,_=model.text_encoder_forward(tokens,mask,types)
            for bucket,v in zip(noise,hook.encoded(il[im],ig[im],nl,ng,mask)):bucket.append(v.cpu().numpy())
    save_arrays(CACHE/'noise.npz',T2I=np.concatenate(noise[0]),I2T=np.concatenate(noise[1]))
    hook.close()
    (CACHE/'complete.json').write_text(json.dumps(dict(images=unique_images,image_label_entries=len(ids),pairs=len(ids)*2,seed=0,noise_images=1000,noise_pairs=2000,checkpoint='ckpt/CARZero_best_model.ckpt',extraction='last cross-attention output before query addition, FFN, final normalization and MLP')))
    print('Extraction complete',flush=True)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

def references(ax, theta, sub, color):
    ax.axvspan(0, theta, color=color, alpha=.04)
    ax.axvline(0, color='#666', lw=1)
    ax.axvline(theta, color=color, ls='--', lw=1.5)
    for at, label in [(0, rf'$\hat{{\vec b}}_{sub}$'+'\n0.000°'),
                      (theta, rf'$\hat{{\vec r}}_{sub}$'+f'\n{theta:.3f}°')]:
        ax.text(at, 1.025, label, ha='center', transform=ax.get_xaxis_transform(), fontsize=11)


def style(ax):
    ax.grid(axis='y', alpha=.15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))


def figures(data):
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for j, ((angle, length, _, stats), name, sub, color) in enumerate(zip(
            data, ['T2I', 'I2T'], ['{T2I}', '{I2T}'], ['#2767c4', '#d97724'])):
        ax = axes[0, j]
        ax.hist(angle, bins=np.arange(-180, 182, 2), density=True, color=color, alpha=.8, edgecolor='white', lw=.3)
        references(ax, stats['theta'], sub, color)
        ax.set_title(f'{name} · {len(angle):,}개', pad=48, fontsize=16)
        ax.set(xlim=(-10, 130), xlabel='평면 방향각 (°)', ylabel='밀도 (1/°)')
        ax.text(.035, .87, f'평균 {angle.mean():.3f}°\n표준편차 {angle.std():.3f}°', transform=ax.transAxes)
        ax = axes[1, j]
        ax.hist(length, bins=np.linspace(0, 1, 51), density=True, color=color, alpha=.8, edgecolor='white', lw=.3)
        ax.axvline(length.mean(), color=color, ls='--')
        ax.set(xlim=(0, 1), xlabel='잔차크기(평면에서 멀어짐)', ylabel='밀도')
        ax.text(.035, .86, f'평균 {length.mean():.3f}\n표준편차 {length.std():.3f}', transform=ax.transAxes)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        for deg in [30, 45, 60]:
            ax.axvline(np.sin(np.deg2rad(deg)), color='#777', ls=':', lw=.8)
        secondary = ax.secondary_xaxis('top')
        secondary.set_xticks(np.sin(np.deg2rad([30, 45, 60])))
        secondary.set_xticklabels(['0.500\n30°', '0.707\n45°', '0.866\n60°'], fontsize=10)
    for ax in axes.flat:
        style(ax)
    fig.subplots_adjust(left=.075, right=.97, top=.83, bottom=.10, hspace=.52, wspace=.20)
    fig.text(.5, .025, '보조 눈금: 출력과 각자 평면 사이 각도 · 표준편차는 전체 표본 수 기준', ha='center')
    fig.text(.075, .965, 'NIH · CARZero', fontsize=16, weight='bold')
    fig.savefig(OUT/'figure1.png', dpi=170)
    plt.close(fig)

    scatter(data)


def scatter(data):
    plt.rcParams['font.family']='Malgun Gothic'
    plt.rcParams['axes.unicode_minus']=False
    with np.load(CACHE/'pairs.npz') as pairs, np.load(ROOT/'cache/carzero/nih/text.npz') as texts:
        choices=pairs['choices']; polarity=texts['polarity'][choices].reshape(-1)
        no_finding=np.repeat(pairs['disease']==14,2)
        assert choices.shape[1]==2
        assert np.all(polarity[::2]=='pos') and np.all(polarity[1::2]=='neg')
        assert np.array_equal(texts['disease'][choices],np.repeat(pairs['disease'][:,None],2,axis=1))
        print(f"Images {len(np.unique(pairs['ids'])):,}; image-label pairs {len(choices):,}; positive {sum(polarity=='pos'):,}; negative {sum(polarity=='neg'):,}",flush=True)
    fig,axes=plt.subplots(2,2,figsize=(15,11),sharey=True)
    for row,((angle,length,frame,stats),name,sub) in enumerate(zip(data,['T2I','I2T'],['{T2I}','{I2T}'])):
        assert len(angle)==len(polarity)
        r,b=frame[:2];g=r@b
        with np.load(CACHE/'noise.npz') as noise: n=noise[name].astype('float64')
        n/=np.linalg.norm(n,axis=1,keepdims=True)
        c=n@r;nb=n@b
        alpha=(c-g*nb)/(1-g*g);beta=(nb-g*c)/(1-g*g)
        noise_length=np.linalg.norm(n-alpha[:,None]*r-beta[:,None]*b,axis=1)
        noise_angle=np.degrees(np.arctan2((c-g*nb)/np.sqrt(1-g*g),nb))
        elevation=np.degrees(np.arcsin(np.clip(length,0,1)))
        noise_elevation=np.degrees(np.arcsin(np.clip(noise_length,0,1)))
        # A shared, signed residual axis for both text polarities; origin stays at zero residual.
        device='cuda' if torch.cuda.is_available() else 'cpu'
        basis=torch.as_tensor(np.stack((r,b)),device=device,dtype=torch.float32)
        inverse=torch.linalg.inv(basis@basis.T)
        u=np.load(CACHE/(name+'.npy'),mmap_mode='r')
        covariance=torch.zeros((768,768),device=device)
        total=torch.zeros(768,device=device)
        for start in range(0,len(u),8192):
            z=torch.tensor(np.array(u[start:start+8192]),device=device)
            z=F.normalize(z,dim=1);v=z-(z@basis.T@inverse)@basis
            covariance+=v.T@v;total+=v.sum(0)
        covariance-=torch.outer(total,total)/len(u)
        eigenvalues,eigenvectors=torch.linalg.eigh(covariance)
        axis=eigenvectors[:,-1];axis=axis-(axis@basis.T@inverse)@basis
        axis=F.normalize(axis,dim=0);axis*=torch.sign(axis[axis.abs().argmax()])
        signed=np.empty(len(u),dtype='float32')
        for start in range(0,len(u),8192):
            z=torch.tensor(np.array(u[start:start+8192]),device=device)
            signed[start:start+len(z)]=(F.normalize(z,dim=1)@axis).cpu().numpy()
        noise_signed=n@axis.cpu().numpy()
        explained=float((eigenvalues[-1]/eigenvalues.clamp_min(0).sum()).cpu())
        limit=max(float(np.abs(signed).max()),float(np.abs(noise_signed).max()))*1.08
        print(f'{name} residual PC1 variance {explained*100:.4f}%, range {signed.min():.4f} to {signed.max():.4f}',flush=True)
        concentration=np.linalg.norm(n.mean(0))
        print(f'{name} noise R={concentration:.4f}, angle mean={noise_angle.mean():.4f}, residual mean={noise_length.mean():.4f}',flush=True)
        for col,(tag,label,color) in enumerate([('pos','긍정 텍스트','#2767c4'),('neg','부정 텍스트','#d97724')]):
            ax=axes[row,col]; mask=polarity==tag
            for selected,shade,caption in [(mask & ~no_finding,color,'14개 질환'),(mask & no_finding,'#159447','No Finding')]:
                ax.scatter(signed[selected],angle[selected],s=2,alpha=.10,c=shade,edgecolors='none',rasterized=True,label=f'{caption} · {selected.sum():,}개')
            ax.plot([0,0],[0,stats['theta']],color='#222',lw=3,zorder=5,clip_on=False)
            ax.scatter([0],[stats['theta']],s=45,marker='D',c='#222',zorder=6,clip_on=False,label='평균 평면점: y축 위')
            ax.scatter(noise_signed,noise_angle,s=9,alpha=.4,c='#b000dd',edgecolors='none',rasterized=True,zorder=4,label=f'실제 노이즈 · {len(n):,}개 · R={concentration:.4f}')
            ax.scatter([0],[0],s=55,marker='x',c='black',linewidths=1.5,zorder=5,clip_on=False,label='노이즈 평균 방향 (0, 0)')
            legend=ax.legend(loc='lower right',fontsize=8,framealpha=.9,markerscale=1.5)
            for handle in legend.legend_handles: handle.set_alpha(1)
            for at,caption in [(0,'노이즈 방향'),(stats['theta'],'데이터 평균 방향')]:
                ax.axhline(at,color='#666',ls='--',lw=1)
                ax.text(.02,at+4,f'{caption} {at:.4f}°',transform=ax.get_yaxis_transform(),fontsize=9)
            ax.set_title(f'{name} · {label} · {mask.sum():,}개 · PC1 {explained*100:.4f}%',pad=14,fontsize=15,color=color)
            ax.set(xlim=(-limit,limit),ylim=(-180,180),xlabel='잔차 공통 방향에 대한 부호 있는 투영값',ylabel='노이즈 방향 → 평면 투영점의 부호 있는 호각 (°)')
            style(ax)
            ax.spines['left'].set_position(('data',0))
            ax.yaxis.set_label_coords(-.10,.5)
            ax.set_xticks(np.linspace(-limit,limit,5))
            ax.set_yticks([-180,-120,-60,0,60,120,180])
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
            ax.tick_params(labelleft=True,labelbottom=True,labelsize=9)
    fig.subplots_adjust(left=.09,right=.98,top=.86,bottom=.13,hspace=.35,wspace=.25)
    fig.text(.075,.965,'NIH · CARZero · 긍정 / 부정 텍스트별 T2I·I2T',fontsize=18,weight='bold')
    fig.text(.075,.925,'동일 영상–라벨마다 무작위 긍정 1개 + 부정 1개 · 각 방향 긍정 : 부정 = 1 : 1',fontsize=12)
    fig.text(.5,.055,'중앙 y축: 노이즈점 → 평면점의 호각 · 좌우: 잔차 PC1 투영 (방향별 긍정·부정 공통, 원점 유지)',ha='center',fontsize=11)
    fig.text(.5,.025,'보라: 같은 실제 노이즈 2,000개를 양쪽 패널에 표시 · 초록: No Finding',ha='center',fontsize=10)
    fig.savefig(OUT/'figure2.png',dpi=170)
    plt.close(fig)


def figure3(data):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    theta = [np.deg2rad(d[3]['theta']) for d in data]
    # Preserve each measured arc exactly; fit four cross-encoder dot products in 3D.
    first = np.array([[1., 0, 0], [np.cos(theta[0]), np.sin(theta[0]), 0]])
    second = np.array([[1., 0, 0], [np.cos(theta[1]), np.sin(theta[1]), 0]])
    target = data[0][2][[1,0]] @ data[1][2][[1,0]].T
    def error(rot):
        return (first @ (second @ Rotation.from_rotvec(rot).as_matrix().T).T-target).ravel()
    fits = [least_squares(error, start) for start in [[.6,.9,.4], [2.,1.,-1.], [-1.,2.,1.]]]
    fit = min(fits, key=lambda f: np.sum(f.fun**2))
    second = second @ Rotation.from_rotvec(fit.x).as_matrix().T
    fig = plt.figure(figsize=(14,10))
    ax = fig.add_axes([.04,.12,.92,.76], projection='3d', computed_zorder=False)
    for pair, angle, color, sub in zip([first,second],theta,['#1464de','#f07812'],['{T2I}','{I2T}']):
        b,r = pair
        e = (r-np.cos(angle)*b)/np.sin(angle)
        corners = np.array([a*b+c*e for a,c in [(-1.2,-1.2),(1.2,-1.2),(1.2,1.2),(-1.2,1.2)]])
        ax.add_collection3d(Poly3DCollection([corners],facecolors=color,edgecolors=color,alpha=.16,linewidths=2,zorder=1))
        for t in [-.6,0,.6]:
            line=np.array([-1.2*b+t*e,1.2*b+t*e]);ax.plot(*line.T,color=color,alpha=.2,lw=.7,zorder=2)
        t=np.linspace(0,2*np.pi,300);circle=np.cos(t)[:,None]*b+np.sin(t)[:,None]*e
        ax.plot(*circle.T,color=color,alpha=.65,lw=1.5,zorder=3)
        t=np.linspace(0,angle,100);arc=np.cos(t)[:,None]*b+np.sin(t)[:,None]*e
        ax.plot(*arc.T,color=color,lw=7,zorder=5)
        for v,label in [(b,'b'),(r,'r')]:
            ax.quiver(0,0,0,*v,color=color,linewidth=2,arrow_length_ratio=.07,zorder=5)
            ax.scatter(*v,color=color,s=45,edgecolors='white',zorder=6)
            ax.text(*(1.15*v),rf'$\hat{{\vec {label}}}_{sub}$',color=color,fontsize=24,zorder=7)
    ax.scatter(0,0,0,color='#444',s=20,zorder=6)
    ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),zlim=(-1.4,1.4))
    ax.set_box_aspect((1,1,1));ax.set_axis_off();ax.view_init(elev=32,azim=45)
    fig.text(.07,.94,'NIH - CARZero Cross-attention',fontsize=25,weight='bold')
    fig.text(.07,.885,'원점을 지나는 두 평면 · 파랑: T2I · 주황: I2T · 굵은 곡선: 단위초구 위 호',fontsize=15)
    fig.text(.5,.075,f"T2I 호 {np.degrees(theta[0]):.3f}°   |   I2T 호 {np.degrees(theta[1]):.3f}°   |   측정 기하의 3차원 근사",ha='center',fontsize=14)
    fig.savefig(OUT/'figure3.png',dpi=170);plt.close(fig)
    return float(np.sqrt(np.mean(fit.fun**2)))


def analyze():
    data=[]; rows=[]
    with np.load(CACHE/'noise.npz') as noise:
        for name in ['T2I','I2T']:
            u=np.load(CACHE/(name+'.npy'),mmap_mode='r');total=np.zeros(768)
            for start in range(0,len(u),8192):
                z=np.asarray(u[start:start+8192],dtype='float64');z/=np.linalg.norm(z,axis=1,keepdims=True);total+=z.sum(0)
            R=np.linalg.norm(total/len(u));r=total/np.linalg.norm(total)
            n=noise[name].astype('float64');n/=np.linalg.norm(n,axis=1,keepdims=True);b=n.mean(0);noise_R=np.linalg.norm(b);b/=noise_R;g=r@b
            values=np.empty((len(u),6));vsum=np.zeros(768);err=0.
            for start in range(0,len(u),8192):
                z=np.asarray(u[start:start+8192],dtype='float64');z/=np.linalg.norm(z,axis=1,keepdims=True)
                c=z@r;nb=z@b;alpha=(c-g*nb)/(1-g*g);beta=(nb-g*c)/(1-g*g);v=z-alpha[:,None]*r-beta[:,None]*b;length=np.linalg.norm(v,axis=1)
                vsum+=v.sum(0);err=max(err,float(np.abs(v@r).max()),float(np.abs(v@b).max()))
                assert np.max(abs(alpha**2+beta**2+2*g*alpha*beta+length**2-1))<1e-10
                values[start:start+len(z)]=np.stack((alpha,beta,c,nb,(1+alpha-beta)/2,length),1)
            assert err<1e-9
            save_array(CACHE/(name+'_coordinates.npy'),values.astype('float32'))
            alpha,beta,c,nb,h,length=values.T
            angle=np.degrees(np.arctan2((c-g*nb)/np.sqrt(1-g*g),nb));m=(r-b)/np.linalg.norm(r-b)
            stats=dict(direction=name,N=len(u),R=R,noise_R=noise_R,gamma=g,theta=np.degrees(np.arccos(g)),phi=np.degrees(np.arccos(np.sqrt((1-g)/2))),L=float(length.mean()),corr=float(np.corrcoef(nb,length)[0,1]),orth_error=err,variance=float(np.mean(length**2)-np.linalg.norm(vsum/len(u))**2),residual_std=float(length.std()),angle_mean=float(angle.mean()),angle_std=float(angle.std()),angle_corr=float(np.corrcoef(angle,length)[0,1]),beta_c_corr=float(np.corrcoef(beta,c)[0,1]),noise_cos_mean=float(nb.mean()))
            rows.append(stats);data.append((angle.copy(),length.copy(),np.array([r,b,m]),stats))
            print(f'{name}: angle {stats["theta"]:.6f}, residual {stats["L"]:.6f}',flush=True)
    figures(data);rmse=figure3(data)
    report(data,rmse)


def report(data,rmse):
    a,b=[d[3] for d in data]
    lines=[r'''# NIH Cross-attention의 평균–노이즈 기하와 3항 분해

## 1. 분석 목적과 조건

같은 영상–텍스트 쌍에서 T2I와 I2T가 만드는 출력의 평균 방향, 노이즈 방향, 평면 밖 잔차를 비교한다. T2I는 텍스트를 query로 한 이미지 가중합이며, I2T는 이미지를 query로 한 텍스트 가중합이다. 두 방향 모두 마지막 cross-attention 가중합을 추출하여 단위벡터로 정규화했다. 추출 위치는 query 잔차 더하기·FFN·최종 정규화·MLP 이전이다.

NIH 전체 영상 112,120장의 실제 라벨별 항목 141,537개에 각각 무작위 긍정 문장 하나와 부정 문장 하나를 대응시켰다. 다중 라벨 영상의 중복을 유지하며 No Finding을 포함한다. 두 방향에 동일한 283,074쌍을 사용한다.

노이즈는 1채널 U(0,1) 영상 1,000장과 각 영상에 대응하는 무작위 token 문장 두 개로 구성된다. 모델 입력에 맞춰 세 채널에 동일하게 복제했다. 텍스트는 선정된 긍정·부정 문장의 본문 토큰 수를 유지하고 특수 토큰을 제외한 어휘에서 무작위로 추출했다. 특수 토큰과 padding은 유지했다. T2I·I2T에 같은 노이즈 2,000쌍을 입력했다.

## 2. 정의와 분해

각 방향의 단위 출력 $\vec u$에서 데이터 평균과 노이즈 평균을 각각 계산한다.

$$
\hat{\vec\mu}=\frac1N\sum\vec u,\quad \hat R=\|\hat{\vec\mu}\|,\quad
\hat{\vec r}=\hat{\vec\mu}/\hat R,\qquad
\hat{\bar{\vec u}}=\frac1K\sum\vec u,\quad
\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.
$$

첫 번째 합은 영상–텍스트 쌍, 두 번째 합은 노이즈 쌍에 대한 합이다. 이후 정의는 T2I와 I2T에 각각 적용한다.

$$
\hat\gamma=\hat{\vec r}^\top\hat{\vec b}=\cos\hat\theta,\qquad
c=\vec u^\top\hat{\vec r},\qquad C=\hat R c.
$$

$$
\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad
\vec v^\top\hat{\vec r}=\vec v^\top\hat{\vec b}=0,
$$

$$
\alpha=\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{1-\hat\gamma^2},\qquad
\beta=\frac{\vec u^\top\hat{\vec b}-\hat\gamma c}{1-\hat\gamma^2}.
$$

## 3. T2I·I2T의 추정량

| 측정량 | T2I | I2T |
|---|---:|---:|''']
    for label,key in [(r'데이터 집중도 $\hat R$','R'),(r'노이즈 집중도 $\Vert\hat{\bar{\vec u}}\Vert$','noise_R'),(r'평균–노이즈 코사인 $\hat\gamma$','gamma'),(r'평균–노이즈 각도 $\hat\theta$ (°)','theta'),('노이즈 방향 코사인의 평균','noise_cos_mean'),(r'평균 잔차 크기 $\hat L(\vec v)$','L'),('잔차 크기의 표준편차','residual_std'),(r'잔차 분산 $\operatorname{tr}(\hat\Sigma)$','variance')]:
        lines.append(f'| {label} | {a[key]:.3f} | {b[key]:.3f} |')
    lines += [f"| 전체 중심화 분산 $1-\\hat R^2$ | {1-a['R']**2:.3f} | {1-b['R']**2:.3f} |",f"| 전체 중심화 분산 중 잔차 비율 | {a['variance']/(1-a['R']**2):.3%} | {b['variance']/(1-b['R']**2):.3%} |",r'''
표준편차는 전체 표본 수를 분모로 계산했다. T2I의 노이즈 출력은 0.997의 집중도로 모이며 평균–노이즈 각도는 92.776°다. 데이터 평균과 노이즈 방향은 거의 직교하고, 두 방향의 내적은 음수다. I2T는 노이즈 집중도 0.956, 평균–노이즈 각도 52.434°로, 데이터 평균과 노이즈 방향 사이에 더 큰 양의 정렬을 보인다.

평균 방향을 추정한 표본과 잔차를 집계한 표본이 같아 평균 잔차는 0이다. 따라서 전체 중심화 분산은

$$
1-\hat R^2=\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2]
+\operatorname{tr}(\hat\Sigma)
$$

로 분리된다. T2I의 평균 잔차 크기는 0.723, I2T는 0.618이다. 각자의 평면을 기준으로 T2I 출력이 더 큰 잔차를 갖는다. 각 방향의 전체 변동 중 잔차가 차지하는 비중은 표의 분산 비율로 읽는다.

## 4. 분포와 노이즈–잔차 관계

그림 1은 2×2 히스토그램, 그림 2는 1×2 산점도다. 가로축의 평면 방향각은

$$
\operatorname{atan2}\!\left(\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right)
$$

를 도 단위로 계산하고, 그림의 표시 범위는 기존 NIH와 동일한 −10°~130°로 맞췄다. 평면 방향각의 평균·표준편차·상관은 전체 표본의 −180°~180° 수치로 계산했으며, −180°와 180°의 경계에서 값이 이어지는 각도의 특성을 함께 고려한다. 노이즈 방향이 0°, 평균 방향이 세로 점선이다. 산점도의 세로축은 $\|\vec v\|$이며 보조 눈금은 출력과 평면 사이 각도다.

![그림 1. T2I·I2T의 평면 방향각과 잔차 크기 분포](/D:/Oblique/code/analysis/NIH_CrossAttn/figure1.png)

![그림 2. T2I·I2T의 평면 방향각과 잔차 크기 관계](/D:/Oblique/code/analysis/NIH_CrossAttn/figure2.png)

| Pearson 상관 | T2I | I2T |
|---|---:|---:|''']
    for label,key in [('평면 방향각과 잔차 크기','angle_corr'),('노이즈 방향 코사인과 잔차 크기','corr'),(r'$\beta$와 $c$','beta_c_corr')]:lines.append(f'| {label} | {a[key]:.3f} | {b[key]:.3f} |')
    lines += [r'''
T2I의 노이즈 코사인–잔차 상관은 −0.021로 선형 관계가 약하다. I2T에서는 −0.425로, 노이즈 방향 코사인이 큰 쌍일수록 잔차가 작은 경향이 관측된다. 같은 입력 쌍에서도 query와 가중합 대상에 따라 출력의 배치가 달라진다.

두 좌표와 잔차의 관계는 다음 항등식으로 정리된다.

$$
\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta,\qquad
\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2.
$$

T2I에서는 $\hat\gamma<0$, I2T에서는 $\hat\gamma>0$이므로 평균 방향 정렬 $c$가 노이즈 코사인에 기여하는 부호부터 다르다. 실제 상관은 $c$와 $\beta$의 결합 분포까지 반영한다. 위 결과는 원래 영상–텍스트 쌍 사이의 관계를 요약하며, 노이즈 강도에 따른 개별 쌍의 이동은 별도의 측정 대상이다.

## 5. 두 방향의 평면과 노이즈 성분

![그림 3. T2I·I2T의 평균–노이즈 평면과 단위초구 위 호](/D:/Oblique/code/analysis/NIH_CrossAttn/figure3.png)

그림 3은 한 3차원 좌표계에 두 평면과 호를 함께 표시한다. 각 방향 내부의 평균–노이즈 각도를 보존하고 두 방향 사이 네 내적의 오차를 최소화한 근사다. 다음 표는 원래 768차원에서 계산한 값이다.

| 방향 쌍 (T2I, I2T) | 각도 (°) |
|---|---:|''']
    cross=np.degrees(np.arccos(np.clip(data[0][2][:2]@data[1][2][:2].T,-1,1)))
    for i,x in enumerate(['평균','노이즈']):
        for j,y in enumerate(['평균','노이즈']):lines.append(f'| {x}–{y} | {cross[i,j]:.3f} |')
    lines += [f'\n그림의 방향 간 코사인 근사 RMSE는 {rmse:.3f}이다.',r'''
평균 방향을 제거한 뒤에도 노이즈 방향 성분은 다음과 같이 남는다.

$$
\vec u-c\hat{\vec r}=\beta(\hat{\vec b}-\hat\gamma\hat{\vec r})+\vec v,
\qquad \|\hat{\vec b}-\hat\gamma\hat{\vec r}\|=\sin\hat\theta.
$$
''',f"T2I의 $\\sin\\hat\\theta$는 {np.sin(np.deg2rad(a['theta'])):.3f}, I2T는 {np.sin(np.deg2rad(b['theta'])):.3f}이다. 평균 방향 제거 후 남는 노이즈 방향 성분의 크기는 각각 $|\\beta|\\sin\\hat\\theta$다. 3항 분해는 이 성분과 평면 밖 잔차를 구분한다.",r'''
현재 결과에서 T2I는 노이즈 방향과 데이터 평균이 거의 직교하면서 큰 잔차를 갖고, I2T는 두 방향이 더 가깝고 노이즈 코사인과 잔차 사이에 음의 상관을 보인다. 이 기하는 cross-attention 가중합에 해당한다. 최종 판단과 uncertainty의 연결은 이후 연산을 거친 실제 후보 점수와 함께 평가한다.
''']
    ar.write(OUT, 'decomposition', '\n'.join(lines))


if __name__=='__main__':
    threadpool_limits(8)
    if not (CACHE/'complete.json').exists():extract()
    analyze()







def residual_elbow():
    torch.set_num_threads(8)
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(14,5.5))
    with np.load(OUT/'train_weight9/weights9_CrossAttn/model.npz') as model:
        for i,(name,color) in enumerate(zip(['T2I','I2T'],['#2767c4','#d97724'])):
            device='cuda' if torch.cuda.is_available() else 'cpu'
            basis=torch.as_tensor(np.stack((model['previous_mean'][i],model['previous_noise'][i])),device=device,dtype=torch.float32)
            inverse=torch.linalg.inv(basis@basis.T)
            u=np.load(CACHE/(name+'.npy'),mmap_mode='r')
            covariance=torch.zeros((768,768),device=device);total=torch.zeros(768,device=device)
            for start in range(0,len(u),8192):
                z=F.normalize(torch.tensor(np.array(u[start:start+8192]),device=device),dim=1)
                v=z-(z@basis.T@inverse)@basis
                covariance+=v.T@v;total+=v.sum(0)
            covariance-=torch.outer(total,total)/len(u)
            values=torch.linalg.eigvalsh(covariance).clamp_min(0).flip(0)
            ratio=(values/values.sum()).cpu().numpy()*100;cumulative=np.cumsum(ratio,dtype='float64');rank=np.arange(1,769)
            axes[0].plot(rank[:30],ratio[:30],'-o',ms=3,color=color,label=name)
            axes[1].plot(rank,cumulative,color=color,lw=2,label=name)
            axes[0].annotate(f'{name} PC1 {ratio[0]:.4f}%',(1,ratio[0]),xytext=(4,ratio[0]+2),color=color)
            thresholds=[int(np.searchsorted(cumulative,t)+1) for t in [90,95,99]]
            axes[1].text(.98,.30-i*.15,f'{name}: 90% → {thresholds[0]}개 / 95% → {thresholds[1]}개 / 99% → {thresholds[2]}개',transform=axes[1].transAxes,ha='right',color=color,fontsize=10)
            print(name,'PC1-10',*[f'{r:.4f}' for r in ratio[:10]],'cumulative PC2',f'{cumulative[1]:.4f}','90/95/99',thresholds,flush=True)
    axes[0].set(title='Elbow plot · 상위 30개 성분',xlabel='주성분 순서',ylabel='성분별 설명분산 (%)',xlim=(.5,30.5),ylim=(0,65))
    axes[1].set(title='누적 설명분산 · 전체 성분',xlabel='주성분 개수 (로그 눈금)',ylabel='누적 설명분산 (%)',xscale='log',xlim=(1,768),ylim=(0,102))
    axes[1].set_xticks([1,2,5,10,20,50,100,200,500,768]);axes[1].set_xticklabels(['1','2','5','10','20','50','100','200','500','768'])
    for at in [90,95,99]:axes[1].axhline(at,color='#888',lw=.7,ls=':')
    for ax in axes:
        ax.grid(alpha=.2);ax.legend(loc='lower left' if ax is axes[1] else 'upper right');ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    fig.suptitle('T2I · I2T 잔차 PCA',fontsize=18,weight='bold')
    fig.text(.5,.025,'각 출력별 긍정·부정 283,074개 통합 · No Finding 포함 · 노이즈 제외 · 잔차 평균을 뺀 공분산',ha='center',fontsize=10)
    fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(OUT/'residual_pca_elbow.png',dpi=180);plt.close(fig)


def residual_tsne():
    from sklearn.manifold import TSNE
    from encoders import NIH_CLASSES
    torch.set_num_threads(8)
    rng=np.random.default_rng(0)
    with np.load(CACHE/'pairs.npz') as pairs:
        disease=pairs['disease'];selected=np.concatenate([rng.choice(np.flatnonzero(disease==i),min(500,int((disease==i).sum())),replace=False) for i in range(15)])
    rows=(selected[:,None]*2+np.arange(2)).reshape(-1);labels=np.repeat(disease[selected],2);polarity=np.tile([0,1],len(selected))
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(15,13))
    colors=list(plt.get_cmap('tab20').colors[:14])+['#159447'];names=NIH_CLASSES+['No Finding']
    result={}
    with np.load(OUT/'train_weight9/weights9_CrossAttn/model.npz') as model:
        for i,name in enumerate(['T2I','I2T']):
            device='cuda' if torch.cuda.is_available() else 'cpu'
            basis=torch.as_tensor(np.stack((model['previous_mean'][i],model['previous_noise'][i])),device=device,dtype=torch.float32)
            z=F.normalize(torch.tensor(np.load(CACHE/(name+'.npy'),mmap_mode='r')[rows],device=device),dim=1)
            v=z-(z@basis.T@torch.linalg.inv(basis@basis.T))@basis;v-=v.mean(0)
            values,vectors=torch.linalg.eigh(v.T@v);features=(v@vectors[:,-50:]).cpu().numpy()
            print(name,'samples',len(rows),'PCA50 variance',f'{float(values[-50:].sum()/values.clamp_min(0).sum())*100:.4f}',flush=True)
            with threadpool_limits(8):
                embedding=TSNE(n_components=2,perplexity=30,init='pca',learning_rate='auto',random_state=0,n_jobs=8,verbose=1).fit_transform(features)
            result[name]=embedding
            for j,tag in enumerate(['긍정 텍스트','부정 텍스트']):
                ax=axes[i,j]
                for k in range(15):
                    mask=(labels==k)&(polarity==j)
                    ax.scatter(*embedding[mask].T,s=4,alpha=.5,color=colors[k],edgecolors='none',rasterized=True,label=f'{names[k]} ({mask.sum():,})')
                ax.set_title(f'{name} · {tag} · {len(selected):,}개',fontsize=15)
                ax.set(xlabel='t-SNE 1',ylabel='t-SNE 2',xlim=(embedding[:,0].min()-3,embedding[:,0].max()+3),ylim=(embedding[:,1].min()-3,embedding[:,1].max()+3))
                ax.xaxis.set_major_formatter(FormatStrFormatter('%.4f'));ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
            print(name,'KL',f'{embedding.shape}',flush=True)
    handles,legend=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=5,fontsize=9,markerscale=3,frameon=False,bbox_to_anchor=(.5,.025))
    fig.suptitle('질환별 잔차 t-SNE · T2I / I2T × 긍정 / 부정',fontsize=18,weight='bold',y=.98)
    fig.text(.5,.94,'질환당 최대 500쌍 · 동일 쌍의 긍정·부정 포함 · 출력별 공동 t-SNE 후 분리 표시',ha='center',fontsize=11)
    fig.text(.5,.015,'평균–노이즈 평면 제거 → PCA 50차원 → t-SNE · perplexity 30 · seed 0 · T2I와 I2T는 별도 좌표계',ha='center',fontsize=10)
    fig.subplots_adjust(left=.08,right=.97,top=.90,bottom=.16,wspace=.20,hspace=.23)
    fig.savefig(OUT/'residual_tsne_disease.png',dpi=180);plt.close(fig)
