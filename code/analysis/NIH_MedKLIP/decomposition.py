# -*- coding: utf-8 -*-
"""CARZero's exact NIH image/text pairs, MedKLIP native T2I embedding geometry."""
from pathlib import Path
import os,sys,json,time,shutil,hashlib
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from concurrent.futures import ThreadPoolExecutor
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
from data.embedding_cache import open_array,save_array,write_rows
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/utils')]
from models.medklip import load_model
from data.token_cache import uniform_tokens
from data.noise import uniform
from models.medklip_cross_attention import CrossAttn
import three_term_decomposition as shared
SOURCE=ROOT/'cache/carzero/nih_crossattn_label_pairs'
CACHE=ROOT/'cache/medklip/nih_crossattn_label_pairs'

@torch.inference_mode()
def extract():
    CACHE.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    shutil.copyfile(SOURCE/'pairs.npz',CACHE/'pairs.npz')
    p=np.load(CACHE/'pairs.npz');indices=p['image_index'];choices=p['choices'];texts=p['texts']
    assert np.all(np.diff(indices)>=0) and choices.shape==(141537,2)
    unique,first=np.unique(indices,return_index=True);ids=p['ids'][first];assert len(ids)==112120 and np.array_equal(unique,np.arange(len(unique)))
    source=np.load(SOURCE/'pairs.npz')
    for k in p.files:assert np.array_equal(p[k],source[k])
    model,_=load_model();hook=CrossAttn(model)
    def reject_classifier(*args):raise AssertionError('Classifier called in embedding-only extraction')
    model.classifier.register_forward_pre_hook(reject_classifier)
    tok=model.tokenizer(list(texts),padding='max_length',truncation=True,max_length=64,return_tensors='pt').to('cuda')
    query=hook.text(tok);save_arrays(CACHE/'text_tokens.npz',**{k:v.cpu().numpy() for k,v in tok.items()})
    transform=transforms.Compose([transforms.Resize([224,224]),transforms.ToTensor(),transforms.Normalize((.485,.456,.406),(.229,.224,.225))])
    def read(path):
        with Image.open(path) as im:return transform(im.convert('RGB'))
    from data import nih
    paths=nih.paths()
    assert all(i in paths for i in ids)
    output=open_array(CACHE / 'T2I.npy',(len(choices) * 2, 256),dtype='float32',resume=('r+' if (CACHE / 'T2I.npy').exists() else 'w+')=='r+')
    progress=CACHE/'progress.json';start=json.loads(progress.read_text())['completed_images'] if progress.exists() else 0
    checked=None;began=time.time()
    with ThreadPoolExecutor(32) as pool:
        for j in range(start,len(ids),128):
            images=torch.stack(list(pool.map(read,[paths[i] for i in ids[j:j+128]]))).cuda()
            patches=model.image_encoder(images);lo=first[j];hi=first[j+len(images)] if j+len(images)<len(ids) else len(choices)
            owner=torch.as_tensor(np.repeat(indices[lo:hi]-unique[j],2),device='cuda');selected=torch.as_tensor(choices[lo:hi].ravel(),device='cuda')
            value=hook.encoded(patches[owner],query[selected])
            if checked is None:
                direct=hook.encoded(patches[owner[:1]],query[selected[:1]])
                checked=float((value[:1]-direct).abs().max().cpu());torch.testing.assert_close(value[:1],direct,atol=2e-5,rtol=2e-4)
            write_rows(output,slice(lo*2,hi*2),value)
            if (j-start)%2048==0 or j+len(images)==len(ids):
                output.flush();progress.write_text(json.dumps(dict(completed_images=j+len(images),completed_outputs=int(hi*2))))
                print(f'{j+len(images)}/{len(ids)} images; {hi*2}/{len(output)} T2I outputs; {time.time()-began:.0f}s',flush=True)
    # Same selected noise text identities and image pixels; random tokens use MedKLIP's vocabulary.
    noise_choices=np.load(SOURCE/'noise_tokens.npz')['choices'];nt={k:v[torch.as_tensor(noise_choices,device='cuda')].clone() for k,v in tok.items()}
    tokens=nt['input_ids'].cpu().numpy();mask=nt['attention_mask'].cpu().numpy();allowed=np.setdiff1d(np.arange(len(model.tokenizer)),model.tokenizer.all_special_ids)
    body=(mask>0)&~np.isin(tokens,model.tokenizer.all_special_ids);tokens,_=uniform_tokens(tokens,model.tokenizer.all_special_ids,allowed,attention_mask=mask)
    nt['input_ids']=torch.as_tensor(tokens,device='cuda');save_arrays(CACHE/'noise_tokens.npz',tokens=tokens,attention_mask=mask,choices=noise_choices,lengths=body.sum(1))
    nq=torch.cat([hook.text({k:v[j:j+128] for k,v in nt.items()}) for j in range(0,len(tokens),128)])
    rng=np.random.default_rng(0);noise=[]
    with ThreadPoolExecutor(32) as pool:
        for j in range(0,1000,64):
            pixels=(uniform(rng,(min(64,1000-j),224,224),'nih')[...,0]*255).astype('uint8')
            images=torch.stack(list(pool.map(lambda p:transform(Image.fromarray(p).convert('RGB')),pixels))).cuda()
            patches=model.image_encoder(images).repeat_interleave(2,dim=0)
            noise.append(hook.encoded(patches,nq[j*2:(j+len(images))*2]).cpu().numpy())
    noise=np.concatenate(noise);save_arrays(CACHE/'noise.npz',T2I=noise);hook.close()
    norm_error=0.
    for values in [noise,*[output[j:j+8192] for j in range(0,len(output),8192)]]:
        assert np.isfinite(values).all()
        norm_error=max(norm_error,float(abs(np.linalg.norm(values,axis=1)-1).max()))
    assert norm_error<1e-5
    metadata=dict(images=len(ids),image_label_entries=len(choices),pairs=len(output),directions=['T2I'],dimension=256,checkpoint='ckpt/MedKLIP/checkpoint_final.pth',extraction='last multihead_attn output before query addition, FFN, final normalization and classifier',normalization='unit L2 per output',pairs_sha256=hashlib.sha256((CACHE/'pairs.npz').read_bytes()).hexdigest(),source_pairs_sha256=hashlib.sha256((SOURCE/'pairs.npz').read_bytes()).hexdigest(),noise_family='uniform_gray',noise_seed=0,noise_images=1000,noise_pairs=2000,noise_text='same CARZero source sentence choices; MedKLIP token-length-preserving random vocabulary tokens; seed 0',paired_single_max_error=checked,reverse_direction='deferred by user',classifier_used=False)
    metadata['unit_norm_max_error']=norm_error
    (CACHE/'complete.json').write_text(json.dumps(metadata,indent=2));print('T2I extraction complete',flush=True)

def analyze():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    u=np.load(CACHE/'T2I.npy',mmap_mode='r');n=np.load(CACHE/'noise.npz')['T2I']
    data=shared.analyze(u,n);angle,length,frame,stats=data;r,b,m=frame;g=r@b
    z=shared.unit(u);noise=shared.unit(n);c=z@r;nb=z@b;alpha=(c-g*nb)/(1-g*g);beta=(nb-g*c)/(1-g*g)
    save_array(CACHE/'T2I_coordinates.npy',np.stack([alpha,beta,c,nb,(1+alpha-beta)/2,length],1).astype('float32'))
    covariance=np.zeros((256,256));total=np.zeros(256);err=0.
    for j in range(0,len(z),8192):
        v=z[j:j+8192]-alpha[j:j+8192,None]*r-beta[j:j+8192,None]*b;covariance+=v.T@v;total+=v.sum(0)
        err=max(err,float(abs(v@r).max()),float(abs(v@b).max()))
    covariance-=np.outer(total,total)/len(z);values,vectors=np.linalg.eigh(covariance)
    axis=vectors[:,-1];basis=np.stack([r,b]);axis-=axis@basis.T@np.linalg.inv(basis@basis.T)@basis;axis/=np.linalg.norm(axis);axis*=np.sign(axis[np.abs(axis).argmax()])
    signed=z@axis;nsigned=noise@axis;nc=noise@r;nn=noise@b;nangle=np.degrees(np.arctan2((nc-g*nn)/np.sqrt(1-g*g),nn));pc1=float(values[-1]/values.clip(0).sum())
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    axes[0].hist(angle,bins=np.arange(-180,182,2),density=True,color='#2767c4');axes[0].axvline(0,color='#555');axes[0].axvline(stats['theta'],ls='--',color='#d97724');axes[0].set(xlabel='평면 방향각 (°)',ylabel='밀도 (1/°)',title=f"T2I · 평균–노이즈 각도 {stats['theta']:.4f}°")
    axes[1].hist(length,bins=np.linspace(0,1,51),density=True,color='#2767c4');axes[1].axvline(length.mean(),ls='--',color='#d97724');axes[1].set(xlabel='잔차크기(평면에서 멀어짐)',ylabel='밀도',title=f'평균 잔차 {length.mean():.4f}',xlim=(0,1))
    for ax in axes:ax.grid(axis='y',alpha=.15);ax.yaxis.set_major_formatter(FormatStrFormatter('%.4f'))
    fig.suptitle('NIH · MedKLIP · 마지막 T2I attention 단위 출력');fig.tight_layout();fig.savefig(OUT/'figure1.png',dpi=170);plt.close(fig)
    p=np.load(CACHE/'pairs.npz');nofinding=np.repeat(p['disease']==14,2);polarity=np.tile([0,1],len(p['ids']));limit=max(abs(signed).max(),abs(nsigned).max())*1.08
    fig,axes=plt.subplots(1,2,figsize=(15,6),sharey=True)
    for k,(ax,label,color) in enumerate(zip(axes,['긍정 텍스트','부정 텍스트'],['#2767c4','#d97724'])):
        for mask,shade,name in [((polarity==k)&~nofinding,color,'14개 질환'),((polarity==k)&nofinding,'#159447','No Finding')]:ax.scatter(signed[mask],angle[mask],s=2,alpha=.1,c=shade,edgecolors='none',rasterized=True,label=f'{name} · {mask.sum():,}개')
        ax.scatter(nsigned,nangle,s=9,alpha=.4,c='#b000dd',edgecolors='none',label='같은 실제 노이즈 2,000쌍')
        ax.plot([0,0],[0,stats['theta']],color='black',lw=3);ax.scatter([0],[0],marker='x',c='black');ax.scatter([0],[stats['theta']],marker='D',c='black');ax.axhline(0,color='#666',ls='--');ax.axhline(stats['theta'],color='#666',ls='--')
        ax.set(xlim=(-limit,limit),ylim=(-180,180),xlabel='잔차 공통 PC1에 대한 부호 있는 투영값',ylabel='노이즈 방향 → 평면 투영점의 부호 있는 호각 (°)',title=f'T2I · {label} · {len(p["ids"]):,}개')
        ax.legend(loc='lower right',fontsize=8);ax.grid(alpha=.15)
    fig.suptitle(f'NIH · MedKLIP · 동일 영상–라벨·긍정/부정 문장쌍 · PC1 {pc1*100:.4f}%');fig.tight_layout();fig.savefig(OUT/'figure2.png',dpi=170);plt.close(fig)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    theta=np.arccos(g);fig=plt.figure(figsize=(10,8));ax=fig.add_subplot(111,projection='3d');t=np.linspace(0,2*np.pi,300)
    ax.add_collection3d(Poly3DCollection([[(-1.2,-1.2,0),(1.2,-1.2,0),(1.2,1.2,0),(-1.2,1.2,0)]],alpha=.15,facecolor='#2767c4'))
    ax.plot(np.cos(t),np.sin(t),np.zeros_like(t),color='#2767c4');t=np.linspace(0,theta,100);ax.plot(np.cos(t),np.sin(t),np.zeros_like(t),lw=6,color='#2767c4')
    for v,label in [(np.array([1,0,0]),'b_T2I'),(np.array([np.cos(theta),np.sin(theta),0]),'r_T2I')]:ax.quiver(0,0,0,*v,color='#2767c4');ax.text(*(v*1.15),label,fontsize=16)
    ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),zlim=(-1.4,1.4),title=f"MedKLIP T2I · 평균–노이즈 평면 · 호 {stats['theta']:.4f}°");ax.set_box_aspect((1,1,1));ax.set_axis_off();fig.savefig(OUT/'figure3.png',dpi=170);plt.close(fig)
    metadata=json.loads((CACHE/'complete.json').read_text());metadata.update(statistics=stats,residual_pc1_fraction=pc1,orthogonality_max_error=err,outputs=['../README.md','figure1.png','figure2.png','figure3.png'])
    (OUT/'decomposition_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    lines=['# NIH · MedKLIP T2I 임베딩 3항분해','', '## 비교 조건','', '- CARZero의 pairs.npz를 그대로 재사용: NIH 112,120장, 실제 영상–라벨 141,537개, 긍정·부정 출력 총 283,074개. No Finding 포함.','- 각 영상–문장 쌍을 하나의 query로 decoder에 입력. 기존 CARZero와 같은 문장 내용·문형 선택·순서.','- 추출 위치: 마지막 multihead_attn의 출력. query 잔차 더하기·FFN·최종 정규화 이전. 각 출력 L2 단위정규화.','- MedKLIP의 원래 T2I만 추출. 사용자 선택에 따라 I2T와 양방향 내적 비교는 보류.','- 공식 체크포인트의 attention 출력을 사용하며 분류기 logit과 분류기 bias는 분석에서 제외. 평균·노이즈·잔차의 추가 재가중 계수는 (1, 1, 1).','- 노이즈: 기존 CARZero 캐시 메타데이터와 같은 224px 균등 그레이스케일 1,000장, seed 0, uint8 floor. 문장 선택은 원본 noise_tokens.npz 재사용. 토큰은 MedKLIP 어휘에서 본문 길이를 유지해 무작위화.','- 모델별 공식 영상 전처리와 텍스트 인코더를 유지. MedKLIP 256차원, CARZero 768차원.','',r'$$u=\alpha r+\beta b+v,\quad \alpha=\frac{u^Tr-\gamma u^Tb}{1-\gamma^2},\quad\beta=\frac{u^Tb-\gamma u^Tr}{1-\gamma^2},\quad\gamma=r^Tb.$$','', '## 추정량','', '| 항목 | 값 |','|---|---:|']
    for label,value in [('출력 수',stats['N']),('데이터 집중도 R',stats['R']),('노이즈 집중도',stats['noise_R']),('평균–노이즈 코사인',stats['gamma']),('평균–노이즈 각도 (°)',stats['theta']),('노이즈 방향 코사인의 평균',stats['noise_cos'][0]),('평균 잔차크기',stats['residual'][0]),('잔차크기 표준편차',stats['residual'][1]),('평균 alpha',stats['alpha'][0]),('평균 beta',stats['beta'][0]),('평균 h',stats['h'][0]),('잔차 전체 분산',stats['variance']),('전체 중심화 분산',1-stats['R']**2),('전체 중심화 분산 중 잔차 비율',stats['variance']/(1-stats['R']**2)),('잔차 PC1 설명분산',pc1),('직교성 최대 오차',err)]:lines.append(f'| {label} | {value:.8g} |')
    for i,title in [(1,'평면 방향각·잔차크기 분포'),(2,'긍정·부정 문장별 잔차 PC1과 평면 방향각'),(3,'T2I 평균–노이즈 평면')]:lines+=['',f'## 그림 {i}. {title}','',f'![그림 {i}](figure{i}.png)']
    lines+=['','그림 2의 PC1은 긍정·부정을 합쳐 계산하고 같은 부호와 원점을 사용한다. 그림 3은 측정한 한 평면의 각도를 그대로 표시한다. 양방향 내적·선택률 및 두 평면 간 각도는 I2T 비교 보류에 따라 계산 대상에서 제외했다.','',f'재현: `{OUT / "decomposition.py"}`']
    ar.write(OUT, 'decomposition', '\n'.join(lines)+'\n');print(json.dumps(metadata,indent=2),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=4):
        if not (CACHE/'complete.json').exists():extract()
        analyze()
