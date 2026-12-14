"""COCO val2017: independent last-k-block CLIP training, 10 epochs per condition."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import clip
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
OUT = Path(__file__).resolve().parent
CACHE = ROOT/'cache/clip/block_training'
MODELS = [('B32','ViT-B-32.pt','40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'),
          ('L14','ViT-L-14-336px.pt','3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02')]
EPOCHS, BATCH, LR = 10, 128, 1e-5

def amp():
    return torch.autocast('cuda',dtype=torch.float16)

def save(results):
    temporary=OUT/'results.tmp.json'
    temporary.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
    temporary.replace(OUT/'results.json')
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(13,9))
    for col,(name,_,_) in enumerate(MODELS):
        for row,modality in enumerate(['image','text']):
            ax=axes[row,col]
            rows=sorted([r for r in results if r['model']==name and r['encoder']==modality],key=lambda r:r['blocks'])
            x=[0]+[r['blocks'] for r in rows]
            for key,label,color in [('mean_angle','평균점','#2767c4'),('noise_angle','노이즈점','#d97724')]:
                ax.plot(x,[0]+[r[key] for r in rows],'-o',ms=4,label=label,color=color)
            maximum=24 if name=='L14' and modality=='image' else 12
            ax.set(xlim=(0,maximum),ylim=(0,None),xlabel='학습에 연 블록 수',ylabel='원래 인코더 고정 대비 방향 변화각 (°)')
            ax.set_xticks(range(0,maximum+1,2 if maximum==24 else 1))
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
            ax.set_title(f'ViT-{ "B/32" if name=="B32" else "L/14@336px" } · {"이미지" if modality=="image" else "텍스트"} 인코더')
            ax.grid(alpha=.2);ax.legend();ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'COCO val2017 · 조건별 원래 가중치에서 10에폭 · 완료 {len(results)}/60',fontsize=16)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(OUT/'figure.tmp.png',dpi=170);plt.close(fig)
    (OUT/'figure.tmp.png').replace(OUT/'figure.png')
    lines=['# COCO val2017 — 학습에 연 블록 수와 평균점·노이즈점의 방향 변화','',
        '- 공식 OpenAI ViT-B/32 및 ViT-L/14@336px. 이미지 5,000개, 캡션 25,014개. 학습과 평균점 측정에 val2017 전체를 사용한다.',
        '- 이미지·텍스트 인코더를 따로 학습한다. 마지막 Transformer 블록부터 k개만 학습하며, 상대 인코더·projection·블록 외 LayerNorm·embedding·logit_scale은 원래 가중치로 고정한다.',
        '- 각 조건은 원래 가중치와 새 optimizer에서 시작해 10에폭. 이미지당 캡션 1개를 매 에폭 선택하며, 조건 간 동일한 캡션 선택·이미지 셔플을 사용한다. 모든 이미지가 에폭마다 한 번씩 등장한다.',
        '- 공식 고정 Resize/CenterCrop 전처리. 원래 대칭 CLIP cross-entropy loss. batch 128(마지막 batch 8), AdamW lr=0.00001, betas=(0.9,0.98), weight decay=0.2(행렬), bias·LayerNorm weight decay=0, 10% warmup 후 cosine decay, gradient clipping=1, seed=0.',
        '- L14 이미지 1블록 조건은 microbatch gradient 재생을 사용했다. 2~4블록은 batch 128 직접 역전파, 5~24블록은 batch 128과 block별 activation checkpoint를 사용한다. 모두 동일한 batch CLIP loss를 최적화한다.',
        '- 이미지 노이즈: 모델 입력 크기의 Uniform RGB [0,1), 1,000개, SeedSequence([0,1101]). 텍스트 노이즈: val 캡션별 token 길이를 맞춘 Random token 25,014개, seed 0, SOT/EOT/padding 유지, 본문 ID 1..49405. 같은 모델의 모든 조건에서 동일한 입력이다.',
        '- 각 출력의 L2 정규화 후 평균을 구한다. y축은 학습 후 평균 벡터와 원래 모델 평균 벡터 사이 각도이며, 평균점·노이즈점 각각에 적용한다. 모델마다 자기 원래 가중치를 기준으로 한다.',
        '',f'완료: {len(results)}/60조건.','',
        '| 모델 | 학습 인코더 | 연 블록 수 | 에폭 | 평균점 변화 (°) | 노이즈점 변화 (°) | 마지막 에폭 CLIP loss |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in results:
        lines.append(f"| {r['model']} | {r['encoder']} | {r['blocks']} | 10 | {r['mean_angle']:.3f} | {r['noise_angle']:.3f} | {r['losses'][-1]:.3f} |")
    lines+=['','![블록 수에 따른 변화](figure.png)','']
    ar.write(OUT, 'results', '\n'.join(lines))

def main():
    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    CACHE.mkdir(parents=True,exist_ok=True)
    annotation=json.loads((ROOT/'data/coco/annotations/captions_val2017.json').read_text())
    images=sorted(annotation['images'],key=lambda r:r['id'])
    captions=sorted(annotation['annotations'],key=lambda r:r['id'])
    assert len(images)==5000 and len(captions)==25014
    tokens=clip.tokenize([r['caption'].strip() for r in captions],truncate=True)
    groups={r['id']:[] for r in images}
    for i,r in enumerate(captions):groups[r['image_id']].append(i)
    schedules=[]
    for epoch in range(1,11):
        rng=np.random.default_rng(epoch)
        chosen=np.array([rng.choice(groups[r['id']]) for r in images])
        schedules.append((rng.permutation(5000),chosen))
    rng=np.random.default_rng(0)
    random=np.zeros(tokens.shape,dtype=np.int64);random[:,0]=49406
    for j,length in enumerate(tokens.argmax(-1).numpy()-1):
        random[j,1:length+1]=rng.choice(np.arange(1,49406),int(length));random[j,length+1]=49407
    noise_tokens=torch.from_numpy(random)
    eot=tokens.argmax(-1).numpy();noise_eot=noise_tokens.argmax(-1).numpy()
    results=json.loads((OUT/'results.json').read_text(encoding='utf-8')) if (OUT/'results.json').exists() else []
    save(results)
    for name,filename,sha in MODELS:
        if sum(r['model']==name for r in results)==(24 if name=='B32' else 36):continue
        weight=ROOT/'ckpt'/filename
        digest=hashlib.sha256()
        with weight.open('rb') as f:
            for block in iter(lambda:f.read(8<<20),b''):digest.update(block)
        assert digest.hexdigest()==sha
        model,preprocess=clip.load(str(weight),device='cuda',jit=False)
        model.eval().requires_grad_(False)
        original={key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        size=model.visual.input_resolution
        pixel_path=CACHE/f'{name}_pixels.npy'
        if not pixel_path.exists():
            pixels=np.lib.format.open_memmap(pixel_path,mode='w+',dtype=np.float16,shape=(5000,3,size,size))
            def read(r):
                with Image.open(ROOT/'data/coco/val2017'/r['file_name']) as im:return preprocess(im.convert('RGB')).numpy().astype(np.float16)
            with ThreadPoolExecutor(8) as pool:
                for i,x in enumerate(pool.map(read,images)):pixels[i]=x
            pixels.flush();del pixels
        pixels=np.load(pixel_path,mmap_mode='r')
        rng=np.random.default_rng(np.random.SeedSequence([0,1101]))
        from data.noise import uniform
        noise=uniform(rng,(1000,size,size),'coco')
        norm=preprocess.transforms[-1]
        noise=((noise-np.array(norm.mean,dtype=np.float32))/np.array(norm.std,dtype=np.float32)).transpose(0,3,1,2).astype(np.float16)
        def raw_encode(modality,x):
            return model.encode_image(x) if modality=='image' else model.encode_text(x)
        frozen={}
        with torch.no_grad(),amp():
            for modality,source,batch in [('image',pixels,32),('text',tokens,256)]:
                frozen[modality]=torch.cat([F.normalize(raw_encode(modality,torch.as_tensor(np.array(source[s:s+batch],copy=True),device='cuda')).float(),dim=-1) for s in range(0,len(source),batch)])
        for modality in ['image','text']:
            blocks=model.visual.transformer.resblocks if modality=='image' else model.transformer.resblocks
            count=len(blocks)
            source=pixels if modality=='image' else tokens
            noise_source=noise if modality=='image' else noise_tokens
            for k in range(1,count+1):
                if any(r['model']==name and r['encoder']==modality and r['blocks']==k for r in results):continue
                started=time.time()
                model.load_state_dict(original);clip.model.convert_weights(model);model.requires_grad_(False)
                for block in blocks[count-k:]:block.float().requires_grad_(True)
                parameters=[p for p in model.parameters() if p.requires_grad]
                expected=sum(p.numel() for b in blocks[count-k:] for p in b.parameters())
                assert sum(p.numel() for p in parameters)==expected
                frozen_versions={n:p._version for n,p in model.named_parameters() if not p.requires_grad}
                print(f'START {name} {modality} blocks={k}/{count}, trainable={expected:,}',flush=True)
                def prefix(x):
                    if modality=='image':
                        v=model.visual
                        x=v.conv1(x).flatten(2).permute(0,2,1)
                        x=torch.cat([v.class_embedding.to(x.dtype)[None,None,:].expand(len(x),1,-1),x],dim=1)
                        x=v.ln_pre(x+v.positional_embedding.to(x.dtype))
                    else:
                        x=model.token_embedding(x).type(model.dtype)+model.positional_embedding.type(model.dtype)
                    x=x.permute(1,0,2)
                    for block in blocks[:count-k]:x=block(x)
                    return x.permute(1,0,2).half()
                def prepare(source):
                    out=None
                    with torch.no_grad(),amp():
                        for start in range(0,len(source),32 if modality=='image' else 256):
                            batch=32 if modality=='image' else 256
                            x=prefix(torch.as_tensor(np.array(source[start:start+batch],copy=True),device='cuda')).cpu().numpy()
                            if out is None:out=np.empty((len(source),*x.shape[1:]),np.float16)
                            out[start:start+len(x)]=x
                    return out
                data=prepare(source);noise_data=prepare(noise_source)
                def tail(x,ends):
                    x=x.permute(1,0,2)
                    for block in blocks[count-k:]:
                        x=checkpoint(block,x,use_reentrant=False) if modality=='image' and name=='L14' and k>=5 and torch.is_grad_enabled() else block(x)
                    x=x.permute(1,0,2)
                    if modality=='image':return model.visual.ln_post(x[:,0,:])@model.visual.proj
                    x=model.ln_final(x)
                    return x[torch.arange(len(x),device='cuda'),ends]@model.text_projection
                micro=128
                def forward(indices,values=data,ends=eot):
                    return tail(torch.as_tensor(values[indices],device='cuda'),torch.as_tensor(ends[indices],device='cuda') if modality=='text' else None)
                def measure(values,ends):
                    total=torch.zeros(model.text_projection.shape[1],dtype=torch.float64,device='cuda')
                    with torch.no_grad(),amp():
                        for start in range(0,len(values),micro):
                            indices=np.arange(start,min(start+micro,len(values)))
                            total+=F.normalize(forward(indices,values,ends).float(),dim=-1).double().sum(0)
                    return (total/len(values)).cpu().numpy()
                initial_mean=measure(data,eot);initial_noise=measure(noise_data,noise_eot)
                # Check cached frozen-prefix execution against the original encoder outputs.
                with torch.no_grad(),amp():
                    check=F.normalize(forward(np.arange(8)).float(),dim=-1)
                    assert torch.max(torch.abs(check-frozen[modality][:8])).item()<.003
                decay=[p for p in parameters if p.ndim>=2]
                no_decay=[p for p in parameters if p.ndim<2]
                optimizer=torch.optim.AdamW([{'params':decay,'weight_decay':.2},{'params':no_decay,'weight_decay':0}],lr=LR,betas=(.9,.98))
                scaler=torch.amp.GradScaler('cuda')
                losses=[];step=0;skipped=0
                for epoch,(order,chosen) in enumerate(schedules,1):
                    total=torch.zeros((),device='cuda')
                    for start in range(0,5000,BATCH):
                        image_indices=order[start:start+BATCH];text_indices=chosen[image_indices]
                        indices=image_indices if modality=='image' else text_indices
                        other=frozen['text'][text_indices] if modality=='image' else frozen['image'][image_indices]
                        lr=LR*(step+1)/40 if step<40 else LR*(1+math.cos(math.pi*(step-40)/359))/2
                        for group in optimizer.param_groups:group['lr']=lr
                        optimizer.zero_grad(set_to_none=True)
                        if micro<BATCH:
                            with torch.no_grad(),amp():features=torch.cat([forward(indices[s:s+micro]).float() for s in range(0,len(indices),micro)])
                            features.requires_grad_(True)
                        else:
                            with amp():features=forward(indices).float()
                        logits=model.logit_scale.exp().detach()*(F.normalize(features,dim=-1)@other.T)
                        labels=torch.arange(len(indices),device='cuda')
                        loss=(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))/2
                        scaler.scale(loss).backward()
                        if micro<BATCH:
                            grad=features.grad
                            for s in range(0,len(indices),micro):
                                with amp():replay=forward(indices[s:s+micro]).float()
                                replay.backward(grad[s:s+micro])
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(parameters,1.)
                        before=scaler.get_scale();scaler.step(optimizer);scaler.update()
                        skipped+=int(scaler.get_scale()<before)
                        total+=loss.detach()*len(indices);step+=1
                    losses.append(total.item()/5000)
                    assert np.isfinite(losses[-1])
                    print(f'{name} {modality} k={k} epoch={epoch}/10 loss={losses[-1]:.4f} elapsed={time.time()-started:.0f}s skipped={skipped}',flush=True)
                current_mean=measure(data,eot);current_noise=measure(noise_data,noise_eot)
                assert all(p._version==frozen_versions[n] for n,p in model.named_parameters() if n in frozen_versions)
                def angle(a,b):return float(np.degrees(np.arccos(np.clip(a@b/np.linalg.norm(a)/np.linalg.norm(b),-1,1))))
                result=dict(model=name,encoder=modality,blocks=k,epochs=10,mean_angle=angle(initial_mean,current_mean),noise_angle=angle(initial_noise,current_noise),losses=losses,skipped_steps=skipped,trainable=expected,sha256=sha,seconds=time.time()-started,initial_mean=initial_mean.tolist(),initial_noise=initial_noise.tolist(),current_mean=current_mean.tolist(),current_noise=current_noise.tolist())
                results.append(result);save(results)
                print(f'DONE {name} {modality} k={k}: mean={result["mean_angle"]:.3f} noise={result["noise_angle"]:.3f} completed={len(results)}/60',flush=True)
                del data,noise_data,optimizer,parameters,decay,no_decay
                model.requires_grad_(False)
                for p in model.parameters():p.grad=None
                torch.cuda.empty_cache()
        del model,original,frozen,pixels,noise
        torch.cuda.empty_cache()
        pixel_path.unlink()
    assert len(results)==60
    print('ALL 60 CONDITIONS COMPLETE',flush=True)

if __name__=='__main__':main()
