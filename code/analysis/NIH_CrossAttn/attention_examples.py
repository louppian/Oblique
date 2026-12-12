"""Five distinct images with cached T2I residual >= .99; original and last-layer attention."""
import textwrap
import pandas as pd
from matplotlib.patches import Rectangle
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from decomposition import ROOT,OUT,CACHE,load_model

@torch.inference_mode()
def main(noise_nearest=False):
    torch.set_num_threads(8)
    coordinates=np.load(CACHE/'T2I_coordinates.npy',mmap_mode='r');residual=coordinates[:,5]
    with np.load(OUT/'train_weight9/weights9_CrossAttn/model.npz') as m:g=m['previous_mean'][0]@m['previous_noise'][0]
    angle=np.degrees(np.arctan2((coordinates[:,2]-g*coordinates[:,3])/np.sqrt(1-g*g),coordinates[:,3]))
    with np.load(CACHE/'pairs.npz') as z:
        ids=z['ids']; choices=z['choices']; texts=z['texts']; disease=z['disease']
    from encoders import NIH_CLASSES
    labels=np.asarray(NIH_CLASSES+['No Finding'])[disease]
    boxes=pd.read_csv(ROOT/'data/NIH/BBox_List_2017.csv',skiprows=1,header=None,usecols=range(6),names=['image','label','x','y','w','h'])
    boxes['label']=boxes['label'].replace({'Infiltrate':'Infiltration'})
    annotated=set(zip(boxes.image,boxes.label))
    selected=[]; seen=set()
    order=np.argsort(-coordinates[:,3],kind='stable') if noise_nearest else np.random.default_rng(0).permutation(np.flatnonzero(residual>=.99))
    for row in order:
        if ids[row//2] not in seen and (ids[row//2],labels[row//2]) in annotated:
            selected.append(row);seen.add(ids[row//2])
        if len(selected)==5:break
    assert len(selected)==5
    selected=np.asarray(selected); names=ids[selected//2]; prompts=texts[choices.reshape(-1)[selected]]
    paths={p.name:p for p in (ROOT/'data/NIH').rglob('*.png') if p.name in seen}
    model=load_model()
    x=torch.stack([model.process_single_img(paths[n]) for n in names]).cuda()
    tokens=model.process_text(list(prompts),'cuda')
    il,ig=model.image_encoder_forward(x)
    _,tg,_=model.text_encoder_forward(*(tokens[k] for k in ('caption_ids','attention_mask','token_type_ids')))
    captured=[]
    handle=model.fusion_module.decoder.layers[-1].multihead_attn.register_forward_hook(lambda m,a,o:captured.append(o))
    fusion=model.fusion_module;memory=torch.cat((ig[:,None],il.flatten(2).transpose(1,2)),1)
    fusion.decoder(fusion.decoder_norm(tg[None]),fusion.decoder_norm(memory.transpose(0,1)),memory_key_padding_mask=None)
    handle.remove()
    output=F.normalize(captured[0][0][0],dim=-1).cpu().numpy()
    cached=np.load(CACHE/'T2I.npy',mmap_mode='r')[selected]
    np.testing.assert_allclose(output,cached,rtol=1e-4,atol=1e-4)
    weights=captured[0][1]
    if weights.ndim==4:weights=weights.mean(1)
    weights=weights[:,0].cpu().numpy();side=int(np.sqrt(weights.shape[1]-1));assert side*side==weights.shape[1]-1
    from CARZero import builder
    transform=builder.build_transformation(model.cfg,split='test')
    import cv2
    backgrounds=[]
    for name in names:
        im=Image.fromarray(model._resize_img(cv2.imread(str(paths[name]),0),model.cfg.data.image.imsize)).convert('RGB')
        for op in transform.transforms:
            if op.__class__.__name__=='ToTensor':break
            im=op(im)
        backgrounds.append(np.asarray(im))
    maps=F.interpolate(torch.from_numpy(weights[:,1:].reshape(5,1,side,side)),size=backgrounds[0].shape[:2],mode='bilinear',align_corners=False)[:,0].numpy()
    plt.rcParams.update({'font.family':'Malgun Gothic','axes.unicode_minus':False})
    fig,axes=plt.subplots(2,5,figsize=(20,9))
    for j,(row,name,prompt) in enumerate(zip(selected,names,prompts)):
        original=Image.open(paths[name]);assert original.size==(1024,1024)
        axes[0,j].imshow(original,cmap='gray')
        detail=f'각도 {angle[row]:.4f}° · 잔차 {residual[row]:.4f}\n노이즈 코사인 {coordinates[row,3]:.4f}' if noise_nearest else f'잔차 {residual[row]:.4f}'
        axes[0,j].set_title(f"{name}\n{'긍정' if row%2==0 else '부정'} · {detail}\n"+textwrap.fill(str(prompt),32),fontsize=10)
        axes[1,j].imshow(backgrounds[j]);heat=axes[1,j].imshow(maps[j],cmap='turbo',alpha=.55,vmin=0,vmax=maps.max())
        for box in boxes[(boxes.image==name)&(boxes.label==labels[row//2])].itertuples():
            axes[0,j].add_patch(Rectangle((box.x,box.y),box.w,box.h,fill=False,edgecolor='#00ff66',linewidth=2))
            scale=model.cfg.data.image.imsize/1024
            dx=round((model.cfg.data.image.imsize-backgrounds[j].shape[1])/2);dy=round((model.cfg.data.image.imsize-backgrounds[j].shape[0])/2)
            axes[1,j].add_patch(Rectangle((box.x*scale-dx,box.y*scale-dy),box.w*scale,box.h*scale,fill=False,edgecolor='#00ff66',linewidth=2))
        axes[1,j].set_title(f'T2I attention · global 가중치 {weights[j,0]:.4f}',fontsize=10)
        print(name,'row',row,detail,prompt,flush=True)
    for ax in axes.flat:ax.axis('off')
    title='T2I 노이즈 방향에 가장 가까운 bbox 영상 5장 · 노이즈 코사인 내림차순' if noise_nearest else 'T2I 잔차 ≥ 0.9900 · 해당 질환 bbox가 있는 영상 5장 (seed 0)'
    fig.suptitle(title+'\n위: 원본 영상 / 아래: 모델 입력 영상 + 마지막 cross-attention (head 평균)',fontsize=16,y=.98)
    fig.subplots_adjust(left=.015,right=.96,top=.80,bottom=.08,wspace=.08,hspace=.18)
    bar=fig.colorbar(heat,cax=fig.add_axes([.972,.12,.008,.30]),format='%.4f');bar.set_label('패치 attention 가중치',fontsize=9)
    fig.text(.5,.025,f'초록 사각형: 원본 메타데이터의 해당 질환 bbox · 공통 색 범위 · {side}×{side} 패치 가중치를 보간 · global token은 각 제목에 별도 표시',ha='center',fontsize=11)
    fig.savefig(OUT/('attention_examples_noise.png' if noise_nearest else 'attention_examples_099.png'),dpi=170,bbox_inches='tight');plt.close(fig)

if __name__=='__main__':main()

