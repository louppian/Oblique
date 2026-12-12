from pathlib import Path
import json,textwrap
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from PIL import Image,ImageOps,ImageDraw,ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/analysis/coco_text_uncertainty'; OUT.mkdir(parents=True,exist_ok=True); threadpool_limits(8)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
ann=json.loads((ROOT/'data/coco/annotations/captions_val2017.json').read_text()); lookup={c['id']:c for c in ann['annotations']}; rows=[]; examples=[]
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19); fig,axes=plt.subplots(2,2,figsize=(10,8))
for col,(name,cache) in enumerate([('CLIP L/14','coco_val_vitl14_224'),('SigLIP B/16','coco_val_siglip_vitb16')]):
    a=np.load(ROOT/'cache/clip'/cache/'embeddings.npz'); t=unit(a['texts'].astype(float)); x=unit(a['images'].astype(float)); noise=unit(np.load(ROOT/'cache/clip'/cache/'random_token_noise.npy').astype(float)); r=unit(t.mean(0)); b=unit(noise.mean(0)); g=r@b; e=unit(r-g*b); v=t-(t@b)[:,None]*b-(t@e)[:,None]*e; q=unit(v); A=(1-(t@r-t@b)/(1-g))/2; E=[]; predictions=[]
    for start in range(0,len(t),512):
        sim=q[start:start+512]@q.T; sim[np.arange(len(sim)),start+np.arange(len(sim))]=-np.inf; E.append(1-np.partition(sim,-20,axis=1)[:,-20:].mean(1)); predictions.append((t[start:start+512]@x.T).argmax(1))
    E=np.concatenate(E); pred=np.concatenate(predictions); correct=pred==a['caption_image']; texts=[lookup[int(c)]['caption'] for c in a['caption_ids']]; normalized=[' '.join(s.lower().split()) for s in texts]; counts=pd.Series(normalized).value_counts()
    frame=pd.DataFrame(dict(caption_id=a['caption_ids'],caption=texts,owner_image_id=a['image_ids'][a['caption_image']],selected_image_id=a['image_ids'][pred],correct=correct,A=A,E=E,identical_text_count=[int(counts[s]) for s in normalized])); frame.to_csv(OUT/(cache+'_samples.csv'),index=False,float_format='%.10g')
    np.savez(OUT/(cache+'_geometry.npz'),mean_direction=r,noise_direction=b)
    for row,(metric,values) in enumerate([('A',A),('E',E)]):
        good=values[correct]; bad=values[~correct]; auc=roc_auc_score(~correct,values); rows.append(dict(model=name,metric=metric,N_correct=len(good),N_error=len(bad),correct_mean=good.mean(),error_mean=bad.mean(),difference=bad.mean()-good.mean(),correct_median=np.median(good),error_median=np.median(bad),error_higher_AUROC=auc))
        axes[row,col].boxplot([good,bad],tick_labels=['Correct','Error'],showfliers=False,showmeans=True); axes[row,col].set(title=f'{name} text {metric}: AUROC {auc:.4f}',ylabel=metric)
    for number,(idx,item) in enumerate(frame[~correct].nsmallest(6,'E').iterrows(),1):
        selected=pred[idx]; owner=a['caption_image'][idx]; candidates=np.flatnonzero(a['caption_image']==selected); near=candidates[np.argmax(q[candidates]@q[idx])]; nearcap=texts[near]
        examples.append(dict(model=name,rank_low_E=number,caption_id=item.caption_id,caption=item.caption,owner_image_id=item.owner_image_id,selected_image_id=item.selected_image_id,A=item.A,E=item.E,identical_text_count=item.identical_text_count,selected_image_nearest_caption=nearcap,caption_residual_cosine=float(q[idx]@q[near]),image_cosine=float(x[owner]@x[selected])))
        if (number-1)%3==0: canvas=Image.new('RGB',(1100,1440),'white'); draw=ImageDraw.Draw(canvas)
        y=((number-1)%3)*480; draw.text((12,y+5),f'{name} text #{number} lowest E error | E={item.E:.4f} | identical text count={item.identical_text_count}',font=font,fill='black')
        draw.text((12,y+32),'Query: '+'\n'.join(textwrap.wrap(item.caption,105)),font=font,fill='black')
        for side,image_id in enumerate([item.owner_image_id,item.selected_image_id]):
            draw.text((side*550+12,y+90),('Original image: ' if side==0 else 'Selected image: ')+str(image_id),font=font,fill='black'); im=ImageOps.contain(Image.open(ROOT/'data/coco/val2017'/f'{image_id:012d}.jpg').convert('RGB'),(530,290)); canvas.paste(im,(side*550+(550-im.width)//2,y+117+(290-im.height)//2))
        draw.text((12,y+413),'Selected image caption: '+'\n'.join(textwrap.wrap(nearcap,100)),font=font,fill='black')
        if number%3==0:canvas.save(OUT/(cache+f'_examples{number//3}.jpg'),quality=95)
    print(name,rows[-2:],flush=True)
pd.DataFrame(rows).to_csv(OUT/'comparison.csv',index=False,float_format='%.10g'); pd.DataFrame(examples).to_csv(OUT/'examples.csv',index=False,float_format='%.10g'); fig.tight_layout(); fig.savefig(OUT/'comparison.png',dpi=160); plt.close(fig)
(OUT/'protocol.txt').write_text('COCO val2017 text-to-image retrieval: 25014 captions query 5000 images, cosine argmax, exact annotated owner defines correctness. Frozen cached encoders. Fixed text mean and length-matched random-token noise mean, seed 0, special token/padding preserved. A=1-h with no clipping. E: text residual direction kNN cosine distance, k=20, current captions, self excluded; other captions of same image and duplicate wording remain in reference. Identical text count uses lowercase whitespace-normalized strings and includes self.\nExamples: six lowest-E incorrect captions per encoder, no manual selection. Left original owner, right predicted image. Caption under images is the predicted image caption closest in text residual direction to the query, among its own annotated captions. This caption is selected for inspection; retrieval itself scores image embeddings.\n',encoding='utf-8')
