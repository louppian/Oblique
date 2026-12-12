from pathlib import Path
import json,textwrap
import numpy as np
import pandas as pd
from PIL import Image,ImageOps,ImageDraw,ImageFont
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/analysis/coco_low_E_examples'; OUT.mkdir(parents=True,exist_ok=True); threadpool_limits(8)
annotation=json.loads((ROOT/'data/coco/annotations/captions_val2017.json').read_text()); captions={a['id']:a for a in annotation['annotations']}; rows=[]
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20); small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
for model,cache,key in [('CLIP L14','coco_val_vitl14_224','vit-l-14'),('SigLIP B16','coco_val_siglip_vitb16','vit-b-16-siglip')]:
    frame=pd.read_csv(ROOT/'results/analysis/coco_cifar_uncertainty_errors'/(cache+'_samples.csv')); chosen=frame[~frame.correct].nsmallest(6,'E_k20'); a=np.load(ROOT/'cache/clip'/cache/'embeddings.npz'); x=unit(a['images'].astype(float)); noise=unit(np.load(ROOT/'cache/clip'/('decomposition_noise_'+key)/'image_noise.npy').astype(float)); r=unit(x.mean(0)); b=unit(noise.mean(0)); e=unit(r-(r@b)*b); q=unit(x-(x@b)[:,None]*b-(x@e)[:,None]*e)
    for number,item in enumerate(chosen.itertuples(),1):
        i=int(item.row); pred=int(item.prediction_index); owner=int(a['caption_image'][pred]); cap=captions[int(a['caption_ids'][pred])]; assert cap['image_id']==int(a['image_ids'][owner]); assert i!=owner
        sim=q@q[i]; score=sim[owner]; rank=1+int(np.sum(sim>score))-int(sim[i]>score)
        own=[v['caption'] for v in annotation['annotations'] if v['image_id']==int(item.image_id)]
        rows.append(dict(model=model,rank_low_E=number,query_id=int(item.image_id),selected_caption_id=cap['id'],selected_caption=cap['caption'],owner_id=cap['image_id'],E=item.E_k20,A=item.A,image_cosine=float(x[i]@x[owner]),residual_cosine=float(score),owner_neighbor_rank=rank,query_reference_captions=json.dumps(own,ensure_ascii=False)))
        if (number-1)%3==0: canvas=Image.new('RGB',(1100,1320),'white'); draw=ImageDraw.Draw(canvas)
        y=((number-1)%3)*440
        draw.text((15,y+8),f'{model} | #{number} lowest E error | E={item.E_k20:.4f} | owner residual rank={rank}',font=font,fill='black')
        for col,image_id in enumerate([int(item.image_id),cap['image_id']]):
            im=ImageOps.contain(Image.open(ROOT/'data/coco/val2017'/f'{image_id:012d}.jpg').convert('RGB'),(530,300)); canvas.paste(im,(col*550+(550-im.width)//2,y+65+(300-im.height)//2))
            draw.text((col*550+15,y+38),('Query' if col==0 else 'Selected caption owner')+f': {image_id}',font=small,fill='black')
        draw.text((15,y+373),'Selected: '+ '\n'.join(textwrap.wrap(cap['caption'],110)),font=small,fill='black')
        if number%3==0: canvas.save(OUT/(cache+f'_page{number//3}.jpg'),quality=95)
pd.DataFrame(rows).to_csv(OUT/'examples.csv',index=False,float_format='%.8g'); print(pd.DataFrame(rows).drop(columns=['query_reference_captions']).to_string(index=False))
