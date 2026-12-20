from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from paper_common import *
from utils.noise import draw_noise,mix_noise
from importlib import import_module
pixels=import_module('utils.3_preprocess').pixels
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from zipfile import ZipFile,ZIP_DEFLATED
dest=ROOT.parent/'samples'
dest.mkdir(exist_ok=True)
name=nih.ids()[0]
im=Image.open(nih.paths()[name]).convert('L')
x=np.array(im)
gray=int(np.load(EmbeddingCache('biovil').root/'image_only_noise/solid_gray/brightness.npy')[0])
print(name,gray)
refs={'Gaussian':'gaussian','Uniform':'uniform','Salt-and-pepper':'salt_and_pepper','Grid':'grid_pattern','Solid gray':'solid_gray','White':'white','Black':'black'}
samples={}
for label,k in refs.items():
    z=draw_noise(0,k,0,x.shape)
    y=np.full_like(x,gray) if k=='solid_gray' else np.full_like(x,z) if k in ('white','black') else mix_noise(x,k,1,z).astype(np.uint8)
    if k=='solid_gray':label+=f' ({gray})'
    samples[label]=Image.fromarray(y)
damaged={}
for k in REFERENCE:
    if k=='downscaling':a=im.resize((128,128),Image.Resampling.LANCZOS)
    else:a=Image.fromarray(mix_noise(x,k,.5,draw_noise(0,k,1,x.shape)).astype(np.uint8))
    for m,size in [('chexzero',224),('biovil',480)]:
        assert np.array_equal(np.asarray(a.resize((size,size),Image.Resampling.LANCZOS)),pixels(x,0,m,k,128 if k=='downscaling' else .5))
    label=k.replace('_',' ').capitalize().replace('Salt and pepper','Salt-and-pepper')
    damaged[label]=a
    print(k,[(EmbeddingCache(m).root/'image_noise/nih_test'/k/('128.npy' if k=='downscaling' else '0.50.npy')).exists() for m in ('chexzero','biovil')])
with ZipFile(dest/'samples.zip','w',ZIP_DEFLATED) as archive:
    for group,imgs,cols,title in [('reference',{'NIH original':im,**samples},4,'Independent inputs   /   seed 0   /   sample 1'),('damage',damaged,3,f'NIH {name}   /   seed 1   /   λ = 0.50,  α = 2,  s = 128')]:
        fig,axes=plt.subplots(len(imgs)//cols,cols,figsize=(cols*3,3.28*(len(imgs)//cols)+.45))
        fig.suptitle(title,fontsize=14,weight='bold',y=.99)
        for ax,(label,a) in zip(axes.flat,imgs.items()):
            for model,size in [('source',a.width),('CheXzero',224),('BioViL',480)]:
                b=a.resize((size,size),Image.Resampling.LANCZOS)
                with archive.open(f'{group}/{model}/{label}.png','w') as f:b.save(f,format='PNG')
            ax.imshow(a.resize((320,320),Image.Resampling.LANCZOS),cmap='gray',vmin=0,vmax=255,interpolation='nearest')
            ax.set_title(label,fontsize=12)
            ax.set_xticks([]);ax.set_yticks([])
        fig.tight_layout(rect=(0,0,1,.965),pad=.65)
        fig.savefig(dest/(group+'.png'),dpi=115)


