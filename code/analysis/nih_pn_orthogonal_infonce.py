"""Per-disease positive/negative 2x2 symmetric InfoNCE plus noise orthogonality."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(Path(__file__).parent))
import nih_noise_path as source
from models import chexzero,biovil
from data.noise import native_xray
from data.nih_cache import load as load_nih_cache
torch.set_num_threads(1);threadpool_limits(8)
CACHE=ROOT/'cache/nih_residual_noise_train'
OUT=ROOT/'results/analysis/nih_pn_orthogonal_infonce';OUT.mkdir(exist_ok=True)
TAU=.07;RHO=1.;EPOCHS=30;BATCH=256
split=np.load(ROOT/'cache/carzero/nih/alignment_split.npz')
ids=split['ids'][split['split']!='test'];groups=split['split'][split['split']!='test']
common=np.load(CACHE/'chexzero/done.npy')&np.load(CACHE/'biovil/done.npy')
for kind in ['chexzero','biovil']:assert np.array_equal(np.load(CACHE/kind/'ids.npy'),ids)
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia']
label=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index')['Finding Labels']
Y=np.array([[n in s.split('|') for n in NAMES] for s in label.loc[ids]])
assert not set(ids[common])&set(source.IDS)
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
def frame(x,n):
    r,b=unit(x.mean(0)),unit(n.mean(0))
    return np.stack([r,unit(b-(r@b)*r)],axis=1)

def references(kind):
    cache=ROOT/'cache'/kind/'nih_test';p=np.load(cache/'biovil_prompt14.npz')
    assert np.array_equal(p['image_ids'],source.IDS)
    assert all(str(s).startswith('Findings suggesting') for s in p['prompts'][:14])
    assert all(str(s).startswith('No evidence of') for s in p['prompts'][14:])
    loaded=load_nih_cache(kind);clean=unit(loaded['images'].astype(float));end=unit(loaded['endpoint'].astype(float));bi=frame(clean,end[:1000])
    textbank,noise=unit(loaded['texts'].astype(float)),unit(loaded['text_noise'].astype(float))
    bt=frame(textbank,noise);t=unit(p['texts'].astype(float))
    return bi,bt,t,noise,clean,end,p['labels']

def extract_noise(kind,bi):
    torch.set_num_threads(1);folder=CACHE/kind;path=folder/'noise_residuals.npy'
    values=np.lib.format.open_memmap(path,mode='r+' if path.exists() else 'w+',dtype='float32',shape=(len(ids),len(bi)))
    done=np.load(folder/'noise_done.npy') if (folder/'noise_done.npy').exists() else np.zeros(len(ids),bool)
    pending=np.flatnonzero(common&~done)
    if not len(pending):return
    model=(biovil.load_image() if kind=='biovil' else chexzero.load()).requires_grad_(False)
    basis=torch.tensor(bi,dtype=torch.float32,device='cuda');start=time.monotonic()
    def prepare(index):
        with Image.open(source.PATHS[str(ids[index])]) as im:shape=(im.height,im.width)
        noise=native_xray(shape,index,seed=1)
        return source.transform(noise,kind)
    with torch.inference_mode(),ThreadPoolExecutor(8) as pool,ThreadPoolExecutor(1) as prefetch:
        def load(ix):return torch.stack(list(pool.map(prepare,ix)))
        future=prefetch.submit(load,pending[:64])
        for j in range(0,len(pending),64):
            ix=pending[j:j+64];batch=future.result().cuda()
            if j+64<len(pending):future=prefetch.submit(load,pending[j+64:j+128])
            with torch.autocast('cuda',enabled=kind=='biovil'):
                z=F.normalize((model(batch).projected_global_embedding if kind=='biovil' else model.encode_image(batch)).float(),dim=-1)
            values[ix]=(z-(z@basis)@basis.T).cpu().numpy();done[ix]=True
            if j%4096==0 or j+64>=len(pending):
                values.flush();np.save(folder/'noise_done.npy',done)
                print(kind,'NOISE',done[common].sum(),common.sum(),'seconds',round(time.monotonic()-start),flush=True)
    del model;torch.cuda.empty_cache()

def criterion(images,texts,noise_images,noise_texts):
    # Each pair is [disease-positive image, disease-negative image] x [affirmation, negation].
    logits=torch.einsum('bid,bjd->bij',images,texts)/TAU
    target=torch.arange(2,device=images.device).expand(len(images),2).reshape(-1)
    nce=F.cross_entropy(logits.reshape(-1,2),target)+F.cross_entropy(logits.transpose(1,2).reshape(-1,2),target)
    dt=F.normalize(texts[:,0]-texts[:,1],dim=1);di=F.normalize(images[:,0]-images[:,1],dim=1)
    oi=(F.normalize(noise_images,dim=2)*dt[:,None]).sum(2).square().mean()
    ot=(F.normalize(noise_texts,dim=2)*di[:,None]).sum(2).square().mean()
    return nce,oi,ot

def run(kind):
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    bi,bt,t,noise,clean,end,test_y=references(kind);extract_noise(kind,bi)
    torch.set_num_threads(8);tensor=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device='cuda')
    ix=np.flatnonzero(common);v=tensor(np.load(CACHE/kind/'residuals.npy',mmap_mode='r')[ix]);ni=tensor(np.load(CACHE/kind/'noise_residuals.npy',mmap_mode='r')[ix])
    pi,pt=tensor(np.eye(len(bi))-bi@bi.T),tensor(np.eye(len(bt))-bt@bt.T)
    texts=(tensor(t)@pt).reshape(2,14,-1).transpose(0,1);nt=tensor(noise)@pt
    wi=torch.nn.Parameter(torch.eye(len(bi),device='cuda'));wt=torch.nn.Parameter(torch.eye(len(bt),device='cuda'))
    optimizer=torch.optim.Adam([wi,wt],lr=.001)
    pools={g:[(np.flatnonzero((groups[ix]==g)&Y[ix,d]),np.flatnonzero((groups[ix]==g)&~Y[ix,d])) for d in range(14)] for g in ['train','validation']}
    assert all(len(a) and len(b) for g in pools.values() for a,b in g)
    def batches(group,epoch):
        rng=np.random.default_rng(epoch if group=='train' else 2026)
        steps=int(np.ceil(np.sum(groups[ix]==group)/(2*BATCH)))
        for step in range(steps):
            disease=(np.arange(BATCH)+step*BATCH)%14;rng.shuffle(disease)
            image=np.array([[rng.choice(pools[group][d][0]),rng.choice(pools[group][d][1])] for d in disease])
            assert np.all(Y[ix[image[:,0]],disease]) and np.all(~Y[ix[image[:,1]],disease])
            yield tuple(torch.as_tensor(a,device='cuda') for a in [image,disease,rng.integers(0,len(nt),(BATCH,2))]),int(rng.integers(0,3))
    def objective(batch,k):
        image,disease,noise_index=batch
        return criterion((v[image,k]@wi.T)@pi,(texts[disease]@wt.T)@pt,(ni[image]@wi.T)@pi,(nt[noise_index]@wt.T)@pt)
    @torch.no_grad()
    def validate():
        total=torch.zeros(3,device='cuda');count=0
        for batch,_ in batches('validation',0):
            total+=sum(torch.stack(objective(batch,k)) for k in range(3))/3;count+=1
        return (total/count).cpu().tolist()
    folder=OUT/kind;folder.mkdir(exist_ok=True);best=float('inf');chosen=0;history=[]
    for epoch in range(EPOCHS+1):
        if epoch:
            total=torch.zeros(3,device='cuda');count=0
            for batch,k in batches('train',epoch):
                a,b,c=objective(batch,k);loss=a+RHO*(b+c)
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                total+=torch.stack([a,b,c]).detach();count+=1
            tr=(total/count).cpu().tolist()
        else:tr=[None]*3
        a,b,c=validate();value=a+RHO*(b+c)
        if value<best:
            best=value;chosen=epoch
            torch.save(dict(wi=wi.detach().cpu(),wt=wt.detach().cpu(),epoch=epoch,validation_loss=value),folder/'maps.pt')
        history.append(dict(epoch=epoch,train_nce=tr[0],train_orth_I=tr[1],train_orth_T=tr[2],validation_nce=a,validation_orth_I=b,validation_orth_T=c,validation_total=value))
        print(kind,'PN_TRAIN',epoch,'NCE',round(a,6),'orth',round(b,6),round(c,6),'selected',chosen,flush=True)
    pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
    del v,ni,wi,wt,optimizer;torch.cuda.empty_cache()
    evaluate(kind,bi,bt,t,noise,clean,end,test_y)

def evaluate(kind,bi,bt,t,noise,clean,end,y):
    tensor=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32,device='cuda')
    pi,pt=tensor(np.eye(len(bi))-bi@bi.T),tensor(np.eye(len(bt))-bt@bt.T)
    x=tensor(clean)@pi;n=tensor(end)@pi;text=(tensor(t)@pt).reshape(2,14,-1).transpose(0,1);nt=tensor(noise)@pt
    rng=np.random.default_rng(2026)
    pairs=np.array([[rng.choice(np.flatnonzero(y[:,d]),512),rng.choice(np.flatnonzero(~y[:,d].astype(bool)),512)] for d in range(14)])
    pairs=torch.as_tensor(pairs,device='cuda');state=torch.load(OUT/kind/'maps.pt',weights_only=True);rows=[]
    with torch.no_grad():
        original=x@(text[:,0]-text[:,1]).T
        for condition in ['before','after']:
            wi=torch.eye(len(bi),device='cuda') if condition=='before' else state['wi'].cuda()
            wt=torch.eye(len(bt),device='cuda') if condition=='before' else state['wt'].cuda()
            w=(text@wt.T)@pt;dt=w[:,0]-w[:,1];v0=(x@wi.T)@pi;nn=(n@wi.T)@pi;tn=(nt@wt.T)@pt
            s0=v0@dt.T;oi=(F.normalize(nn,dim=1)@F.normalize(dt,dim=1).T).square().mean()
            for level in [0,.25,.5,.75,.9,.99,1]:
                u=tensor(clean if level==0 else unit(np.load(source.OUT/f'{kind}_{level:g}.npy').astype(float)))
                v=((u@pi)@wi.T)@pi;s=v@dt.T
                di=F.normalize(v[pairs[:,0]]-v[pairs[:,1]],dim=2).reshape(-1,len(bi))
                ot=(F.normalize(tn,dim=1)@di.T).square().mean()
                vals=torch.stack([oi,ot,((s-s0)**2).mean().sqrt(),((s>0)==(s0>0)).float().mean(),
                    s0.square().mean().sqrt(),s.square().mean().sqrt(),((s0>0)==(original>0)).float().mean(),
                    F.cosine_similarity(v,v0).mean(),F.cosine_similarity(v,nn).mean()]).cpu().tolist()
                assert np.isfinite(vals).all()
                rows.append(dict(model=kind,condition=condition,level=level,selected_epoch=state['epoch'],**dict(zip([
                    'orth_I','orth_T','pn_margin_change_rms','pn_sign_keep','clean_pn_margin_rms','pn_margin_rms',
                    'clean_original_pn_sign_agreement','residual_cos_clean','residual_cos_own_noise'],vals))))
    pd.DataFrame(rows).to_csv(OUT/kind/'comparison.csv',index=False)
    print(pd.DataFrame(rows).round(6).to_string(index=False),flush=True)

if __name__=='__main__':
    np.savez(OUT/'cohort.npz',ids=ids[common],split=groups[common],labels=Y[common])
    (OUT/'protocol.json').write_text(json.dumps(dict(
        objective='For each disease: 2x2 logits [positive image,negative image] x [affirmative text,negative text]; symmetric diagonal-positive InfoNCE + rho*(noise-image vs affirmative-minus-negative text cos^2 + noise-text vs positive-minus-negative image cos^2). NO KL.',
        tau=TAU,rho=RHO,batch_disease_pairs=BATCH,epochs=EPOCHS,optimizer='Adam lr=.001',seed=0,
        text='14 disease pairs: Findings suggesting {disease} / No evidence of {disease}; same precomputed28 text embeddings',
        parameters='Wi and Wt only, identity initialized; P W P raw residuals; encoders and reference directions fixed',
        cohort='Intersection of already completed clean/.25/.5 train/validation caches across both models; equal cohort for models; official full test held out from map learning',
        train=int(np.sum(common&(groups=='train'))),validation=int(np.sum(common&(groups=='validation'))),test=25596,
        sampling='Uniform disease schedule; present/absent image sampled within each disease with replacement, No Finding eligible as absent. Validation fixed seeded pairs and all3 levels.',
        noise='Own native-resolution grayscale uniform endpoints using training SeedSequence([1,row,2026]); existing300 random-token noise outputs for text',
        train_levels=[0,.25,.5],evaluation_levels=[0,.25,.5,.75,.9,.99,1],
        fixed_geometry='Same preceding image mean and noise direction; text300 mean and random-token noise direction. Image references inherited from test cache as explicitly fixed before; no test labels used for training or selection.',
        selection='minimum validation total over epochs0..30; evaluation margin always same-disease affirmative-minus-negative; sign stability relative to own clean output',
        orth_evaluation='Image-noise vs all14 PN text directions over25596 images; text-noise vs512 held-out positive/negative image pairs per disease'),indent=2),encoding='utf-8')
    for kind in ['chexzero','biovil']:run(kind)
    pd.concat([pd.read_csv(OUT/k/'comparison.csv') for k in ['chexzero','biovil']],ignore_index=True).to_csv(OUT/'comparison.csv',index=False)
