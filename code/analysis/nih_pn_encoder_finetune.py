"""Fine-tune both encoders with same-disease symmetric 2x2 InfoNCE on clean NIH."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
import nih_noise_path as source
from models import chexzero,biovil

ROOT=source.ROOT;OUT=ROOT/'results/analysis/nih_pn_encoder_finetune';OUT.mkdir(exist_ok=True)
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia']
cohort=np.load(ROOT/'results/analysis/nih_pn_orthogonal_infonce/cohort.npz')
ids,groups,y=cohort['ids'],cohort['split'],cohort['labels']
assert len(ids)==28800 and not set(ids)&set(source.IDS)
torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True
TAU=.07;BATCH=256;MICRO=16;EPOCHS=10;PATIENCE=3

class Encoders(torch.nn.Module):
    def __init__(self,kind,prompts):
        super().__init__();self.kind=kind
        if kind=='chexzero':
            self.clip=chexzero.load('cpu').float()
            self.clip.logit_scale.requires_grad_(False)
            tokens=chexzero.tokenize(prompts,self.clip.context_length)
            self.register_buffer('tokens',tokens,persistent=False)
        else:
            self.image=biovil.load_image('cpu')
            self.text=biovil.load_text('cpu')
            tokens=biovil.tokenize(prompts)
            self.register_buffer('tokens',tokens.input_ids,persistent=False)
            self.register_buffer('mask',tokens.attention_mask,persistent=False)
    def images(self,x):
        z=self.clip.encode_image(x) if self.kind=='chexzero' else self.image(x).projected_global_embedding
        return F.normalize(z.float(),dim=-1)
    def texts(self):
        if self.kind=='chexzero':z=self.clip.encode_text(self.tokens)
        else:z=self.text.cls_projection_head(self.text.bert(input_ids=self.tokens,attention_mask=self.mask,return_dict=True).last_hidden_state[:,0])
        return F.normalize(z.float(),dim=-1)

def loss(images,texts,disease):
    t=texts.reshape(2,14,-1).transpose(0,1)[disease]
    s=torch.einsum('bid,bjd->bij',images.reshape(-1,2,images.shape[-1]),t)/TAU
    target=torch.arange(2,device='cuda').expand(len(disease),2).reshape(-1)
    return F.cross_entropy(s.reshape(-1,2),target)+F.cross_entropy(s.transpose(1,2).reshape(-1,2),target)

def run(kind):
    folder=OUT/kind;folder.mkdir(exist_ok=True)
    if (folder/'complete.json').exists():
        print(kind,'already completed',flush=True);return
    torch.manual_seed(0);torch.cuda.manual_seed_all(0)
    p=np.load(ROOT/f'cache/{kind}/nih_test/biovil_prompt14.npz')
    assert np.array_equal(p['image_ids'],source.IDS)
    labels=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index')['Finding Labels']
    assert np.array_equal(y,np.array([[d in s.split('|') for d in NAMES] for s in labels.loc[ids]]))
    assert np.array_equal(p['labels'].astype(bool),np.array([[d in s.split('|') for d in NAMES] for s in labels.loc[source.IDS]]))
    model=Encoders(kind,p['prompts']).cuda()
    optimizer=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],lr=1e-5,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda')
    pools={g:[(np.flatnonzero((groups==g)&y[:,d]),np.flatnonzero((groups==g)&~y[:,d].astype(bool))) for d in range(14)] for g in ['train','validation']}
    def pairs(group,epoch):
        rng=np.random.default_rng(epoch if group=='train' else 2026)
        for step in range(int(np.ceil(np.sum(groups==group)/(2*BATCH)))):
            d=(np.arange(BATCH)+step*BATCH)%14;rng.shuffle(d)
            ix=np.array([[rng.choice(pools[group][j][0]),rng.choice(pools[group][j][1])] for j in d])
            yield ix,d
    def image(name):
        with Image.open(source.PATHS[str(name)]) as im:raw=np.array(im.convert('L'),dtype=np.float32)
        return source.transform(raw,kind)
    def load(names):return torch.stack(list(pool.map(image,names))).pin_memory()
    def batches(names,size):
        future=prefetch.submit(load,names[:size])
        for start in range(0,len(names),size):
            batch=future.result()
            if start+size<len(names):future=prefetch.submit(load,names[start+size:start+2*size])
            yield start,batch.cuda(non_blocking=True)
    @torch.no_grad()
    def validate():
        model.eval();vi=np.flatnonzero(groups=='validation');features=[]
        with torch.autocast('cuda'):
            text=model.texts()
            for _,batch in batches(ids[vi],32):features.append(model.images(batch))
        features=torch.cat(features);lookup=torch.full((len(ids),),-1,device='cuda',dtype=torch.long);lookup[torch.as_tensor(vi,device='cuda')]=torch.arange(len(vi),device='cuda')
        losses=[]
        for ix,d in pairs('validation',0):
            x=features[lookup[torch.as_tensor(ix.reshape(-1),device='cuda')]]
            losses.append(loss(x,text,torch.as_tensor(d,device='cuda')))
        return torch.stack(losses).mean().item()
    @torch.no_grad()
    def test(condition):
        model.eval();features=[]
        with torch.autocast('cuda'):
            text=model.texts()
            for start,batch in batches(source.IDS,32):
                features.append(model.images(batch))
                if start%4096==0:print(kind,condition,'TEST',start,'/',len(source.IDS),flush=True)
        features=torch.cat(features);scores=(features@(text[:14]-text[14:]).T).cpu().numpy()
        np.savez(folder/f'{condition}_test.npz',image_ids=source.IDS,labels=p['labels'],scores=scores,texts=text.cpu().numpy())
        auc=roc_auc_score(p['labels'],scores,average=None)
        pd.DataFrame(dict(disease=NAMES+['macro'],auroc=list(auc)+[auc.mean()])).to_csv(folder/f'{condition}_auroc.csv',index=False)
        print(kind,condition,'TEST_MACRO_AUROC',auc.mean(),flush=True)
        return float(auc.mean())
    best=float('inf');chosen=0;history=[];start_epoch=0;stale=0
    with ThreadPoolExecutor(8) as pool,ThreadPoolExecutor(1) as prefetch:
        model.eval()
        with torch.no_grad(),torch.autocast('cuda'):
            text=model.texts();x=model.images(load(source.IDS[:8]).cuda())
        cached=np.load(ROOT/f'cache/{kind}/nih_test/images.npy',mmap_mode='r') if kind=='biovil' else np.load(ROOT/f'cache/{kind}/nih_test/embeddings.npz')['images']
        checks=[F.cosine_similarity(text,torch.as_tensor(p['texts'],device='cuda')).min().item(),F.cosine_similarity(x,torch.as_tensor(np.array(cached[:8]),device='cuda')).min().item()]
        assert min(checks)>.9999,checks
        print(kind,'CACHE_PARITY',checks,flush=True)
        before=source.unit(np.asarray(cached,dtype=float))@ (source.unit(p['texts'].astype(float))[:14]-source.unit(p['texts'].astype(float))[14:]).T
        auc=roc_auc_score(p['labels'],before,average=None)
        pd.DataFrame(dict(disease=NAMES+['macro'],auroc=list(auc)+[auc.mean()])).to_csv(folder/'before_auroc.csv',index=False)
        print(kind,'before TEST_MACRO_AUROC',auc.mean(),flush=True)
        if (folder/'last.pt').exists():
            state=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
            model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer']);scaler.load_state_dict(state['scaler'])
            history=state['history'];best=state['best'];chosen=state['chosen'];stale=state['stale'];start_epoch=state['epoch']
            torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng']);del state
        else:
            best=validate();history.append(dict(epoch=0,train_nce=None,validation_nce=best,seconds=0))
            torch.save(dict(model=model.state_dict(),epoch=0,validation_nce=best),folder/'best.pt')
            print(kind,'EPOCH 0 VALIDATION',best,flush=True)
        start=time.monotonic()
        for epoch in range(start_epoch+1,EPOCHS+1):
            if stale>=PATIENCE:break
            model.train();total=torch.zeros((),device='cuda');count=0
            image_weight=(model.clip.visual.conv1.weight if kind=='chexzero' else next(model.image.encoder.parameters())).detach().clone()
            text_weight=(model.clip.token_embedding.weight if kind=='chexzero' else model.text.bert.embeddings.word_embeddings.weight).detach().clone()
            for step,(ix,d) in enumerate(pairs('train',epoch)):
                optimizer.zero_grad(set_to_none=True)
                for offset,batch in batches(ids[ix.reshape(-1)],2*MICRO):
                    with torch.autocast('cuda'):
                        a=loss(model.images(batch),model.texts(),torch.as_tensor(d[offset//2:offset//2+MICRO],device='cuda'))
                    scaler.scale(a*(MICRO/BATCH)).backward();total+=a.detach()*(MICRO/BATCH)
                scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                scaler.step(optimizer);scaler.update();count+=1
                if step%10==0:print(kind,'EPOCH',epoch,'STEP',step,'elapsed',round(time.monotonic()-start),flush=True)
            change_i=(image_weight-(model.clip.visual.conv1.weight if kind=='chexzero' else next(model.image.encoder.parameters()))).abs().max().item()
            change_t=(text_weight-(model.clip.token_embedding.weight if kind=='chexzero' else model.text.bert.embeddings.word_embeddings.weight)).abs().max().item()
            assert change_i>0 and change_t>0,(change_i,change_t)
            validation=validate();training=(total/count).item();assert np.isfinite(training+validation)
            if validation<best:
                best=validation;chosen=epoch;stale=0
                torch.save(dict(model=model.state_dict(),epoch=epoch,validation_nce=best),folder/'best.pt')
            else:stale+=1
            history.append(dict(epoch=epoch,train_nce=training,validation_nce=validation,seconds=time.monotonic()-start,image_weight_change=change_i,text_weight_change=change_t))
            pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
            torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),history=history,best=best,chosen=chosen,stale=stale,epoch=epoch,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),folder/'last.pt')
            print(kind,'EPOCH',epoch,'TRAIN',training,'VALIDATION',validation,'BEST',chosen,flush=True)
        model.load_state_dict(torch.load(folder/'best.pt',map_location='cpu',weights_only=True)['model'])
        result=test('after')
        (folder/'complete.json').write_text(json.dumps(dict(selected_epoch=chosen,epochs_completed=history[-1]['epoch'],validation_nce=best,after_macro_auc=result,cache_parity=checks),indent=2))
    del model,optimizer,scaler;torch.cuda.empty_cache()

if __name__=='__main__':
    (OUT/'protocol.json').write_text(json.dumps(dict(models=['CheXzero','BioViL v1.1'],training='both complete encoders and their original embedding projections; clean full unit embeddings',loss='same-disease 2x2 symmetric InfoNCE only',tau=TAU,optimizer='AdamW lr=1e-5 weight_decay=.01',max_epochs=EPOCHS,early_stop_patience=PATIENCE,selection='minimum validation InfoNCE including epoch0',effective_batch_pairs=BATCH,microbatch_pairs=MICRO,seed=0,train=int(sum(groups=='train')),validation=int(sum(groups=='validation')),test=len(source.IDS),cohort='results/analysis/nih_pn_orthogonal_infonce/cohort.npz',prompts='same cached Findings suggesting {disease} / No evidence of {disease}',sampling='uniform diseases; present/absent pairs sampled with replacement',evaluation='clean full NIH test; per-disease positive-minus-negative cosine; macro AUROC'),indent=2))
    for kind in ['chexzero','biovil']:run(kind)
    rows=[]
    for kind in ['chexzero','biovil']:
        for condition in ['before','after']:
            a=pd.read_csv(OUT/kind/f'{condition}_auroc.csv');a['model']=kind;a['condition']=condition;rows.append(a)
    result=pd.concat(rows,ignore_index=True);result.to_csv(OUT/'auroc.csv',index=False)
    print(result[result.disease=='macro'].to_string(index=False),flush=True)
