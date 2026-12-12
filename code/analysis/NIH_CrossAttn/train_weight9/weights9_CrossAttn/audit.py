"""Audit the saved actual-label experiment: pair identity, score direction, loss and AUROC."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[5]; OUT=Path(__file__).resolve().parent
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural Thickening','Hernia','No Finding']
TERMS=[a+'_'+b for a in ['mean','noise','residual'] for b in ['mean','noise','residual']]
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)

def run():
    result=json.loads((OUT/'results.json').read_text()); previous=result['previous_scatter_experiment']; model=np.load(OUT/'model.npz');w=model['previous_weights'];frames=np.stack((model['previous_mean'],model['previous_noise']),axis=1)
    np.testing.assert_allclose(w,[previous['weights'][k] for k in TERMS],rtol=0,atol=0)
    allp=np.load(ROOT/'cache/carzero/nih_crossattn/pairs.npz'); oldp=np.load(ROOT/'cache/carzero/nih_crossattn_label_pairs/pairs.npz');meta=np.load(ROOT/'cache/carzero/nih/text.npz')
    assert np.array_equal(allp['texts'],oldp['texts']) and np.array_equal(allp['texts'],meta['texts'])
    ch=allp['choices'].reshape(-1,15,2); och=oldp['choices']
    assert np.all(meta['disease'][ch]==np.arange(15)[None,:,None]) and np.all(meta['polarity'][ch[:,:,0]]=='pos') and np.all(meta['polarity'][ch[:,:,1]]=='neg')
    assert np.all(meta['disease'][och]==oldp['disease'][:,None]) and np.all(meta['polarity'][och[:,0]]=='pos') and np.all(meta['polarity'][och[:,1]]=='neg')
    data=pd.read_csv(ROOT/'data/NIH/Data_Entry_2017.csv').set_index('Image Index');labels=data.loc[allp['ids'],'Finding Labels']; y=np.array([[n.replace(' ','_') in s.split('|') if n!='No Finding' else n in s.split('|') for n in NAMES] for s in labels],dtype=int)
    lookup={v:i for i,v in enumerate(allp['ids'])}; owner=np.array([lookup[v] for v in oldp['ids']]);assert np.all(y[owner,oldp['disease']]==1)
    official=set((ROOT/'data/NIH/test_list.txt').read_text().splitlines());selected=np.flatnonzero(np.isin(allp['ids'],list(official)));spl=np.load(ROOT/'cache/carzero/nih/alignment_split.npz');spllookup=dict(zip(spl['ids'],spl['split']));groups=np.array([spllookup[v] for v in oldp['ids']]);assert set(allp['ids'][selected])==official
    checks=dict(weight_source='previous_weights, actual-label 141537-pair model; not full-15-item model',label_order=True,prompt_order=True,all_training_actual_labels_present=True,official_test_images=len(selected),old_pairs=len(owner),score_check_max_error=0.)
    def score(a,b,verify=False):
        a=unit(np.array(a,dtype=float));b=unit(np.array(b,dtype=float));r1,b1=frames[0];r2,b2=frames[1];g1=r1@b1;g2=r2@b2;ar=a@r1;an=a@b1;br=b@r2;bn=b@b2;aa=(ar-g1*an)/(1-g1*g1);ab=(an-g1*ar)/(1-g1*g1);ba=(br-g2*bn)/(1-g2*g2);bb=(bn-g2*br)/(1-g2*g2);krr=r1@r2;krb=r1@b2;kbr=b1@r2;kbb=b1@b2
        t=np.empty((len(a),9));t[:,0]=aa*ba*krr;t[:,1]=aa*bb*krb;t[:,3]=ab*ba*kbr;t[:,4]=ab*bb*kbb;t[:,2]=aa*(b@r1-ba*krr-bb*krb);t[:,5]=ab*(b@b1-ba*kbr-bb*kbb);t[:,6]=ba*(a@r2-aa*krr-ab*kbr);t[:,7]=bb*(a@b2-aa*krb-ab*kbb);t[:,8]=np.einsum('nd,nd->n',a,b)-t[:,:8].sum(1)
        if verify:
            ap=[aa[:,None]*r1,ab[:,None]*b1];ap.append(a-ap[0]-ap[1]);bp=[ba[:,None]*r2,bb[:,None]*b2];bp.append(b-bp[0]-bp[1]);direct=np.stack([np.einsum('nd,nd->n',x,z) for x in ap for z in bp],1)
            checks['score_check_max_error']=max(checks['score_check_max_error'],float(np.max(np.abs(direct@w-t@w))));np.testing.assert_allclose(direct,t,atol=1e-12,rtol=1e-10)
        return np.column_stack((t.sum(1),t@w))
    a=np.load(ROOT/'cache/carzero/nih_crossattn_label_pairs/T2I.npy',mmap_mode='r');b=np.load(ROOT/'cache/carzero/nih_crossattn_label_pairs/I2T.npy',mmap_mode='r');old=[]
    for j in range(0,len(a),4096):old.append(score(a[j:j+4096],b[j:j+4096],verify=j==0))
    old=np.concatenate(old).reshape(-1,2,2);replay=[]
    for split in ['train','validation','test']:
        mask=groups==split
        for k,condition in enumerate(['original','learned']):
            margin=old[mask,0,k]-old[mask,1,k];record=dict(split=split,condition=condition,n=int(mask.sum()),accuracy=float(np.mean(margin>0)),pair_loss=float(np.logaddexp(0,-margin).mean()),margin_mean=float(margin.mean()));saved=next(v for v in previous['comparison'] if v['split']==split and v['condition']==condition)
            for metric in ['accuracy','pair_loss','margin_mean']:assert abs(record[metric]-saved[metric])<1e-10
            replay.append(record)
    fa=np.load(ROOT/'cache/carzero/nih_crossattn/T2I.npy',mmap_mode='r');fb=np.load(ROOT/'cache/carzero/nih_crossattn/I2T.npy',mmap_mode='r');scores=[]
    for j in range(0,len(selected),128):
        ix=(selected[j:j+128,None]*30+np.arange(30)).ravel();scores.append(score(fa[ix],fb[ix],verify=j==0).reshape(-1,15,2,2))
    scores=np.concatenate(scores);yt=y[selected];metrics=[];details=[];independent_error=0.
    for method in [0,1]:
        for d in range(14):
            s=scores[:,d,:,method];delta=s[:,0]-s[:,1];target=yt[:,d];pos=target==1
            aucs=dict(POS=roc_auc_score(target,s[:,0]),NEG=roc_auc_score(1-target,s[:,1]),PNC=roc_auc_score(target,delta/2))
            # Mann-Whitney rank implementation independently checks sklearn and label orientation.
            rank=rankdata(delta);n1=pos.sum();n0=(~pos).sum();check=(rank[pos].sum()-n1*(n1+1)/2)/(n1*n0);independent_error=max(independent_error,abs(check-aucs['PNC']))
            assert abs(roc_auc_score(target,s[:,1])+aucs['NEG']-1)<1e-12
            assert abs(roc_auc_score(target,delta)-aucs['PNC'])<1e-12
            details.append(dict(condition=['original','learned'][method],disease=NAMES[d],**aucs,present_positive_choice=float(np.mean(delta[pos]>0)),absent_positive_choice=float(np.mean(delta[~pos]>0)),present_margin_mean=float(delta[pos].mean()),absent_margin_mean=float(delta[~pos].mean()),present_pos_score=float(s[pos,0].mean()),absent_pos_score=float(s[~pos,0].mean()),present_neg_score=float(s[pos,1].mean()),absent_neg_score=float(s[~pos,1].mean())))
        selected_details=details[-14:];dm=scores[:,:14,0,method]-scores[:,:14,1,method];truth=yt[:,:14]>0
        metrics.append(dict(condition=['original','learned'][method],**{k:float(np.mean([r[k] for r in selected_details])) for k in ['POS','NEG','PNC','present_positive_choice','absent_positive_choice','present_margin_mean','absent_margin_mean']},micro_present_positive_choice=float(np.mean(dm[truth]>0)),micro_absent_positive_choice=float(np.mean(dm[~truth]>0))))
    for k in ['POS','NEG','PNC']:assert abs(metrics[1][k]-previous['auc_evaluation']['macro'][k])<1e-12
    # Same image and identical prompt in both independently generated caches.
    matched=[];old_indices=np.flatnonzero(groups=='test')
    for i in old_indices:
        for polarity in [0,1]:
            d=int(oldp['disease'][i]);o=owner[i]
            if och[i,polarity]==ch[o,d,polarity]:matched.append((i*2+polarity,o*30+d*2+polarity))
    matched=np.array(matched);cache_error=0.
    for j in range(0,len(matched),2048):
        ix=matched[j:j+2048]
        cache_error=max(cache_error,float(np.max(np.abs(a[ix[:,0]]-fa[ix[:,1]]))),float(np.max(np.abs(b[ix[:,0]]-fb[ix[:,1]]))))
    assert cache_error<1e-4
    checks.update(independent_rank_auc_max_error=float(independent_error),identical_image_prompt_matches=len(matched),cache_max_abs_difference=cache_error,training_vs_eval_same_prompt_pair_fraction=float(np.mean(np.all(och[old_indices]==ch[owner[old_indices],oldp['disease'][old_indices]],axis=1))),NEG_direction='AUC(1-y,S-)',POS_direction='AUC(y,S+)',PNC_direction='AUC(y,(S+-S-)/2)')
    # Keep every original actual-label test prompt/score, extending only absent cases.
    aligned=scores.copy(); local={o:i for i,o in enumerate(selected)}
    for i in old_indices:aligned[local[owner[i]],oldp['disease'][i]]=old[i]
    aligned_metrics=[]
    for method in [0,1]:
        values=[]
        for d in range(14):
            s=aligned[:,d,:,method];target=yt[:,d]
            values.append([roc_auc_score(target,s[:,0]),roc_auc_score(1-target,s[:,1]),roc_auc_score(target,(s[:,0]-s[:,1])/2)])
        aligned_metrics.append(dict(condition=['original','learned'][method],**dict(zip(['POS','NEG','PNC'],np.mean(values,axis=0)))))
    audit=dict(checks=checks,replayed_original_experiment=replay,all_test_summary=metrics,disease=details,original_actual_label_prompts_preserved_auc=aligned_metrics)
    result['previous_scatter_experiment']['audit']=audit;(OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(checks,indent=2));print(pd.DataFrame(metrics).to_string(index=False));print('Original actual-label prompts preserved:',pd.DataFrame(aligned_metrics).to_string(index=False));print(pd.DataFrame([r for r in details if r['condition']=='learned']).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=4):run()
