"""Original checkpoints, all 300 templates including No Finding."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(8)
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/analysis/nih_base_sample_plane_gap300';OUT.mkdir(exist_ok=True)
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia','No Finding']
import sys
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/utils')]
from data import nih
from data.nih_cache import load as load_nih_cache
from utils.sample_geometry import unit,plane
IDS=nih.ids();Y=nih.labels(IDS)

def rms(x):return float(np.sqrt(np.mean(x*x)))
rows=[];classes=[];angles=[];prompts=[];alignment=[]
for model in ['chexzero','biovil']:
    cache=ROOT/f'cache/{model}/nih_test'
    loaded=load_nih_cache(model);bank={'prompts':loaded['prompts']}
    t=unit(loaded['texts'].astype(float));tn=unit(loaded['text_noise'].astype(float));x0=unit(loaded['images'].astype(float))
    assert len(t)==300 and str(bank['prompts'][140])=='There is no finding.' and str(bank['prompts'][290])=='There is a finding.'
    for j,s in enumerate(bank['prompts']):prompts.append(dict(model=model,index=j,disease=NAMES[(j%150)//10],template=(j%10)+1,polarity='positive' if j<150 else 'negative',text=str(s)))
    if model=='chexzero':reference_prompts=bank['prompts'].copy()
    else:assert np.array_equal(reference_prompts,bank['prompts'])
    end=unit(loaded['endpoint'].astype(float));mui,mut=x0.mean(0),t.mean(0);ri,rt=unit(mui),unit(mut);bi,bt=unit(end[:1000].mean(0)),unit(tn.mean(0))
    qi=np.stack([ri,unit(bi-(bi@ri)*ri)],1);qt=np.stack([rt,unit(bt-(bt@rt)*rt)],1);vt=t-(t@qt)@qt.T
    ta,tb=plane(t,mut,bt);g=ri@bi;ni=unit(end-(end@qi)@qi.T)
    dt=t[:150]-t[150:];dvt=vt[:150]-vt[150:]
    for level in [0,.25,.5,.75,.9,.99,1]:
        x=x0 if level==0 else unit(np.load(ROOT/f'results/analysis/nih_noise_path/{model}_{level:g}.npy').astype(float));c,n=x@ri,x@bi;alpha=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g);v=x-alpha[:,None]*ri-beta[:,None]*bi;qv=unit(v)
        full=x@t.T;res=v@vt.T;cosres=qv@unit(vt).T;ia,ib=plane(x,mui,bi);total=np.zeros((300,2))
        for start in range(0,len(x),1024):
            a,b=ia[start:start+1024],ib[start:start+1024]
            h=np.stack([a@ta.T,a@tb.T,b@ta.T,b@tb.T],-1).reshape(len(a),300,2,2)
            total+=np.degrees(np.arccos(np.clip(np.linalg.svd(h,compute_uv=False),0,1))).sum(0)
        total/=len(x)
        for j in range(300):angles.append(dict(model=model,level=level,disease=NAMES[(j%150)//10],template=j%10+1,polarity='positive' if j<150 else 'negative',angle_min=total[j,0],angle_max=total[j,1]))
        for mode,difference,rdifference in [('template',dt,dvt),('ensemble',dt.reshape(15,10,-1).mean(1),dvt.reshape(15,10,-1).mean(1))]:
            margin=x@difference.T;rr=v@rdifference.T;mean=alpha[:,None]*(ri@difference.T);noise=beta[:,None]*(bi@difference.T);vr=v@difference.T
            assert np.max(abs(margin-mean-noise-vr))<1e-10
            if mode=='ensemble':assert np.max(abs(margin-(full[:,:150]-full[:,150:]).reshape(len(x),15,10).mean(2)))<1e-10
            energy=((ia@difference.T)**2+(ib@difference.T)**2)/np.sum(difference*difference,axis=1)
            cv=qv@unit(difference).T;cr=qv@unit(rdifference).T;gn=bi@difference.T
            if level==0 and mode=='ensemble':
                original=x@unit(difference).T
                for d,name in enumerate(NAMES):
                    record=dict(model=model,disease=name)
                    for label,values in [('original',original),('image_residual',cv),('both_residual',cr)]:
                        positive=values[Y[:,d],d].mean();negative=values[~Y[:,d],d].mean()
                        record.update({f'{label}_positive_cos':positive,f'{label}_negative_cos':negative,f'{label}_difference':positive-negative})
                    alignment.append(record)
            rows.append(dict(model=model,level=level,mode=mode,alpha_mean=alpha.mean(),beta_mean=beta.mean(),sample_angle_min=total[:,0].mean(),sample_angle_max=total[:,1].mean(),full_cos_mean=full.mean(),residual_cos_mean=cosres.mean(),full_gt_residual_cos=np.mean(full>cosres),common_score_mean=(full-res).mean(),full_margin_rms=rms(margin),mean_margin_rms=rms(mean),noise_margin_rms=rms(noise),image_residual_margin_rms=rms(vr),both_residual_margin_rms=rms(rr),plane_involving_margin_rms=rms(margin-rr),noise_direction_preference_agreement=np.mean((margin>0)==(gn>0)),sample_plane_difference_energy=energy.mean(),residual_cos_own_noise=np.mean(np.sum(qv*ni,axis=1))))
            for j in range(len(difference)):
                d=j//10 if mode=='template' else j
                classes.append(dict(model=model,level=level,mode=mode,disease=NAMES[d],template=j%10+1 if mode=='template' else 0,noise_preference=gn[j],positive_choice_rate=np.mean(margin[:,j]>0),margin_mean=margin[:,j].mean(),mean_term_mean=mean[:,j].mean(),noise_term_mean=noise[:,j].mean(),image_residual_term_mean=vr[:,j].mean(),both_residual_term_mean=rr[:,j].mean(),fixed_plane_difference_energy=np.sum((difference[j]@qi)**2)/np.sum(difference[j]**2),sample_plane_difference_energy=energy[:,j].mean(),positive_v_difference_cos=cv[Y[:,d],j].mean(),negative_v_difference_cos=cv[~Y[:,d],j].mean(),positive_v_residual_difference_cos=cr[Y[:,d],j].mean(),negative_v_residual_difference_cos=cr[~Y[:,d],j].mean()))
        print(model,'level',level,'complete',flush=True)
    for name,content in [('summary',rows),('per_disease',classes),('sample_plane_angles',angles),('prompts',prompts),('original_vs_residual_alignment',alignment)]:pd.DataFrame(content).to_csv(OUT/f'{name}.csv',index=False)
(OUT/'protocol.json').write_text(json.dumps(dict(weights='original pretrained CheXzero and BioViL',images=len(IDS),items=NAMES,prompts='15 items x positive/negative x10 existing matched templates =300; identical strings across models',no_finding='positive means no finding/absence of abnormal findings; negative means a finding/presence of abnormal findings',ensemble='arithmetic mean of10 matched positive-minus-negative cosine scores; no renormalization of averaged embeddings',planes='span{u-mu,u-b}, unnormalized mean of unit reference outputs; image mean from entire clean test; text mean from all300; fixed across noise levels',noise='same native grayscale uniform paths and same300 random-token noise; image reference first1000 endpoints',scope='same previous sample-plane, common-score, PN decomposition and noise-preference analysis expanded to all templates'),indent=2))
protocol=json.loads((OUT/'protocol.json').read_text())
protocol['text_noise']='300 raw prompts including punctuation -> each model tokenizer -> preserve token lengths, special tokens and padding -> iid uniform body vocabulary, seed 0; corrected BioViL noise cache'
protocol['text_noise_concentration']={name:float(np.linalg.norm(unit(load_nih_cache(name)['text_noise'].astype(float)).mean(0))) for name in ['chexzero','biovil']}
(OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
print(pd.DataFrame(rows).query("mode=='ensemble'").round(6).to_string(index=False),flush=True)
