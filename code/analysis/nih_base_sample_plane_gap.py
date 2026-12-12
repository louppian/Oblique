"""Original checkpoints: user-defined sample planes and PN noise preference."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
threadpool_limits(8)
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/analysis/nih_base_sample_plane_gap';OUT.mkdir(exist_ok=True)
NAMES=['Atelectasis','Cardiomegaly','Effusion','Infiltration','Mass','Nodule','Pneumonia','Pneumothorax','Consolidation','Edema','Emphysema','Fibrosis','Pleural_Thickening','Hernia']
import sys
sys.path[:0]=[str(ROOT/'code'),str(ROOT/'code/utils')]
from data.nih_cache import load as load_nih_cache
from utils.sample_geometry import unit,plane

def rms(x):return float(np.sqrt(np.mean(x*x)))
rows=[];classes=[];angles=[]
for model in ['chexzero','biovil']:
    cache=ROOT/f'cache/{model}/nih_test';p=np.load(cache/'biovil_prompt14.npz');t=unit(p['texts'].astype(float));y=p['labels'].astype(bool)
    loaded=load_nih_cache(model);x0=unit(loaded['images'].astype(float));end=unit(loaded['endpoint'].astype(float))
    tb,tn=unit(loaded['texts'].astype(float)),unit(loaded['text_noise'].astype(float))
    mui,mut=x0.mean(0),tb.mean(0);ri,rt=unit(mui),unit(mut);bi,bt=unit(end[:1000].mean(0)),unit(tn.mean(0))
    qi=np.stack([ri,unit(bi-(bi@ri)*ri)],1);qt=np.stack([rt,unit(bt-(bt@rt)*rt)],1)
    vt=t-(t@qt)@qt.T;dt=t[:14]-t[14:];dvt=vt[:14]-vt[14:]
    ta,tbplane=plane(t,mut,bt);g=ri@bi;gnoise=bi@dt.T;gmean=ri@dt.T
    ni=end-(end@qi)@qi.T
    for level in [0,.25,.5,.75,.9,.99,1]:
        x=x0 if level==0 else unit(np.load(ROOT/f'results/analysis/nih_noise_path/{model}_{level:g}.npy').astype(float))
        c,n=x@ri,x@bi;alpha=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g);v=x-alpha[:,None]*ri-beta[:,None]*bi
        full=x@t.T;res=v@vt.T;cosres=unit(v)@unit(vt).T
        margin=full[:,:14]-full[:,14:];rr=res[:,:14]-res[:,14:];mean=alpha[:,None]*gmean;noise=beta[:,None]*gnoise;vr=v@dt.T
        assert np.max(abs(margin-mean-noise-vr))<1e-10
        ia,ib=plane(x,mui,bi)
        h=np.stack([ia@ta.T,ia@tbplane.T,ib@ta.T,ib@tbplane.T],-1).reshape(len(x),28,2,2)
        theta=np.degrees(np.arccos(np.clip(np.linalg.svd(h,compute_uv=False),0,1)))
        for j in range(28):
            angles.append(dict(model=model,level=level,disease=NAMES[j%14],polarity='positive' if j<14 else 'negative',angle_min_mean=theta[:,j,0].mean(),angle_max_mean=theta[:,j,1].mean()))
        energy=((ia@dt.T)**2+(ib@dt.T)**2)/np.sum(dt*dt,axis=1)
        rows.append(dict(model=model,level=level,alpha_mean=alpha.mean(),beta_mean=beta.mean(),sample_angle_min=theta[:,:,0].mean(),sample_angle_max=theta[:,:,1].mean(),sample_angle_min_median=np.median(theta[:,:,0]),sample_angle_max_median=np.median(theta[:,:,1]),full_cos_mean=full.mean(),residual_cos_mean=cosres.mean(),full_gt_residual_cos=np.mean(full>cosres),common_score_mean=(full-res).mean(),full_margin_rms=rms(margin),mean_margin_rms=rms(mean),noise_margin_rms=rms(noise),image_residual_margin_rms=rms(vr),both_residual_margin_rms=rms(rr),plane_involving_margin_rms=rms(margin-rr),noise_direction_preference_agreement=np.mean((margin>0)==(gnoise>0)),mean_reference_preference_agreement=np.mean((margin>0)==(gmean>0)),noise_endpoint_mean_margin_rms=rms(margin.mean(0)),sample_plane_difference_energy=energy.mean(),residual_cos_own_noise=np.mean(np.sum(unit(v)*unit(ni),axis=1))))
        for d,name in enumerate(NAMES):
            cv=unit(v)@unit(dt[d]);cr=unit(v)@unit(dvt[d]);gp=(np.linalg.norm(dt[d]@qi)/np.linalg.norm(dt[d]))**2
            classes.append(dict(model=model,level=level,disease=name,noise_preference=gnoise[d],mean_preference=gmean[d],positive_choice_rate=np.mean(margin[:,d]>0),margin_mean=margin[:,d].mean(),mean_term_mean=mean[:,d].mean(),noise_term_mean=noise[:,d].mean(),residual_term_mean=vr[:,d].mean(),both_residual_term_mean=rr[:,d].mean(),fixed_plane_difference_energy=gp,sample_plane_difference_energy=energy[:,d].mean(),positive_v_difference_cos=cv[y[:,d]].mean(),negative_v_difference_cos=cv[~y[:,d]].mean(),positive_v_residual_difference_cos=cr[y[:,d]].mean(),negative_v_residual_difference_cos=cr[~y[:,d]].mean()))
    print(model,'done',flush=True)
pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False);pd.DataFrame(classes).to_csv(OUT/'per_disease.csv',index=False);pd.DataFrame(angles).to_csv(OUT/'sample_plane_angles.csv',index=False)
(OUT/'protocol.json').write_text(json.dumps(dict(weights='original pretrained CheXzero and BioViL; no learned maps or fine-tuned weights',images=25596,texts='same14 positive and14 negative prompts; reference means from300 templates',plane='span{u_M-mu_M,u_M-b_M}; mu is unnormalized mean of unit outputs, b is unit mean noise direction',image_noise='native grayscale uniform, original saved paths; reference first1000 endpoints',text_noise='same original300 token-noise outputs',angles='two principal angles for each image and each of28 text sample planes',noise_preference='sign of b_I dot (t_positive-t_negative); compare with full positive-minus-negative score',residual='original fixed mean-noise reference decomposition; distinct from the user-defined sample plane'),indent=2))
print(pd.DataFrame(rows).round(6).to_string(index=False),flush=True)
