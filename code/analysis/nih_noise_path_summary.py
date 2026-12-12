from pathlib import Path
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
threadpool_limits(8)
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/analysis/nih_noise_path'
def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)

def summarize(kind):
    cache=ROOT/'cache'/kind/'nih_test';fixed=np.load(OUT/f'{kind}_fixed.npz');p=np.load(cache/'biovil_prompt14.npz')
    clean=unit((np.load(cache/'images.npy') if kind=='biovil' else np.load(cache/'embeddings.npz')['images']).astype(float))
    end=unit(np.load(OUT/f'{kind}_1.npy').astype(float));r=fixed['r'];old_b=fixed['b'];b=unit(end[:1000].mean(0));g=r@b
    t=unit(p['texts'].astype(float));delta=t[:14]-t[14:];basis=np.stack([r,(b-g*r)/np.sqrt(1-g*g)],axis=1)
    if kind=='biovil':tc=np.load(cache/'text.npz');tu=tc['unit'];tn=tc['noise']
    else:tu=np.load(cache/'templates300.npz')['texts'];tn=np.load(cache/'random_token_noise300.npy')
    tr=unit(unit(tu.astype(float)).mean(0));tb=unit(unit(tn.astype(float)).mean(0));tg=tr@tb
    tbase=np.stack([tr,(tb-tg*tr)/np.sqrt(1-tg*tg)],axis=1);dp=delta@tbase@tbase.T;dv=delta-dp
    base=clean@delta.T;posbase=clean@t[:14].T;order=np.argsort(posbase,axis=1);pair=t[order[:,-1]]-t[order[:,-2]]
    def decompose(u):
        c=u@r;n=u@b;a=(c-g*n)/(1-g*g);bt=(n-g*c)/(1-g*g);v=u-a[:,None]*r-bt[:,None]*b
        return a,bt,v,np.stack([a[:,None]*(r@delta.T),bt[:,None]*(b@delta.T),v@delta.T])
    a0,b0,v0,z0=decompose(clean);q0=unit(v0);l0=np.linalg.norm(v0,axis=1);rows=[]
    for level in fixed['levels']:
        u=clean if level==0 else unit(np.load(OUT/f'{kind}_{level:g}.npy').astype(float));a,bt,v,z=decompose(u);length=np.linalg.norm(v,axis=1);score=z.sum(0)
        assert np.max(abs(score-u@delta.T))<1e-10 and max(abs(v@r).max(),abs(v@b).max())<1e-10
        c=u@r;n=u@b;s=np.degrees(np.arctan2((c-g*n)/np.sqrt(1-g*g),n));h=(1+a-bt)/2
        row={'level':float(level),'R':float(np.linalg.norm(u.mean(0))),'cos_noise':float(n.mean()),'cos_own_endpoint':float(np.einsum('ij,ij->i',u,end).mean()),'residual_direction_cos_clean':float(np.einsum('ij,ij->i',unit(v),q0).mean()),'macro_auc':float(roc_auc_score(p['labels'],score,average='macro')),'residual_only_auc':float(roc_auc_score(p['labels'],z[2],average='macro')),'sign_keep':float(((score>=0)==(base>=0)).mean()),'positive_top1_keep':float((np.argmax(u@t[:14].T,axis=1)==order[:,-1]).mean()),'original_top2_pair_keep':float((np.einsum('ij,ij->i',u,pair)>0).mean()),'score_change_rms':float(np.sqrt(np.mean((score-base)**2)))}
        for name,x in [('alpha',a),('beta',bt),('residual',length),('c',c),('noise_cos',n),('C',np.linalg.norm(clean.mean(0))*c),('h',h),('angle',s)]:row[name]=[float(x.mean()),float(x.std())]
        mv=np.linalg.norm(v.mean(0));row.update(mean_residual=float(mv),kappa=float(mv/length.mean()),V=float(1-(mv/length.mean())**2),variance=float(np.mean(length**2)-mv**2))
        row.update(correlation=float(np.corrcoef(s,length)[0,1]),corr_noise_residual=float(np.corrcoef(n,length)[0,1]),corr_beta_c=float(np.corrcoef(bt,c)[0,1]))
        for j,name in enumerate(['mean','noise','residual']):
            dz=z[j]-z0[j];row[name+'_term_rms']=float(np.sqrt(np.mean(z[j]**2)));row[name+'_change_rms']=float(np.sqrt(np.mean(dz**2)))
        length_change=(length-l0)[:,None]*(q0@delta.T);direction_change=(v-length[:,None]*q0)@delta.T
        assert np.max(abs(length_change+direction_change-(z[2]-z0[2])))<1e-10
        row['residual_length_change_rms']=float(np.sqrt(np.mean(length_change**2)));row['residual_direction_change_rms']=float(np.sqrt(np.mean(direction_change**2)))
        four=[(u-v)@dp.T,(u-v)@dv.T,v@dp.T,v@dv.T]
        assert np.max(abs(sum(four)-score))<1e-10
        for name,term in zip(['plane_plane','plane_residual','residual_plane','residual_residual'],four):row[name+'_rms']=float(np.sqrt(np.mean(term**2)))
        rows.append(row)
    result={'model':kind,'reference':'r from clean full test; b from first 1000 native-resolution pure-noise endpoints; both fixed for all levels','N':len(clean),'gamma':float(g),'theta':float(np.degrees(np.arccos(g))),'noise_R':float(np.linalg.norm(end[:1000].mean(0))),'old_vs_matched_noise_cos':float(old_b@b),'boundary_plane_energy':((np.linalg.norm(delta@basis,axis=1)/np.linalg.norm(delta,axis=1))**2).tolist(),'boundary_noise_cos':((delta@b)/np.linalg.norm(delta,axis=1)).tolist(),'rows':rows}
    result['protocol']={'input':'native-resolution grayscale image; (1-lambda)*image+lambda*uniform(0,255); official model preprocessing afterwards','noise_seed':'numpy SeedSequence([0, official_test_row_index, 2026]); same realization across levels and models','encoder':'frozen; CheXzero official single checkpoint; original BioViL v1.1','text':'14 diseases, Findings suggesting {disease} / No evidence of {disease}; fixed normalized embeddings','text_plane':'fixed original 300-prompt mean and length-matched random-token noise','reference_noise':'first 1000 pure-noise endpoints at native resolution, fixed across all levels','old_reference':'previous 224px-noise plane results separately retained in *_summary.json','checks':'clean cache cosine > .9999; residual orthogonality and score decomposition reconstruction error < 1e-10','scope':'one fixed noise realization per image; entire official NIH test 25596 images'}
    result.update(arc=float(np.arccos(g)),phi=float(np.degrees(np.arccos(r@unit(r-b)))),cross_angles=np.degrees(np.arccos(np.clip(np.stack([r,b,unit(r-b)])@np.stack([tr,tb,unit(tr-tb)]).T,-1,1))).tolist())
    (OUT/f'{kind}_matched_summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':
    for kind in ['chexzero','biovil']:summarize(kind)
