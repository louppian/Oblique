from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import gammaln, hyp0f1
from threadpoolctl import threadpool_limits
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'results/analysis/coco_cifar_direction_metrics'; OUT.mkdir(parents=True,exist_ok=True)
threadpool_limits(8)
CONDITIONS=[('CIFAR-10 CLIP L/14','cifar10_vitl14','vit-l-14'),('CIFAR-100 CLIP B/16','cifar100_vitb16','vit-b-16'),('COCO CLIP L/14','coco_val_vitl14_224','vit-l-14'),('COCO SigLIP B/16','coco_val_siglip_vitb16','vit-b-16-siglip')]
def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
def frechet(q):
    def objective(z):
        length=np.linalg.norm(z); m=z/length; c=np.clip(q@m,-1+1e-14,1-1e-14); theta=np.arccos(c)
        grad=-2*(theta/np.sqrt(1-c*c))@q/len(q)
        return np.mean(theta*theta),(grad-m*(grad@m))/length
    fits=[minimize(objective,start,jac=True,method='L-BFGS-B',options={'maxiter':1000,'ftol':1e-14,'gtol':1e-9}) for start in [unit(q.mean(0)),q[0],-q[0]]]
    best=min(fits,key=lambda fit:fit.fun); m=unit(best.x)
    return m,best,fits

rows=[]; samples=[]; diagnostics={}
for name,cache,model in CONDITIONS:
    a=np.load(ROOT/'cache/clip'/cache/'embeddings.npz'); x=unit(a['images'].astype(np.float64)); noise=unit(np.load(ROOT/'cache/clip'/('decomposition_noise_'+model)/'image_noise.npy').astype(np.float64))
    r=unit(x.mean(0)); b=unit(noise.mean(0)); e=unit(r-(r@b)*b); v=x-(x@b)[:,None]*b-(x@e)[:,None]*e; length=np.linalg.norm(v,axis=1)
    assert length.min()>1e-8
    q=v/length[:,None]; mean=q.mean(0); R=np.linalg.norm(mean); p=q.shape[1]-2; V=1-R*R
    assert np.max(np.abs(q@np.stack([r,b],axis=1)))<1e-10
    assert abs(np.mean(np.sum((q-mean)**2,axis=1))-V)<1e-12
    m,fit,fits=frechet(q); geo=np.arccos(np.clip(q@m,-1,1))**2
    knn=[]
    for start in range(0,len(q),512):
        batch=q[start:start+512]; sim=batch@q.T; sim[np.arange(len(batch)),start+np.arange(len(batch))]=-np.inf
        ids=np.argpartition(sim,-20,axis=1)[:,-20:]; center=q[ids].mean(1)
        E=1-np.take_along_axis(sim,ids,axis=1).mean(1); distance=.5*np.sum((batch-center)**2,axis=1); variance=.5*(1-np.sum(center*center,axis=1))
        assert np.max(abs(E-distance-variance))<1e-12
        knn.append(np.column_stack([E,distance,variance]))
    knn=np.concatenate(knn)
    def resultant(k): return k/p*hyp0f1(p/2+1,k*k/4)/hyp0f1(p/2,k*k/4)
    kappa=brentq(lambda k:resultant(k)-R,0,max(1,2*R*(p-R*R)/(1-R*R)))
    logC=gammaln(p/2)-np.log(2)-p/2*np.log(np.pi)-np.log(hyp0f1(p/2,kappa*kappa/4)); nll=-logC-kappa*(q@(mean/R))
    frame=pd.DataFrame({'condition':name,'row':np.arange(len(q)),'image_id':a['image_ids'] if 'image_ids' in a else np.arange(len(q)),'residual_norm':length,'frechet_angle_squared':geo,'E_k20':knn[:,0],'half_center_distance_squared':knn[:,1],'half_neighbor_variance':knn[:,2],'vmf_negative_log_density':nll})
    if 'labels' in a: frame['label']=a['labels']
    frame.to_csv(OUT/(cache+'_samples.csv'),index=False,float_format='%.10g'); samples.append(frame)
    np.savez(OUT/(cache+'_fixed_geometry.npz'),mean_direction=r,noise_direction=b,frechet_mean=m,vmf_mean=mean/R)
    rows.append(dict(condition=name,N=len(q),embedding_dimension=q.shape[1],residual_dimension=p,noise_N=len(noise),R=R,V_chord=V,V_geo=geo.mean(),E_k20=knn[:,0].mean(),half_center_distance_squared=knn[:,1].mean(),half_neighbor_variance=knn[:,2].mean(),vmf_kappa=kappa,vmf_mean_negative_log_density=nll.mean(),frechet_gradient_norm=np.linalg.norm(fit.jac),frechet_start_objective_spread=np.ptp([f.fun for f in fits])))
    diagnostics[name]=[dict(success=bool(f.success),message=str(f.message),objective=float(f.fun),gradient_norm=float(np.linalg.norm(f.jac)),iterations=int(f.nit)) for f in fits]
    print(name,json.dumps(rows[-1]),flush=True)

summary=pd.DataFrame(rows); summary.to_csv(OUT/'summary.csv',index=False,float_format='%.10g')
(OUT/'solver_diagnostics.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
(OUT/'protocol.txt').write_text('Frozen cached image encoders. Fixed per-condition mean directions match plane_residual.py; fixed noise directions reuse existing 1000-image independent RGB U(0,1) caches (224x224, SeedSequence([0,1101])). No encoder fitting.\nCIFAR-10/100: 10000 test images each. COCO: 5000 val2017 images per encoder. Image residual directions only.\nAll metrics describe the listed set. k=20, exact within-set nearest neighbors, self excluded. Each sample CSV contains E and its two half-weighted terms. CIFAR image_id is zero-based cache row; COCO uses original image ID.\nV_chord=1-||mean(q)||^2. V_geo is squared geodesic distance (radians squared) around a numerically optimized Frechet mean. Three solver initializations: normalized mean(q), q[0], -q[0]; best objective retained. Solver diagnostics record convergence; numerical solutions estimate the minimum.\nvMF is a single distribution fitted by maximum likelihood on S^(d-3), with ambient residual dimension p=d-2. Negative log density uses surface-area measure; larger values mean lower fitted density within the condition. Absolute density values depend on dimension.\nFixed mean/noise and fitted directional centers are saved in each geometry NPZ.\nChecks: residual orthogonality, chord variance identity, and samplewise E decomposition (absolute tolerance 1e-12).\n',encoding='utf-8')
plt.rcParams.update({'font.size':10}); fig,axes=plt.subplots(1,3,figsize=(15,4.5)); labels=summary.condition.str.replace(' CLIP','\nCLIP').str.replace(' SigLIP','\nSigLIP')
axes[0].bar(labels,summary.V_chord); axes[0].set(title='Direction variance',ylabel='1 - R²',ylim=(0,1.05))
axes[1].bar(labels,summary.V_geo); axes[1].set(title='Frechet variance',ylabel='Radians squared')
axes[2].bar(labels,summary.half_center_distance_squared,label='Half center distance squared'); axes[2].bar(labels,summary.half_neighbor_variance,bottom=summary.half_center_distance_squared,label='Half neighbor variance'); axes[2].set(title='Mean kNN E (k=20)',ylabel='Mean cosine distance'); axes[2].legend(fontsize=8)
for ax in axes:
    ax.tick_params(axis='x',labelsize=8)
fig.tight_layout(); fig.savefig(OUT/'summary.png',dpi=180); plt.close(fig)
