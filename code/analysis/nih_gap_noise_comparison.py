from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

threadpool_limits(8)
ROOT = Path(__file__).resolve().parents[2]
import sys
sys.path.insert(0,str(ROOT/'code'))
from data import nih
OUT = ROOT/'results/analysis/nih_gap_noise'
OUT.mkdir(exist_ok=True)
PATH = ROOT/'results/analysis/nih_noise_path'

def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)

def frame(x, n):
    r, b = unit(x.mean(0)), unit(n.mean(0))
    return r, b, np.stack([r, unit(b-(r@b)*r)], axis=1)

def angle(x, y):
    return float(np.degrees(np.arccos(np.clip(x@y, -1, 1))))

geometry, paths, checks = [], [], []
for model in ['chexzero', 'biovil']:
    cache = ROOT/'cache'/model/'nih_test'
    p = np.load(cache/'biovil_prompt14.npz')
    assert np.array_equal(p['image_ids'], nih.ids())
    x = unit((np.load(cache/'images.npy') if model == 'biovil' else np.load(cache/'embeddings.npz')['images']).astype(float))
    end = unit(np.load(PATH/f'{model}_1.npy').astype(float))
    t = unit(p['texts'][:14].astype(float))
    if model == 'biovil':
        bank = np.load(cache/'text.npz')
        bank, noise = unit(bank['unit'].astype(float)), unit(bank['noise'].astype(float))
    else:
        bank = unit(np.load(cache/'templates300.npz')['texts'].astype(float))
        noise = unit(np.load(cache/'random_token_noise300.npy').astype(float))
    _, singular, vectors = np.linalg.svd(t-t.mean(0), full_matrices=False)
    keep = singular**2/(singular**2).sum() > 1e-12
    g = t.mean(0)-x.mean(0)
    shift = g-(g@vectors[keep].T)@vectors[keep]
    assert np.max(abs((t-t.mean(0))@shift)) < 1e-10
    ri, bi, pi = frame(x, end[:1000])
    q0 = unit(x-x@pi@pi.T)
    qe = unit(end-end@pi@pi.T)
    i, j = np.triu_indices(14, 1)
    original = x@t.T-.5*(t*t).sum(1)
    original_delta = original[:,i]-original[:,j]
    for reference, source in [('bank300',bank), ('candidates14',t)]:
        rt0, bt0, pt0 = frame(source, noise)
        for condition, move in [('before',np.zeros_like(shift)), ('after',shift)]:
            tt = t-move
            rt, bt, pt = frame(source-move, noise-move)
            principal = np.degrees(np.arccos(np.clip(np.linalg.svd(pi.T@pt,compute_uv=False),0,1)))
            geometry.append(dict(model=model,reference=reference,condition=condition,rank=int(keep.sum()),
                candidate_mean_gap=np.linalg.norm(tt.mean(0)-x.mean(0)),reference_mean_gap=np.linalg.norm((source-move).mean(0)-x.mean(0)),
                image_mean_noise_angle=angle(ri,bi),text_mean_noise_angle=angle(rt,bt),
                image_text_mean_angle=angle(ri,rt),image_text_noise_angle=angle(bi,bt),
                image_mean_text_noise_angle=angle(ri,bt),image_noise_text_mean_angle=angle(bi,rt),
                text_mean_rotation=angle(rt0,rt),text_noise_rotation=angle(bt0,bt),
                plane_angle_min=principal[0],plane_angle_max=principal[1],shift_norm=np.linalg.norm(move)))
            vt = tt-tt@pt@pt.T
            qt = unit(vt)
            assert abs(vt@pt).max()<1e-10
            s0=q0@qt.T
            d0=s0[:,i]-s0[:,j]
            for level in [0,.25,.5,.75,.9,.99,1]:
                u=x if level==0 else unit(np.load(PATH/f'{model}_{level:g}.npy').astype(float))
                v=u-u@pi@pi.T
                q=unit(v)
                s=q@qt.T
                d=s[:,i]-s[:,j]
                raw=v@vt.T
                raw0=(x-x@pi@pi.T)@vt.T
                full=u@tt.T-.5*(tt*tt).sum(1)
                full_before=u@t.T-.5*(t*t).sum(1)
                err=np.max(abs((full[:,i]-full[:,j])-(full_before[:,i]-full_before[:,j])))
                assert err<1e-10
                paths.append(dict(model=model,reference=reference,condition=condition,level=level,
                    residual_cos_clean=np.einsum('nd,nd->n',q,q0).mean(),residual_cos_own_noise=np.einsum('nd,nd->n',q,qe).mean(),
                    residual_direction_margin_change_rms=np.sqrt(np.mean((d-d0)**2)),
                    residual_raw_margin_change_rms=np.sqrt(np.mean(((raw[:,i]-raw[:,j])-(raw0[:,i]-raw0[:,j]))**2)),
                    residual_pair_order_keep=np.mean((d>0)==(d0>0)),
                    full_margin_change_rms=np.sqrt(np.mean(((full[:,i]-full[:,j])-original_delta)**2)),
                    full_before_after_max_margin_error=err,
                    full_before_after_top1_keep=np.mean(full.argmax(1)==full_before.argmax(1))))
    checks.append(dict(model=model,N=len(x),rank=int(keep.sum()),candidate_orthogonality_error=float(abs((t-t.mean(0))@shift).max())))
pd.DataFrame(geometry).to_csv(OUT/'geometry.csv',index=False)
pd.DataFrame(paths).to_csv(OUT/'paths.csv',index=False)
(OUT/'protocol.json').write_text(json.dumps(dict(
    source='https://arxiv.org/html/2603.29080v2 section 4, exact orthogonal shift',
    shift='g=mean(14 positive texts)-mean(clean images); d=(I-VV^T)g; V centered candidate PCA numerical rank, explained variance >1e-12; t_after=t-d; eta=1',
    score='u dot t_after - ||t_after||^2/2; no post-translation normalization',
    inputs='NIH official test 25596; frozen CheXzero and BioViL; saved grayscale native-resolution uniform noise mixtures; same noise across levels/models',
    geometry='Image reference fixed clean mean and first 1000 pure-noise endpoint mean; text references bank300 (matches previous analysis) and candidates14 (matches gap population). Translate reference text AND random-token noise by same d. Normalize only mean vectors for angles. Each condition plane fixed across lambda.',
    residual='Project raw shifted texts onto own condition text plane, then normalize residual directions; image residuals fixed original image plane. Also report raw residual relative inner products.',
    comparison='91 positive-text pairs per image. Each condition lambda relative to its own clean residual scores; full score relative differences also checked before/after for all levels.',
    interpretation='Text-only translation leaves image noise trajectory unchanged. Plane principal angles are two angles, not a single 3D normal angle. Geometry under translated coordinates; no learned encoder update.',checks=checks),indent=2),encoding='utf-8')
print(pd.DataFrame(geometry).round(6).to_string(index=False))
print(pd.DataFrame(paths).query("reference == 'bank300'").round(6).to_string(index=False))
