from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

threadpool_limits(8)
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/analysis/nih_noise_path'

def unit(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)

def plane(x, noise):
    r, b = unit(x.mean(0)), unit(noise.mean(0))
    return np.stack([r, unit(b-(r@b)*r)], axis=1)

rows = []
for model in ['chexzero', 'biovil']:
    cache = ROOT/'cache'/model/'nih_test'
    p = np.load(cache/'biovil_prompt14.npz')
    assert np.array_equal(p['image_ids'], np.array((ROOT/'data/NIH/test_list.txt').read_text().splitlines()))
    clean = unit((np.load(cache/'images.npy') if model == 'biovil' else np.load(cache/'embeddings.npz')['images']).astype(float))
    end = unit(np.load(OUT/f'{model}_1.npy').astype(float))
    bi = plane(clean, end[:1000])
    if model == 'biovil':
        bank = np.load(cache/'text.npz')
        bt = plane(unit(bank['unit'].astype(float)), unit(bank['noise'].astype(float)))
    else:
        bt = plane(unit(np.load(cache/'templates300.npz')['texts'].astype(float)), unit(np.load(cache/'random_token_noise300.npy').astype(float)))
    t = unit(p['texts'][:14].astype(float))
    qt = unit(t-t@bt@bt.T)
    v0, ve = clean-clean@bi@bi.T, end-end@bi@bi.T
    q0, qe = unit(v0), unit(ve)
    s0 = q0@qt.T
    i, j = np.triu_indices(14, 1)
    d0 = s0[:, i]-s0[:, j]
    full0 = clean@t.T
    winner = s0.argmax(1)
    ix = np.arange(len(clean))
    for level in [0, .25, .5, .75, .9, .99, 1]:
        u = clean if level == 0 else unit(np.load(OUT/f'{model}_{level:g}.npy').astype(float))
        v = u-u@bi@bi.T
        assert max(abs(v@bi).max(), abs(v+(u@bi@bi.T)-u).max()) < 1e-10
        q = unit(v)
        s = q@qt.T
        d = s[:, i]-s[:, j]
        full = u@t.T
        rows.append(dict(model=model, level=level, n=len(u), residual_length=np.linalg.norm(v, axis=1).mean(),
            cos_clean=np.einsum('nd,nd->n',q,q0).mean(), cos_own_noise=np.einsum('nd,nd->n',q,qe).mean(),
            residual_pair_order_keep=np.mean((d>0)==(d0>0)), residual_top1_keep=np.mean(s.argmax(1)==winner),
            residual_relative_score_change_rms=np.sqrt(np.mean((d-d0)**2)),
            clean_winner_mean_margin=np.mean((14*s[ix,winner]-s.sum(1))/13),
            full_pair_order_keep=np.mean((full[:,i]>full[:,j])==(full0[:,i]>full0[:,j]))))

df = pd.DataFrame(rows)
df.to_csv(OUT/'residual_noise_comparison.csv', index=False)
(OUT/'residual_noise_comparison_protocol.json').write_text(json.dumps(dict(
    images=25596, models=['CheXzero original single checkpoint','BioViL v1.1'],
    inputs='Existing native-resolution grayscale uniform-noise paths; same realization per image across levels/models; frozen encoders',
    references='Fixed clean-image mean; first 1000 pure-noise endpoints for image noise mean; existing 300-prompt text mean and random-token noise',
    text='14 positive Findings suggesting {disease} prompts; first 14 embeddings in biovil_prompt14.npz',
    score='q_I(lambda)^T q_T; each modality uses its own fixed mean-noise plane; normalized residual directions',
    pairs='All 91 unordered positive-text pairs per image, 2329236 comparisons per level; order compared with clean same-model residual scores',
    endpoint='Each image compared with residual of its own sampled pure-noise output; no assumed monotonic direction path',
    checks='Official test IDs equal; residual orthogonality and reconstruction error below 1e-10',
    scope='Descriptive recomputation from saved embeddings; no label-based accuracy, no training loss evaluation'
), indent=2), encoding='utf-8')
print(df.round(6).to_string(index=False))
