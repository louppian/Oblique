"""V4 pilot: NIH clean geometry, MIMIC 13 finding normals, MIMIC Test observations."""
from pathlib import Path
import sys,time
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'code'))
from dataset import *
import geometry as g, section_common as sc
import section54_rankings as rank, section55_generalization as gen, section57_classification as clf
from utils.embedding_cache import EmbeddingCache,build_texts
import pandas as pd
import torch
target='mimic_test'
start=time.monotonic()
def log(*args):print(round(time.monotonic()-start),'s',*args,flush=True)
class Pilot(EmbeddingCache):
    def __init__(self,m):
        super().__init__(m)
        self.root=out/'cache'/m
def fit(m):
    c=Pilot(m)
    src=EmbeddingCache(m)
    file=c.root/'nih_planes_mimic13.npz'
    if file.exists():return
    words=prompts(target)
    log('text',m)
    build_texts(m,words,c.root/'text'/target/'embeddings.npy')
    t=g.unit(c.text(target).astype(float)).reshape(2,14,10,-1)
    h=g.unit((t[0]-t[1]).mean(1)[:-1])
    x=g.unit(src.image('nih_test').astype(float))
    assert len(x)==25596
    b=g.unit(np.stack([g.unit(src.image_only_noise(k).astype(float)).mean(0) for k in g.REFS]))
    rng=np.random.default_rng(np.random.SeedSequence(0,spawn_key=(MODELS.index(m),)))
    directions=np.vstack([b,g.unit(rng.normal(size=(100,x.shape[1])))])
    scores,local=g.estimate(x,directions,h)
    np.savez(file,mu=x.mean(0),directions=directions,mimic_test_h=h,mimic_test_scores=scores,
             mimic_test_ranks=g.rankdata(-scores,axis=-1),mimic_test_local=local,names=MIMIC)
    log('NIH scores',m)
def frozen(c):
    with np.load(c.root/'nih_planes_mimic13.npz') as z:return dict(z)
sc.EmbeddingCache=Pilot
sc.ROOT=gen.ROOT=out
sc.load=frozen

torch.set_num_threads(2)

def run():
    for m in MODELS:fit(m)
    for m in MODELS:
        c=Pilot(m)
        assert c.image(target).shape[0]==3403
        assert frozen(c)['names'].tolist()==MIMIC
    observed=clf.run(target)
    rank.run(target,observed)
    gen.run(target)
    metrics=pd.read_csv(out/'results/mimic_test/metrics.csv')
    assert len(metrics)==450
    summary=metrics.groupby('method').agg(rho=('rho','median'),overlap=('overlap','mean'))
    summary.to_csv(out/'summary.csv')
    log('FINISHED',summary)

if __name__=='__main__':run()
