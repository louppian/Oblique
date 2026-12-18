from pathlib import Path
import sys,time
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent/'code'))
from dataset import MODELS,cohort,patients
from geometry import PATHS
from utils.embedding_cache import EmbeddingCache
from utils.preprocess import read_batch
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import build_paths as build
import torch
class Pilot(EmbeddingCache):
    def __init__(self,model):
        super().__init__(model)
        self.root=out/'cache'/model
class Row:
    def __init__(self,row):self.raw=read_batch([row],'L')[0]
    def open_image(self):return Image.fromarray(self.raw)
build.EmbeddingCache=Pilot
build.BATCH=32
torch.set_num_threads(2)
start=time.monotonic()
def log(*args):print(round(time.monotonic()-start),'s',*args,flush=True)
ids,y,rows=cohort('mimic_test')
pid=patients(ids)
with ThreadPoolExecutor(8) as pool:raw=list(pool.map(Row,rows))
log('decoded',len(raw))
schedule=build.schedule
for kind in ['clean',*PATHS]:
    def selected(c,d,size):
        for p,k,l in schedule(c,d,size):
            if (k if l else 'clean')==kind:yield p,k,l
    build.schedule=selected
    log('start',kind)
    build.build(MODELS,'mimic_test',ids,y,raw,pid)
    log('done',kind)
log('FINISHED')


