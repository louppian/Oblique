from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
sys.path.insert(0,str(ROOT/'code/utils'))
from three_term_decomposition import run
sys.path.insert(0,str(ROOT/'code'))
from data.nih import prompts300
from models.clip import load as load_clip

def main():
    import torch,open_clip
    torch.set_num_threads(8)
    path=ROOT/'cache/clip/nih_test_vitl14_224/embeddings.npz'
    if not path.exists():
        from comparison.compare import main as extract
        extract()
    arrays=dict(np.load(path))
    prompts=prompts300()
    if 'texts' not in arrays or arrays['prompts'].tolist()!=prompts:
        assert len(prompts)==300
        model,_,tokenizer=load_clip('ViT-L-14');model.requires_grad_(False)
        with torch.inference_mode(),torch.autocast('cuda'):
            text=model.encode_text(tokenizer(prompts).cuda(),normalize=True).float().cpu().numpy()
        arrays.update(texts=text,prompts=np.array(prompts))
        temporary=path.with_name('embeddings.partial.npz');save_arrays(temporary,**arrays);temporary.replace(path)
        del model;torch.cuda.empty_cache()
    run('NIH_VIT-L_14_224')

if __name__=='__main__':main()
