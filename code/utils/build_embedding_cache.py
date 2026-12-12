"""Dataset embedding cache. NumPy arrays only; load with allow_pickle=False."""
from pathlib import Path
import hashlib
import json
import os
import tempfile
import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p/'code').is_dir() and (p/'third_party').is_dir())
import sys
sys.path.insert(0,str(ROOT/'code'))


def file_identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return dict(name=path.name, sha256=digest.hexdigest())


def embeddings(raw):
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or not len(raw) or not np.isfinite(raw).all():
        raise ValueError('Expected finite, nonempty [samples, dimensions] embeddings')
    norm = np.linalg.norm(raw, axis=1, keepdims=True)
    if (norm <= 0).any():
        raise ValueError('Zero-length embedding')
    return raw, raw/norm


from data.cache import save_cache


from data.cache import load_cache


def reference_identity(metadata):
    """Image/text identity, independent of the separately generated noise reference."""
    result={k:v for k,v in metadata.items() if k!='noise_texts'}
    result['settings']={k:v for k,v in metadata['settings'].items()
                        if not k.startswith('noise_') and k not in ('image_noise_count','text_noise_each','text_noise_order','resolution')}
    return result


def build_cache(encoder, model, dataset, image_paths, image_ids, texts, text_ids,
                noise_pixels, noise_texts, metadata, image_columns=None, text_columns=None, noise_tokens=None):
    """encoder implements encode_paths, encode_texts, encode_pixels. Noise pixels: factory."""
    from data.token_cache import encoder_noise
    if noise_tokens is None:
        noise_tokens,lengths=encoder_noise(encoder,noise_texts,metadata.get('seed',0))
        metadata=dict(metadata,noise_text_method='uniform_body_tokens',noise_text_lengths=lengths.tolist())
    digest=hashlib.sha256()
    for key,value in sorted(noise_tokens.items()):
        digest.update(key.encode());digest.update(np.asarray(value).tobytes())
    metadata=dict(metadata,noise_token_sha256=digest.hexdigest())
    for name in (model, dataset):
        if not name or Path(name).name != name or name in ('.', '..'):
            raise ValueError('Model/dataset must be single directory names')
    if len(image_paths) != len(image_ids) or len(texts) != len(text_ids):
        raise ValueError('Input and ID counts differ')
    if len(set(map(str, image_ids))) != len(image_ids) or len(set(map(str, text_ids))) != len(text_ids):
        raise ValueError('IDs must be unique within each modality')
    image_columns, text_columns = image_columns or {}, text_columns or {}
    if any(len(v) != len(image_ids) for v in image_columns.values()) or any(len(v) != len(texts) for v in text_columns.values()):
        raise ValueError('Metadata column row count differs')
    reserved = {'raw', 'unit', 'ids', 'paths', 'texts', 'metadata'}
    if reserved & (image_columns.keys() | text_columns.keys()):
        raise ValueError('Reserved cache column name')
    paths = [str(Path(p).resolve().relative_to(ROOT)) for p in image_paths]
    identity = dict(version=1, model=model, dataset=dataset, settings=metadata,
                    image_ids=list(map(str,image_ids)), paths=paths,
                    image_files=[(Path(p).stat().st_size,Path(p).stat().st_mtime_ns) for p in image_paths],
                    text_ids=list(map(str,text_ids)), texts=list(texts), noise_texts=list(noise_texts),
                    image_columns={k:np.asarray(v).tolist() for k,v in image_columns.items()},
                    text_columns={k:np.asarray(v).tolist() for k,v in text_columns.items()})
    directory = ROOT/'cache'/model/dataset
    metadata = json.loads(json.dumps(identity, sort_keys=True, ensure_ascii=False))
    for kind in ('image', 'text', 'noise'):
        path = directory/f'{kind}.npz'
        if path.is_file():
            existing = load_cache(path)
            same=existing['metadata']==metadata if kind=='noise' else reference_identity(existing['metadata'])==reference_identity(metadata)
            if same:
                print(f'Reuse {path}',flush=True)
                continue
            if kind=='noise' and reference_identity(existing['metadata'])==reference_identity(metadata):
                old=existing['metadata']['settings'];new=metadata['settings']
                keys=('noise_family','noise_channels','image_noise_count','seed')
                if all(old.get(k)==new.get(k) for k in keys):
                    raw_t,unit_t=embeddings(encoder.encode_tokens(noise_tokens))
                    save_cache(path,metadata,image_raw=existing['image_raw'],image_unit=existing['image_unit'],image_ids=existing['image_ids'],
                               text_raw=raw_t,text_unit=unit_t,text_ids=np.arange(len(raw_t)),texts=noise_texts,
                               **{f'token_{k}':v for k,v in noise_tokens.items()})
                    print(f'Updated token noise {path}',flush=True)
                    continue
            raise ValueError(f'Cache metadata mismatch: {path}')
        if kind == 'image':
            raw, unit = embeddings(encoder.encode_paths(image_paths))
            if len(raw) != len(image_ids): raise ValueError('Image encoder row count differs')
            save_cache(path,metadata,raw=raw,unit=unit,ids=np.asarray(image_ids,dtype=str),paths=paths,**image_columns)
        elif kind == 'text':
            raw, unit = embeddings(encoder.encode_texts(texts))
            if len(raw) != len(text_ids): raise ValueError('Text encoder row count differs')
            save_cache(path,metadata,raw=raw,unit=unit,ids=np.asarray(text_ids,dtype=str),texts=texts,**text_columns)
        else:
            raw_i, unit_i = embeddings(encoder.encode_pixels(noise_pixels()))
            raw_t, unit_t = embeddings(encoder.encode_tokens(noise_tokens))
            if len(raw_t) != len(noise_texts): raise ValueError('Noise text row count differs')
            save_cache(path,metadata,image_raw=raw_i,image_unit=unit_i,image_ids=np.arange(len(raw_i)),
                       text_raw=raw_t,text_unit=unit_t,text_ids=np.arange(len(raw_t)),texts=noise_texts,
                       **({f'token_{k}':v for k,v in noise_tokens.items()} if noise_tokens is not None else {}))
        print(f'Saved {path}', flush=True)
    return directory


"""Run directly. Build three caches per configured model/dataset; edit CONFIG only."""
from pathlib import Path
import sys
import importlib
import json
import random
from dataclasses import replace
import numpy as np

sys.path.insert(0, str(ROOT/'code'/'utils'))
import encoders as an
from data.noise import uniform, rgb, channels
CONFIG = dict(pairs=(('clip','coco'),('clip','nih'),('carzero','coco'),('carzero','nih')),
              batch_size=256, seed=0, image_noise_count=1000)


def dataset_inputs(dataset,prompt_count=280):
    from data import coco,nih
    return nih.inputs(prompt_count) if dataset=='nih' else {'coco':coco.inputs}[dataset]()


def main():
    (ROOT/'cache').mkdir(exist_ok=True)
    cfg = replace(an.Config(),batch_size=CONFIG['batch_size'])
    for model,dataset in CONFIG['pairs']:
        text_path=ROOT/'cache'/model/dataset/'text.npz'
        prompt_count=len(load_cache(text_path)['texts']) if dataset=='nih' and text_path.exists() else 280
        inputs = dataset_inputs(dataset,prompt_count)
        if model == 'clip':
            import open_clip
            weights = sorted((ROOT/'ckpt').glob('**/open_clip_model.safetensors'))
            checkpoint = weights[0] if weights else ROOT/'ckpt/ViT-B-32.pt'
            cfg_model = replace(cfg,clip_model='ViT-B-32-quickgelu',clip_pretrained=str(checkpoint))
            encoder_class = an.ClipEncoder
        elif model == 'carzero':
            checkpoint = ROOT/'ckpt/best_model.ckpt'
            cfg_model, encoder_class = cfg, an.CarzeroEncoder
        else:
            raise ValueError(model)
        identity = file_identity(checkpoint)
        encoder = encoder_class(cfg_model)
        try:
            from data.token_cache import encoder_noise
            noise_tokens,lengths=encoder_noise(encoder,inputs[2],CONFIG['seed'])
            def pixels():
                rng_i = np.random.default_rng(np.random.SeedSequence([CONFIG['seed'],1101]))
                for _ in range(CONFIG['image_noise_count']):
                    yield rgb(uniform(rng_i,encoder.hw,dataset))
            signature = dict(encoder.signature)
            for key in ('ckpt','pretrained'):
                if key in signature: signature[key] = checkpoint.name
            metadata = dict(checkpoint=identity,encoder=signature,seed=CONFIG['seed'],
                            noise_family='uniform_gray' if channels(dataset)==1 else 'uniform_rgb',noise_channels=channels(dataset),image_noise_count=CONFIG['image_noise_count'],
                            noise_text_method='uniform_body_tokens',noise_text_lengths=lengths.tolist(),
                            nih_class_order=(an.NIH_CLASSES+(['No Finding'] if prompt_count==300 else [])) if dataset=='nih' else [])
            build_cache(encoder,model,dataset,*inputs[:4],pixels,inputs[2],metadata,
                        image_columns=inputs[4],text_columns=inputs[5],noise_tokens=noise_tokens)
        finally:
            if hasattr(encoder,'close'): encoder.close()
            del encoder


if __name__ == '__main__':
    main()
