import json
from . import ROOT

def records(splits=('val',)):
    annotations=[json.loads((ROOT/f'data/coco/annotations/captions_{s}2017.json').read_text()) for s in splits]
    images=[(s,r) for s,a in zip(splits,annotations) for r in sorted(a['images'],key=lambda r:r['id'])]
    captions=[r for a in annotations for r in sorted(a['annotations'],key=lambda r:r['id'])]
    return images,captions

def inputs(splits=('val',)):
    images,captions=records(splits)
    return ([ROOT/f'data/coco/{s}2017'/r['file_name'] for s,r in images],
            [str(r['id']) for _,r in images],[r['caption'].strip() for r in captions],
            [str(r['id']) for r in captions],{},dict(image_id=[str(r['image_id']) for r in captions]))
